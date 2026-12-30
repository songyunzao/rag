"""FastAPI 本地入口。路由只负责鉴权和输入输出，检索实现可独立测试。"""
import json
import secrets
import time
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .conversation import MemoryManager
from . import memory_api
from .library import Library, public_fields
from .mysql_library import MysqlLibrary, StoreUnavailable
from .parsing import MAX_BYTES
from .service import Service

COOKIE = "edumind_session"
UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    previous_question: str = Field(default="", max_length=2000)
    session_id: str | None = Field(default=None, pattern=UUID_PATTERN)
    request_id: str | None = Field(default=None, pattern=UUID_PATTERN)
    # 旧客户端仅识别 retrieval/delta/done 等事件，显式订阅后才发送记忆压缩进度。
    progress: bool = Field(default=False, strict=True)
    top_k: int = Field(default=5, ge=1, le=10)
    method: Literal["bm25", "vector", "hybrid"] = "hybrid"
    generate: bool = True
    # 老客户端不传开关时仍走原链路。改写和精排是两个独立的付费操作。
    hierarchy: bool = Field(default=False, strict=True)
    rewrite_llm: bool = Field(default=False, strict=True)
    rerank: bool = Field(default=False, strict=True)
    # 仅在请求精排时生效。旧脚本仍可逐次实测模型，不会被预热结果干扰。
    cache_rerank: bool = Field(default=False, strict=True)
    guard: bool = Field(default=False, strict=True)


class Toggle(BaseModel):
    active: bool


class Login(BaseModel):
    password: str = Field(max_length=256)


def create_app(settings=None):
    config = settings or Settings.read()
    if config.docker_stack:
        password = Path("/run/edumind/db_password").read_text("ascii").strip()
        library = MysqlLibrary(config.root, password)
    else:
        library = Library(config.root)
    service = Service(config, library)
    app = FastAPI(title="EduMind", version="0.4.0")
    app.state.service = service
    app.state.memory = MemoryManager(service) if config.docker_stack else None
    sessions = {}
    guard = Lock()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # 本机程序不向其他网站开放上传或模型调用。
        origin = request.headers.get("origin")
        if request.method != "GET" and origin and origin not in {
            f"http://{request.headers.get('host')}", "http://localhost:5173", "http://127.0.0.1:5173"
        }:
            return JSONResponse({"detail": "仅支持本机页面操作。"}, status_code=403)
        if request.url.path == "/api/documents" and request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit() or int(length) > MAX_BYTES + 65536:
                return JSONResponse({"detail": "上传文件不能超过 5 MB。"}, status_code=413)
        new_browser = app.state.memory is not None and memory_api.identify(request)
        if request.url.path.startswith("/api/memory/"):
            try:
                response = await call_next(request)
            except Exception:
                return JSONResponse({"detail": "记忆服务暂不可用，请稍后重试。"}, status_code=503)
        else:
            response = await call_next(request)
        if new_browser and request.url.path in {"/api/status", "/api/ask", "/api/login", "/api/logout"}:
            response.set_cookie(memory_api.COOKIE, request.state.memory_token, path="/api",
                                httponly=True, samesite="strict", max_age=365 * 86400)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        if request.url.path.startswith("/api/memory/"):
            return JSONResponse({"detail": "请检查会话、问答编号和提交的字段。"}, status_code=422)
        return JSONResponse({"detail": "请检查请求字段。问题限 1 至 1000 字，Top-K 范围为 1 至 10。"}, status_code=422)

    @app.exception_handler(StoreUnavailable)
    async def unavailable(request, exc):
        # 无法确认最新访问范围时不可读取旧快照或直接返回向量缓存。
        return JSONResponse({"detail": "知识库暂时不可用，请稍后重试。"}, status_code=503)

    def is_admin(req):
        if not config.password:
            return True
        with guard:
            return sessions.get(req.cookies.get(COOKIE), 0) > time.monotonic()

    def require_admin(req):
        if not is_admin(req):
            raise HTTPException(403, "请先以管理员身份登录。")

    memory_api.register_routes(app, is_admin)

    @app.get("/api/status")
    def status(request: Request):
        admin = is_admin(request)
        docs = [d for d in library.visible(admin) if d["active"]]
        return dict(admin=admin, admin_enabled=bool(config.password),
                    memory_available=app.state.memory is not None,
                    long_memory_available=bool(app.state.memory and app.state.memory.long.enabled),
                    document_store="mysql" if config.docker_stack else "file",
                    mode="cloud" if config.chat_key else "offline",
                    model=config.model if config.chat_key else "本地原文",
                    cloud_embedding=config.embedding_enabled,
                    guard_available=bool(config.chat_key),
                    rewrite_available=bool(config.chat_key), rerank_available=config.embedding_enabled,
                    documents=len(docs), chunks=sum(d["chunks"] for d in docs), embedding=service.embedding)

    @app.post("/api/login")
    def login(request: Request, response: Response, data: Login):
        if not config.password or not secrets.compare_digest(config.password.encode(), data.password.encode()):
            raise HTTPException(401, "管理密码不正确。")
        token = secrets.token_urlsafe(32)
        with guard:
            now = time.monotonic()
            for key, until in list(sessions.items()):
                if until <= now:
                    sessions.pop(key)
            sessions[token] = now + 28800
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=28800)
        return {**status(request), "admin": True, "documents": sum(d["active"] for d in library.visible(True)),
                "chunks": len(library.chunks(True))}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        with guard:
            sessions.pop(request.cookies.get(COOKIE), None)
        response.delete_cookie(COOKIE)
        return status(request)

    @app.get("/api/documents")
    def documents(request: Request):
        return [public_fields(d) for d in library.visible(is_admin(request))]

    @app.get("/api/documents/{key}")
    def detail(key: str, request: Request):
        for doc in library.visible(is_admin(request)):
            if doc["id"] == key:
                return dict(document=public_fields(doc), chunks=doc["parts"])
        raise HTTPException(404, "资料不存在或无法访问。")

    @app.post("/api/documents")
    def upload(request: Request, file: UploadFile = File(...), access: Literal["public", "admin"] = Form("public")):
        require_admin(request)
        try:
            return service.catalog.publish(library.upload, file.filename or "", file.file.read(MAX_BYTES + 1), access)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.patch("/api/documents/{key}")
    def toggle(key: str, data: Toggle, request: Request):
        require_admin(request)
        try:
            return service.catalog.publish(library.toggle, key, data.active)
        except KeyError:
            raise HTTPException(404, "资料不存在。") from None

    @app.post("/api/compare")
    def compare(data: Query, request: Request):
        return service.search(data, is_admin(request), compare=True)

    @app.post("/api/ask")
    def ask(data: Query, request: Request):
        admin = is_admin(request)
        # 开始流式响应前先读取授权快照，主库异常时仍能返回正确的 503 状态。
        started = time.perf_counter()
        chunks = service.catalog.snapshot(admin)

        def stream():
            try:
                if data.session_id and app.state.memory is not None:
                    events = app.state.memory.events(memory_api.owner_id(request, admin),
                                                     data, admin, chunks, started)
                else:
                    events = service.events(data, admin, chunks=chunks, started=started)
                for event in events:
                    yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
            except Exception:
                yield 'data: {"type":"error","message":"问答中断，请稍后再试。"}\n\n'

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    dist = config.root / "frontend" / "dist"
    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:
        @app.get("/")
        def building():
            return {"detail": "前端尚未构建，请在 frontend 运行 npm run build。", "docs": "/docs"}

    return app
