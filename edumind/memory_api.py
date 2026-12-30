"""只使用服务端识别的浏览器与当前角色。session_id 只表示聊天窗口，不能当身份凭据。"""
from hashlib import sha256
import re
import secrets
from typing import Literal
from uuid import UUID

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .conversation import Busy, scope

COOKIE = "edumind_browser"


class Rename(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str = Field(min_length=1, max_length=42, pattern=r"^[^\x00-\x1f\x7f]+$")


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 必须显式提交 null 才清除评价，避免客户端漏传误删。
    feedback: Literal["up", "down"] | None


def identify(request):
    token = request.cookies.get(COOKIE, "")
    new = not re.fullmatch(r"[A-Za-z0-9_-]{43}", token)
    request.state.memory_token = secrets.token_urlsafe(32) if new else token
    return new


def owner_id(request, admin):
    role = "admin" if admin else "public"
    return sha256(f"{role}/{request.state.memory_token}".encode()).hexdigest()


def register_routes(app, is_admin):
    def memory(req):
        manager = app.state.memory
        if manager is None:
            raise HTTPException(503, "当前环境没有启用记忆服务。")
        admin = is_admin(req)
        return manager, owner_id(req, admin), admin

    @app.exception_handler(Busy)
    async def busy(request, exc):
        return JSONResponse({"detail": "正在处理另一轮问答，请结束后重试。"}, status_code=409)

    @app.get("/api/memory/sessions")
    def sessions(request: Request):
        manager, owner, admin = memory(request)
        return manager.store.sessions(owner, scope(manager.service.catalog.snapshot(admin)))

    def current(manager, owner, admin, sid):
        view = manager.service.catalog.snapshot(admin)
        chat = manager.store.read(owner, str(sid), scope(view))
        if chat is None:
            raise HTTPException(404, "会话已过期、资料范围已变化或无法访问。")
        return view, chat

    @app.get("/api/memory/sessions/{sid}")
    def restore(sid: UUID, request: Request):
        manager, owner, admin = memory(request)
        view, chat = current(manager, owner, admin, sid)
        output = manager.store.restore(owner, chat)
        # 详情可能含资料全文。批量读完再次确认授权清单未在此期间变化。
        manager.service.catalog.check(view, admin)
        return dict(output, budget=manager.budget)

    @app.patch("/api/memory/sessions/{sid}")
    def rename(sid: UUID, data: Rename, request: Request):
        manager, owner, admin = memory(request)
        with manager.exclusive(owner):
            view, chat = current(manager, owner, admin, sid)
            chat.title = data.title
            manager.service.catalog.check(view, admin)
            manager.store.edit(owner, chat, 0)
        return {"ok": True, "title": data.title}

    @app.patch("/api/memory/sessions/{sid}/turns/{tid}")
    def rate(sid: UUID, tid: UUID, data: Feedback, request: Request):
        manager, owner, admin = memory(request)
        with manager.exclusive(owner):
            view, chat = current(manager, owner, admin, sid)
            for position, turn in enumerate(chat.turns, start=1):
                if turn["id"] == str(tid):
                    turn["feedback"] = data.feedback
                    manager.service.catalog.check(view, admin)
                    manager.store.edit(owner, chat, position)
                    return {"ok": True, "feedback": data.feedback}
            raise HTTPException(404, "问答不存在或已压入摘要。")

    @app.delete("/api/memory/sessions/{sid}")
    def remove(sid: UUID, request: Request):
        manager, owner, _ = memory(request)
        with manager.exclusive(owner):
            manager.store.remove(owner, str(sid))
        return {"ok": True}

    @app.get("/api/memory/items")
    def items(request: Request):
        manager, owner, _ = memory(request)
        return manager.long.list_items(owner)

    @app.delete("/api/memory/items")
    def clear(request: Request):
        manager, owner, _ = memory(request)
        with manager.exclusive(owner):
            manager.forget(owner)
        return {"ok": True}

    @app.delete("/api/memory/items/{item_id}")
    def forget(item_id: UUID, request: Request):
        manager, owner, _ = memory(request)
        with manager.exclusive(owner):
            if not manager.forget(owner, str(item_id)):
                raise HTTPException(404, "记忆不存在或无法访问。")
        return {"ok": True}
