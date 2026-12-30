"""锁定重构前的检索、提示词和流式契约。上传与检索走原入口，模型调用仅用本地替身。"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import Query, create_app
from edumind.config import Settings
from edumind.service import CHAT_URL


QUESTION = "观星活动记录了什么？{topic}"
TITLE = "观测记录 {chapter}"
BODY = '观星活动记录了东侧的星，示例 {"id":"{question}"} 和 {{原文}}。' + "调整镜头后逐项核对方位。" * 18


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("不允许发起计划外的网络请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", unexpected)
    app = create_app(Settings(root=tmp_path, chat_key="test", cloud_embedding=True,
                              embedding_key="test", embedding_model="qa-compat"))
    client = TestClient(app)
    encoded = []

    def embed(client, texts):
        encoded.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(app.state.service.cloud, "_embed", embed)
    result = client.post("/api/documents", files={"file": ("课堂.md", f"# {TITLE}\n{BODY}")})
    assert result.status_code == 200 and result.json()["chunks"] == 1
    assert len(encoded) >= 3 and all(t.startswith(TITLE + "\n") for t in encoded)
    encoded.clear()  # 从这里开始单独核对每个查询的模型请求。
    return client, app.state.service, encoded


def test_empty_authorization_snapshot_cannot_reload_public_documents(workspace, monkeypatch):
    _, service, encoded = workspace
    assert service.library.chunks(False)
    monkeypatch.setattr(service.library, "chunks", lambda *_: pytest.fail("重复读取了授权快照"))
    events = list(service.events(Query(question=QUESTION, hierarchy=True), False, chunks=[]))
    assert events[0]["sources"] == [] and events[-1]["mode"] == "refused"
    assert BODY not in str(events) and not encoded


@pytest.mark.parametrize("interrupt", [False, True])
def test_single_retrieval_and_incremental_generation(workspace, monkeypatch, interrupt):
    _, service, encoded = workspace
    requests, progress = [], []

    class ResponseStream(httpx.SyncByteStream):
        def __iter__(self):
            progress.append("first")
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            progress.append("next")
            if interrupt:
                raise httpx.ReadTimeout("private-timeout")
            yield b'data: {"choices":[{"delta":{"content":" [1]"}}]}\n\ndata: [DONE]\n\n'

    def provider(self, request):
        assert str(request.url) == CHAT_URL
        requests.append(json.loads(request.content))
        return httpx.Response(200, stream=ResponseStream())

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    stream = service.events(Query(question=QUESTION, hierarchy=True), False)
    retrieval = next(stream)
    assert retrieval["type"] == "retrieval" and not requests
    source, = retrieval["sources"]
    assert all(source[k] == v for k, v in service.library.chunks(False)[0].items())
    assert source["matched_text"] in BODY and source["matched_text"] != BODY and source["score"] > 0
    expected = f"问题：{QUESTION}\n\n检索原文：\n[1] 课堂.md，第 1 节，{TITLE}\n{BODY}"
    assert retrieval["prompt"].endswith("user\n" + expected)
    # TestClient 会缓冲响应，直接逐次读服务事件才能发现首片到达前就消耗完整个流的错误。
    assert next(stream) == {"type": "delta", "text": "first"}
    assert progress == ["first"]
    tail = list(stream)
    assert progress == ["first", "next"] and encoded.count(QUESTION) == 1
    call, = requests
    assert call["stream"] and call["messages"][-1] == {"role": "user", "content": expected}
    assert tail[-1]["type"] == "done"
    if interrupt:
        assert tail[-1]["mode"] == "fallback" and "中断" in tail[-1]["warning"]
        assert BODY in tail[-2]["text"] and "private-timeout" not in str(tail)
    else:
        assert tail[-1]["mode"] == "cloud" and tail[:-1] == [{"type": "delta", "text": " [1]"}]


def test_guard_never_sends_an_unverified_token(workspace, monkeypatch):
    client, _, encoded = workspace
    draft = "草稿内容不可发布"
    replies = [
        {"evidence": "sufficient", "ids": [1]},
        {"claims": [{"id": 1, "text": draft}]},
        {"checks": [{"index": 1, "ok": False, "quote": ""}], "complete": False},
    ]

    def provider(self, request):
        assert str(request.url) == CHAT_URL and json.loads(request.content)["stream"] is False
        message = {"content": json.dumps(replies.pop(0), ensure_ascii=False)}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    response = client.post("/api/ask", json={"question": QUESTION, "guard": True})
    events = [json.loads(s[5:]) for s in response.text.splitlines() if s.startswith("data:")]
    assert [e["type"] for e in events] == ["retrieval", "delta", "done"]
    assert not replies and encoded.count(QUESTION) == 1 and draft not in str(events)
    assert events[-1]["mode"] == "refused" and events[-1]["quality"]["verifier"] == "blocked"


def test_real_langchain_components_and_sse_context(workspace, monkeypatch):
    """每次在新的上下文拉取，覆盖同步 SSE 在线程池中切换上下文的情况。"""
    from contextvars import Context
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.language_models import BaseChatModel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    from edumind.chains import EduRetriever
    from edumind.service import messages_for

    _, service, _ = workspace
    assert issubclass(EduRetriever, BaseRetriever)
    assert any(isinstance(step, ChatPromptTemplate) for step in service.answer.steps)
    assert any(isinstance(step, BaseChatModel) for step in service.answer.steps)
    assert isinstance(service.answer.steps[-1], StrOutputParser)
    received, docs = [], []
    retrieve = EduRetriever.invoke

    def spy(self, *args, **kwargs):
        result = retrieve(self, *args, **kwargs)
        docs.extend(result)
        return result

    def generate(messages):
        received.append(messages)
        yield "结果"
        yield "[1]"

    monkeypatch.setattr(EduRetriever, "invoke", spy)
    monkeypatch.setattr(service.cloud, "generate", generate)
    stream = service.events(Query(question=QUESTION, hierarchy=True), False)
    first, a, b, end = [Context().run(next, stream) for _ in range(4)]
    doc, = docs
    assert isinstance(doc, Document) and doc.page_content == BODY
    assert doc.id == first["sources"][0]["id"] and doc.metadata["version"] == 1
    assert [a["text"], b["text"]] == ["结果", "[1]"] and end["mode"] == "cloud"
    assert received == [messages_for(first["query"], first["sources"])]
    assert first["prompt"] == "\n\n".join(f"{m['role']}\n{m['content']}" for m in received[0])


def test_compare_and_non_generation_never_call_chat_model(workspace, monkeypatch):
    client, service, encoded = workspace
    monkeypatch.setattr(service.cloud, "generate", lambda *_: pytest.fail("不应调用生成模型"))
    question = {"question": QUESTION, "hierarchy": True, "generate": False}
    compare = client.post("/api/compare", json=question).json()
    assert set(compare) == {"bm25", "vector", "hybrid"}
    assert encoded.count(QUESTION) == 1
    events = list(service.events(Query(**question), False))
    assert events[-1]["mode"] == "offline" and events[0]["sources"] == compare["hybrid"]["sources"]
