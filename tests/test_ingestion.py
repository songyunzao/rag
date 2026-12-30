"""通过实际上传入口验证在线检索不会再触发导入，外部模型使用可计数替身。"""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event

import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.service import Cloud


QUESTION = "借书登记应该看哪里？"
RAW = "# 登记办法\n" + "".join(f"借书登记先看第{i}页，再看索书号。" for i in range(22))


def upload(client, raw=RAW):
    return client.post("/api/documents", files={"file": ("借书.md", raw)}).raise_for_status().json()


def ask(client):
    r = client.post("/api/ask", json=dict(question=QUESTION, generate=False, hierarchy=True, top_k=1))
    events = [json.loads(s[5:]) for s in r.raise_for_status().text.splitlines() if s.startswith("data:")]
    assert events[0]["type"] == "retrieval" and events[-1]["type"] == "done"
    return events[0]


def test_no_online_import_and_restart(tmp_path, monkeypatch):
    calls = []

    def encode(self, client, texts):
        calls.extend(texts)
        return [[1, 0]] * len(texts)

    monkeypatch.setattr(Cloud, "_embed", encode)
    cfg = Settings(root=tmp_path, cloud_embedding=True, embedding_key="stub")
    c = TestClient(create_app(cfg))
    info = upload(c)
    assert info["chunks"] == 1 and len(calls) >= 3 and not info.get("index_warning")
    calls.clear()
    assert upload(c) == info and not calls
    # 新进程用旧缓存建索引，向量内容不变就不应重新发送正文。
    c = TestClient(create_app(cfg))
    assert not calls
    service = c.app.state.service
    reads = []
    fetch = service.library.fetch_parents

    def read(ids, admin):
        reads.append(ids)
        return fetch(ids, admin)

    def unexpected(*args, **kwargs):
        pytest.fail("查询过程中不应重新切分、建立索引或读取整个知识库")

    monkeypatch.setattr(service.library, "fetch_parents", read)
    monkeypatch.setattr(service.library, "chunks", unexpected)
    monkeypatch.setattr(service.library, "visible", unexpected)
    monkeypatch.setattr(service.cloud, "_documents", unexpected)
    monkeypatch.setattr("edumind.ingestion.child_chunks", unexpected)
    monkeypatch.setattr("edumind.retrieval._passage", unexpected)
    for _ in range(2):
        result = ask(c)
        hit, = result["sources"]
        assert not result["warning"] and result["trace"]["parent_rows"] == 1
        assert hit["text"] == RAW.split("\n")[1] and hit["matched_text"] in hit["text"]
    assert calls == [QUESTION, QUESTION]
    assert reads == [[info["id"] + "-1-1"]] * 2


def test_failed_embedding_retries_on_same_upload_only(tmp_path, monkeypatch):
    calls = []

    def broken(self, client, texts):
        calls.extend(texts)
        raise RuntimeError("private-service-detail")

    monkeypatch.setattr(Cloud, "_embed", broken)
    c = TestClient(create_app(Settings(root=tmp_path, cloud_embedding=True, embedding_key="stub")))
    doc = upload(c)
    assert "百炼" in doc["index_warning"] and "private-service-detail" not in str(doc)
    assert calls
    calls.clear()
    failed = ask(c)
    assert not calls and failed["warning"] and failed["sources"] and failed["trace"]["vector_store"] == "tfidf"
    monkeypatch.setattr(Cloud, "_embed", lambda self, client, texts: [[1, 0]]*len(texts))
    new = upload(c)
    assert new["version"] == doc["version"] == 1 and not new.get("index_warning")
    assert ask(c)["trace"]["vector_store"] == "local"


def test_incomplete_index_never_returns_partial_top_k(tmp_path, monkeypatch):
    from edumind.qdrant import QdrantIndex

    class Partial:
        def prepare(self, *args):
            raise TimeoutError("index interrupted")

        def search_plan(self, *args):
            pytest.fail("未完成的索引不能用于正式检索")

        plan = staticmethod(QdrantIndex.plan)

    monkeypatch.setattr(Cloud, "_embed", lambda self, client, texts: [[1, 0]]*len(texts))
    c = TestClient(create_app(Settings(root=tmp_path, cloud_embedding=True, embedding_key="stub")))
    cloud = c.app.state.service.cloud
    cloud.index = Partial()
    doc = upload(c)
    assert "向量库" in doc["index_warning"]
    result = ask(c)
    assert result["trace"]["index_fallback"] and result["trace"]["vector_store"] == "local"
    assert result["sources"][0]["text"] == RAW.split("\n")[1] and result["warning"]


def test_stale_query_cannot_publish_withdrawn_text(tmp_path, monkeypatch):
    # 查询已开始，管理员在回查前停用；即使候选留在旧索引中也不得发出。
    app = create_app(Settings(root=tmp_path))
    c = TestClient(app)
    doc = upload(c)
    service = app.state.service
    fetch = service.library.fetch_parents
    ready, resume = Event(), Event()

    def pause(ids, admin):
        ready.set()
        assert resume.wait(8)
        return fetch(ids, admin)

    monkeypatch.setattr(service.library, "fetch_parents", pause)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(ask, TestClient(app))
        try:
            assert ready.wait(8)
            assert c.patch("/api/documents/" + doc["id"], json={"active": False}).status_code == 200
        finally:
            resume.set()
        result = future.result()
    assert not result["sources"] and "索书号" not in result["prompt"]
    assert not ask(c)["sources"]
