"""隔离 QA 中走真实问答、权限、MySQL、Qdrant 和 Redis，仅替代云模型 HTTP。"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Barrier
import time
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.refinement import RERANK_MODEL, RERANK_URL
from edumind.service import EMBEDDING_URL
from edumind.query_cache import QueryCache


pytestmark = pytest.mark.skipif(os.getenv("EDUMIND_TEST_STACK") != "1", reason="只运行于独立 QA 容器")


def test_short_lived_scores(monkeypatch):
    cache = QueryCache()
    # 只对本次随机输入写入的隔离 QA 键缩短有效期，不遍历或移除任何已有键。
    keys = []
    put = cache.client.set

    def record(key, *args, **kwargs):
        keys.append(key)
        return put(key, *args, **kwargs)

    monkeypatch.setattr(cache.client, "set", record)
    payload = {"query": uuid4().hex}
    hits = [{"id": "test", "version": 1}]

    def load():
        return cache.resolve_rank(payload, hits, False,
                                  lambda: [{"index": 0, "relevance_score": 0.8}], lambda rows: rows)[1]

    assert load() == "miss" and load() == "hit"
    key, = keys
    assert 0 < cache.client.ttl(key) <= 300
    cache.client.pexpire(key, 1)
    time.sleep(0.03)
    assert load() == "miss"


def test_rerank_cache_follows_authorized_candidates(tmp_path, monkeypatch):
    # 独立编号只匹配本轮的资料，重复执行无需清理 QA 库或 Redis。
    code = "QA-4" + uuid4().hex
    question = code + " 交接记录"
    batches = []
    embedded = []
    transport = httpx.HTTPTransport.handle_request

    def provider(self, request):
        if request.url.host == "qdrant":
            return transport(self, request)
        body = json.loads(request.content)
        if str(request.url) == EMBEDDING_URL:
            embedded.extend(body["input"])
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [1, 0]} for i in range(len(body["input"]))]})
        assert str(request.url) == RERANK_URL and body["model"] == RERANK_MODEL
        docs = body["input"]["documents"]
        batches.append(docs)
        time.sleep(0.1)  # 留出窗口，暴露多个请求同时读到冷缓存并重复发起精排的情况。
        # 两条对照资料同分并逆序返回，缓存命中也要保留供应商的顺序。
        return httpx.Response(200, json={"output": {"results": [
            {"index": i, "relevance_score": 0.9 if "值班" in docs[i] else 0.5}
            for i in reversed(range(len(docs)))]}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    app = create_app(Settings(root=tmp_path, docker_stack=True, password="qa-only",
                              cloud_embedding=True, embedding_model="qa-phase-four", embedding_key="qa-ali"))
    admin, guest = TestClient(app), TestClient(app)
    assert admin.post("/api/login", json={"password": "qa-only"}).json()["admin"]

    def upload(name, raw, access="public"):
        start = len(embedded)
        r = admin.post("/api/documents", files={"file": (code + name, raw)}, data={"access": access})
        assert r.status_code == 200
        assert any(code in text for text in embedded[start:])
        return r.json()

    def ask(client, **options):
        start = len(embedded)
        body = dict(question=question, generate=False, rerank=True, **options)
        r = client.post("/api/ask", json=body)
        assert r.status_code == 200
        events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert events[-1]["type"] == "done" and not events[-1]["warning"]
        result = events[0]
        trace = result["trace"]
        assert trace["document_store"] == "mysql" and trace["vector_store"] == "qdrant"
        assert trace["indexed_points"] == 0
        assert all(t == question for t in embedded[start:])
        assert trace["rerank_status"] == RERANK_MODEL
        assert trace["rerank_calls"] == (0 if trace["rerank_cache"] == "hit" else 1)
        return result

    upload(".md", f"# {question}\n对照甲。\n# {question}\n对照乙。")
    original = upload(".txt", question + " 值班旧版。")
    for _ in range(2):
        assert ask(guest)["trace"]["rerank_cache"] == "bypass"
    assert len(batches) == 2

    # 经同一个应用实例并发提问。每个请求独立使用访客会话。
    barrier = Barrier(4, timeout=10)

    def concurrent_ask(_):
        barrier.wait()
        return ask(TestClient(app), cache_rerank=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(concurrent_ask, range(4)))
    assert sorted(r["trace"]["rerank_cache"] for r in results) == ["hit"] * 3 + ["miss"]
    assert len(batches) == 3 and len(batches[-1]) == 3
    assert all(r["sources"] == results[0]["sources"] for r in results)
    assert "值班旧版" in results[0]["sources"][0]["text"]
    # 热缓存也不能改变旧客户端行为，相同候选的管理员请求单独计算。
    assert ask(guest)["trace"]["rerank_cache"] == "bypass"
    assert ask(admin, cache_rerank=True)["trace"]["rerank_cache"] == "miss"
    assert len(batches) == 5 and batches[-1] == batches[-2]

    assert upload(".txt", question + " 值班新版。")["version"] == 2
    revised = ask(guest, cache_rerank=True)
    assert revised["trace"]["rerank_cache"] == "miss" and len(batches) == 6
    assert "值班新版" in revised["prompt"] and "值班旧版" not in revised["prompt"]
    assert upload(".txt", question + " 值班内部。", "admin")["version"] == 3
    assert "值班内部" in ask(admin, cache_rerank=True)["prompt"]
    assert not admin.post("/api/logout").json()["admin"]
    for state in ("miss", "hit"):
        hidden = ask(admin, cache_rerank=True)
        assert hidden["trace"]["rerank_cache"] == state
        assert all(s["document_id"] != original["id"] for s in hidden["sources"])
        assert "值班" not in hidden["prompt"]
    assert len(batches) == 8 and len(batches[-1]) == 2
    assert all("值班" not in text for text in batches[-1])
