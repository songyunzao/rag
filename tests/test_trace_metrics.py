"""用临时文件库走上传、问答和 SSE。外部模型、Redis 和长期记忆查询由本地替身计数。"""
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import Query, create_app
from edumind.config import Settings
from edumind.conversation import MemoryManager
from edumind.service import Cloud


Q = "借书登记"
TEXT = "借书登记请出示借书证。"


@pytest.fixture
def api(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("本测试禁止访问外部网络")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", unexpected)

    def build(**settings):
        client = TestClient(create_app(Settings(root=tmp_path, chat_key="stub", **settings)))
        raw = f"# 登记\n{TEXT}\n# 补充\n借书登记需要填写姓名。"
        res = client.post("/api/documents", files={"file": ("借书.md", raw)})
        assert res.raise_for_status().json()["chunks"] == 2
        return client

    return build


def ask(client, **options):
    response = client.post("/api/ask", json={"question": Q, "top_k": 1, "generate": False, **options})
    events = [json.loads(line[5:]) for line in response.raise_for_status().iter_lines() if line]
    assert events[0]["type"] == "retrieval" and events[-1]["type"] == "done"
    return events[0], events[-1]


@pytest.mark.parametrize("method,stages", [
    ("bm25", {"keyword"}), ("vector", {"vector"}), ("hybrid", {"keyword", "vector", "fusion"}),
])
def test_real_candidates_before_top_k(api, method, stages):
    first, done = ask(api(), method=method, hierarchy=True)
    trace = first["trace"]
    assert trace["parent_rows"] == len(first["sources"]) == 1
    for stage in {"keyword", "vector", "fusion"}:
        if stage in stages:
            assert trace[stage + "_ms"] >= 0 and trace[stage + "_hits"] == 2
        else:
            assert stage + "_ms" not in trace and stage + "_hits" not in trace
    assert min(trace["rule_ms"], trace["parent_ms"], trace["prompt_ms"]) >= 0
    assert "embedding_ms" not in trace and "memory_ms" not in trace
    assert done["mode"] == "offline" and "generation_ms" not in done


def test_empty_and_skipped_are_different(api):
    client = api()
    first, done = ask(client, question="海洋浮游生物", guard=True, generate=True)
    trace = first["trace"]
    assert trace["keyword_hits"] == trace["vector_hits"] == trace["fusion_hits"] == 0
    assert "parent_ms" not in trace and trace["parent_rows"] == 0
    assert done["mode"] == "refused" and "generation_ms" not in done
    personal, _ = ask(client, question="我的订单状态")
    assert not {"keyword_ms", "vector_ms", "fusion_ms"} & personal["trace"].keys()


def test_cache_hit_reuses_vector_and_does_not_rerun_rerank(api, monkeypatch):
    calls = []
    monkeypatch.setattr(Cloud, "_embed", lambda self, client, texts: [[1, 0]] * len(texts))
    client = api(cloud_embedding=True, embedding_key="stub")
    service = client.app.state.service
    service.cloud.queries = SimpleNamespace(resolve=lambda *args: ([1, 0], "hit"))
    store = SimpleNamespace(read=lambda *_: None, write=lambda *_: None, save_detail=lambda *_: None)
    long = SimpleNamespace(enabled=True, search=lambda _, v: calls.append(v) or [])
    client.app.state.memory = MemoryManager(service, store, long)

    def rerank(cloud, query, hits, **kwargs):
        calls.append(query)
        return hits[::-1]

    monkeypatch.setattr("edumind.refinement.rerank", rerank)
    monkeypatch.setattr(service.cloud, "_embed", lambda *_: pytest.fail("命中缓存后不应编码"))
    monkeypatch.setattr(service.cloud, "generate", lambda messages: iter(["回答", "[1]"]))
    first, done = ask(client, session_id=str(uuid4()), generate=True, hierarchy=True, rerank=True)
    trace = first["trace"]
    assert calls == [Q, [1, 0]]
    assert trace["query_cache"] == "hit" and trace["vector_store"] == "local"
    assert min(trace["embedding_ms"], trace["memory_ms"], trace["rerank_ms"]) >= 0
    assert done["mode"] == "cloud" and done["generation_ms"] >= 0


def test_embedding_failure_records_wait_then_uses_tfidf(api, monkeypatch):
    monkeypatch.setattr(Cloud, "_embed", lambda self, client, texts: [[1, 0]] * len(texts))
    client = api(cloud_embedding=True, embedding_key="stub")
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr("edumind.service.time", SimpleNamespace(perf_counter=lambda: clock.now))

    def timeout(client, texts):
        clock.now += 0.025
        raise TimeoutError

    monkeypatch.setattr(client.app.state.service.cloud, "_embed", timeout)
    first, _ = ask(client)
    trace = first["trace"]
    assert trace["embedding_ms"] == 25 and trace["vector_store"] == "tfidf"
    assert trace["vector_hits"] == 2 and first["warning"] and first["sources"]


def test_guard_counts_only_draft_and_keeps_actual_zero(api, monkeypatch):
    client = api()
    replies = iter([{"evidence": "insufficient"}, {"evidence": "sufficient", "ids": [1]},
                    {"claims": [{"text": TEXT, "id": 1}]},
                    {"checks": [{"index": 1, "ok": True, "quote": TEXT}], "complete": True}])
    monkeypatch.setattr("edumind.quality._complete", lambda *_: next(replies))
    monkeypatch.setattr("edumind.quality.time", SimpleNamespace(perf_counter=lambda: 0))
    _, refused = ask(client, generate=True, guard=True, method="bm25")
    assert refused["quality"]["calls"] == 1 and "generation_ms" not in refused
    _, done = ask(client, generate=True, guard=True, method="bm25")
    assert done["quality"]["calls"] == 3 and done["mode"] == "cloud"
    assert done["generation_ms"] == done["quality"]["draft_ms"] == 0


def test_generation_excludes_sse_wait_even_on_interruption(api, monkeypatch):
    service = api().app.state.service
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr("edumind.service.time", SimpleNamespace(perf_counter=lambda: clock.now))

    def generate(messages):
        clock.now += 0.01
        yield "前半句"
        clock.now += 0.02
        raise RuntimeError("流中断")

    monkeypatch.setattr(service.cloud, "generate", generate)
    stream = service.events(Query(question=Q), False)
    assert next(stream)["type"] == "retrieval" and next(stream)["text"] == "前半句"
    clock.now += 2
    done = list(stream)[-1]
    assert done["mode"] == "fallback" and done["generation_ms"] == 30
