"""长期记忆隔离、覆盖、遗忘。仅显式隔离 QA 容器可访问真实 Qdrant。"""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from uuid import uuid4

import httpx
import pytest

from edumind.config import Settings
from edumind.long_memory import LongMemory
from edumind.service import Cloud

STYLE = {"type": "response_style", "content": "请用表格回答"}
BRIEF = {"type": "response_style", "content": "请用一句话介绍"}
GOAL = {"type": "goal", "content": "准备数学竞赛"}
HOBBY = {"type": "interest", "content": "喜欢科幻小说"}


def _memory(tmp_path):
    cloud = Cloud(Settings(root=tmp_path, docker_stack=True, embedding_model="qa-edumind-memory-v1",
                           embedding_key="test", cloud_embedding=True))
    calls = []

    # 只对固定样例生成三个方向的测试向量。绝不向外部模型发送测试内容。
    def embed(client, texts):
        calls.append(texts)
        return [[1., 0.] if "竞赛" in t else [-1., 0.] if "回答" in t else [0., 1.] for t in texts]

    cloud.client = lambda key: nullcontext(None)
    cloud._embed = embed
    return LongMemory(cloud), calls


@pytest.fixture
def store(tmp_path, monkeypatch):
    memory, calls = _memory(tmp_path)
    state = dict(points={}, config=None, fault=None)

    def handler(request):
        assert request.url.path.startswith("/collections/edumind_memory_v1_")
        route = request.url.path.split("/")[3:]
        body = json.loads(request.content) if request.content else {}
        points = state["points"]
        if not route and request.method == "PUT":
            state["config"] = body
            result = True
        elif not state["config"]:
            return httpx.Response(404)
        elif not route:
            result = {"config": {"params": state["config"]}}
        elif route == ["points"] and request.method == "PUT":
            assert request.url.params["wait"] == "true"
            for p in body["points"]:
                points[p["id"]] = p
            result = {"status": "acknowledged" if state["fault"] == "delayed" else "completed"}
        else:
            must = body["filter"]["must"]
            assert {m.get("key") for m in must} >= {"owner", "state"}
            found = list(points.values())
            for condition in must:
                if "has_id" in condition:
                    found = [p for p in found if p["id"] in condition["has_id"]]
                else:
                    rule = condition["match"]
                    values = rule.get("any", [rule.get("value")])
                    found = [p for p in found if p["payload"][condition["key"]] in values]
            if route == ["points", "delete"]:
                assert request.url.params["wait"] == "true"
                for p in found:
                    del points[p["id"]]
                result = {"status": "completed"}
            else:
                assert body["with_payload"] and not body["with_vector"]
                if state["fault"] == "leak":
                    found = list(points.values())
                if route == ["points", "query"]:
                    found = [dict(p, score=sum(x*y for x, y in zip(p["vector"], body["query"], strict=True)))
                             for p in found]
                    found.sort(key=lambda p: p["score"], reverse=True)
                else:
                    assert route == ["points", "scroll"]
                result = {"points": [{"id": p["id"], "payload": p["payload"], "score": p.get("score")}
                                     for p in found[:body["limit"]]]}
        return httpx.Response(200, json={"status": "ok", "result": result})

    monkeypatch.setattr(memory.index, "_client",
                        lambda: httpx.Client(transport=httpx.MockTransport(handler), base_url="http://qdrant"))
    return memory, calls, state


def _exercise(memory, calls):
    a, b = uuid4().hex, uuid4().hex
    assert memory.enabled and not memory.list_items(a)
    assert not memory.search(a, [1., 0.])
    first, goal, hobby = memory.save(a, "chat1", [BRIEF, STYLE, GOAL, HOBBY])
    assert set(first) == {"id", "type", "content", "source_session_id", "updated_at"}
    assert datetime.fromisoformat(first["updated_at"]).tzinfo == timezone.utc
    assert first["source_session_id"] == "chat1"
    assert first["content"] == STYLE["content"]
    assert memory.save(a, "chat2", [STYLE]) == [first] and len(calls) == 1
    assert len(calls[0]) == 3
    assert memory.search(a, None) == [first]
    # 全局风格向量与查询相反，仍应优先保留。第二条为向量检索最相关的目标。
    assert memory.search(a, [1., 0.], 2) == [first, goal]
    assert memory.search(a, [0., 1.], 2) == [first, hobby]
    assert memory.search(b, [1., 0.]) == []
    second, = memory.save(b, "chat1", [STYLE])
    assert second["id"] != first["id"]
    updated, = memory.save(a, "chat3", [BRIEF])
    assert updated["id"] == first["id"] and updated["content"] == BRIEF["content"]
    assert updated["source_session_id"] == "chat3" and len(memory.list_items(a)) == 3
    assert memory.forget(a, second["id"]) is False
    assert memory.forget(a, updated["id"]) is True
    assert memory.forget(a, updated["id"]) is False
    assert not memory.search(a, None)
    assert memory.list_items(b) == [second]
    memory.clear(a)
    assert not memory.list_items(a) and memory.list_items(b) == [second]
    memory.clear(b)
    assert not memory.cloud.cache.exists()


def test_crud_dedup_and_owner_filter(store):
    memory, calls, state = store
    _exercise(memory, calls)
    assert state["points"] == {}


@pytest.mark.skipif(os.getenv("EDUMIND_TEST_STACK") != "1", reason="仅运行于隔离 QA 容器")
def test_isolated_qdrant(tmp_path):
    _exercise(*_memory(tmp_path))


def test_out_of_scope_rejected(store):
    memory, _, state = store
    memory.save("a", "chat", [STYLE])
    state["fault"] = "leak"
    with pytest.raises(ValueError, match="范围外"):
        memory.search("b", [1., 0.])
    with pytest.raises(ValueError, match="范围外"):
        memory.clear("b")
    assert len(state["points"]) == 1


def test_reject_invalid_input_or_incomplete_write(store):
    memory, calls, state = store
    for item in [dict(type="other", content="a"), dict(STYLE, content=" ")]:
        with pytest.raises(ValueError):
            memory.save("a", "chat1", [item])
    with pytest.raises(ValueError):
        memory.save("", "chat2", [STYLE])
    with pytest.raises(ValueError):
        memory.search("a", [0., 0.])
    assert calls == [] and state["config"] is None
    state["fault"] = "delayed"
    with pytest.raises(ValueError, match="未完成"):
        memory.save("a", "chat3", [STYLE])


def test_disabled(tmp_path):
    memory = LongMemory(Cloud(Settings(root=tmp_path)))
    assert not memory.enabled
    assert not memory.list_items("a") and not memory.search("a", None)
    with pytest.raises(RuntimeError):
        memory.save("a", "chat", [STYLE])
