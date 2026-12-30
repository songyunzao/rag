"""只替换 Qdrant 的 HTTP 传输，检查请求体、批次、授权条件和响应校验。"""
import json
import math
from uuid import UUID

import httpx
import pytest

from edumind.library import Library
from edumind.qdrant import QdrantIndex


@pytest.fixture
def store(monkeypatch):
    state = {"collections": {}, "writes": [], "fault": ""}

    def respond(self, request):
        assert request.url.host == "qdrant"
        _, prefix, name, *route = request.url.path.split("/")
        assert prefix == "collections"
        body = json.loads(request.content) if request.content else {}
        collections = state["collections"]
        fault = state["fault"]
        if not route:
            if request.method == "PUT":
                assert body["vectors"]["distance"] == "Cosine"
                collections[name] = {"config": {"params": body}, "points": {}}
                if fault == "race":
                    return httpx.Response(409)
                result = True
            elif name not in collections:
                return httpx.Response(404)
            else:
                result = {"config": collections[name]["config"]}
        else:
            points = collections[name]["points"]
            if route == ["points"] and request.method == "PUT":
                assert request.url.params["wait"] == "true"
                batch = body["points"]
                state["writes"].append(len(batch))
                for point in batch:
                    uid = str(UUID(point["id"]))
                    assert uid not in points
                    assert set(point["payload"]) == {"digest", "chunk_id"}
                    if fault != "lost":
                        points[uid] = point
                result = {"status": "acknowledged" if fault == "delayed" else "completed"}
            elif route == ["points"]:
                assert not body["with_vector"]
                result = [{"id": i, "payload": points[i]["payload"]} for i in body["ids"] if i in points]
            else:
                assert route == ["points", "query"] and body["params"]["exact"]
                ids = body["filter"]["must"][0]["has_id"]
                rows = []
                for uid in ids:
                    point = points[uid]
                    a, b = point["vector"], body["query"]
                    score = sum(x*y for x, y in zip(a, b, strict=True)) / math.hypot(*a) / math.hypot(*b)
                    rows.append({"id": uid, "score": score, "payload": point["payload"]})
                rows.sort(key=lambda row: row["score"], reverse=True)
                rows = rows[:body["limit"]]
                if fault == "outside":
                    rows[0]["id"] = "unauthorized"
                if fault == "short":
                    rows.pop()
                if fault == "duplicate":
                    rows[-1] = rows[0]
                result = {"points": rows}
        return httpx.Response(200, json={"status": "ok", "result": result})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    return state


def index(model="test-model"):
    return QdrantIndex("http://qdrant:6333", model)


def test_visible_versions_and_restarts(tmp_path, store):
    library = Library(tmp_path)
    initial = library.upload("课程.md", b"public v1")
    private = library.upload("内部.md", b"private", access="admin")
    calls = []

    def encode(keys):
        calls.append(keys)
        return {key: [1, 0] if key != "public v2" else [0, 1] for key in keys}

    def run(admin):
        chunks = library.chunks(admin)
        return index().sync_and_search(chunks, [c["text"] for c in chunks], [1, 0], encode, 1)

    store["fault"] = "race"
    assert run(True)[1] == 2
    assert run(False) == ({initial["id"] + "-1-1": 1.0}, 0)
    library.upload("课程.md", b"public v2")
    # 旧版和内部资料更相似，必须先从查询范围剔除，否则它们会抢占 Top-1。
    assert run(False) == ({initial["id"] + "-2-1": 0.0}, 1)
    assert run(True) == ({private["id"] + "-1-1": 1.0}, 0)
    library.toggle(initial["id"], False)
    assert run(False) == ({}, 0)
    library.toggle(initial["id"], True)
    assert run(False)[1] == 0
    assert calls == [["public v1", "private"], ["public v2"]]


def test_dedup_batches_and_dimensions(store):
    chunks = [{"id": str(i)} for i in range(513)]
    calls = []

    def run(model, vector):
        def encode(keys):
            calls.append(keys)
            return {"shared": vector}
        return index(model).sync_and_search(chunks, ["shared"] * len(chunks), vector, encode, 10)

    scores, count = run("a", [1, 0])
    assert len(scores) == 10 and count == 513
    assert store["writes"] == [64] * 8 + [1]
    assert run("a", [1, 0])[1] == 0
    assert run("a", [1, 0, 0])[1] == run("b", [1, 0])[1] == 513
    assert len(store["collections"]) == 3 and calls == [["shared"]] * 3


@pytest.mark.parametrize("fault", ["delayed", "lost", "outside", "short", "duplicate"])
def test_failed_or_untrusted_responses_raise(store, fault):
    def search():
        return index().sync_and_search([{"id": "a"}, {"id": "b"}], ["k", "k"],
                                       [1, 0], lambda keys: {"k": [0, 1]}, 2)
    store["fault"] = fault
    with pytest.raises(ValueError):
        search()
    store["fault"] = ""
    assert search()[1] == (2 if fault == "lost" else 0)


def test_conflict_and_invalid_vector_do_not_write(store):
    def search(vector):
        return index().sync_and_search([{"id": "a"}], ["k"], [1, 0], lambda keys: {"k": vector}, 1)
    for bad in ([1], [0, 0], [1, math.nan]):
        with pytest.raises(ValueError):
            search(bad)
    assert store["writes"] == []
    search([1, 0])
    collection = next(iter(store["collections"].values()))
    next(iter(collection["points"].values()))["payload"]["digest"] = "conflict"
    with pytest.raises(ValueError, match="冲突"):
        search([1, 0])
    assert store["writes"] == [1]
