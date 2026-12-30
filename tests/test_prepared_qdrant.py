"""验证导入与在线查询的边界。文档经原上传方法切分，只有 Qdrant HTTP 使用替身。"""
import json
from hashlib import sha256

import httpx
import pytest

from edumind.hierarchy import child_chunks
from edumind.library import Library
from edumind.qdrant import QdrantIndex


@pytest.fixture
def backend(monkeypatch):
    points, calls = {}, []

    def send(self, request):
        assert request.url.host == "qdrant"
        body = json.loads(request.content) if request.content else {}
        _, prefix, collection, *route = request.url.path.split("/")
        assert prefix == "collections" and collection.startswith("edumind_v2_")
        calls.append((request.method, route))
        if not route:
            assert request.method == "GET"
            result = {"config": {"params": {"vectors": {"distance": "Cosine", "size": 2}}}}
        elif route == ["points"] and request.method == "PUT":
            assert request.url.params["wait"] == "true"
            for p in body["points"]:
                assert p["id"] not in points
                points[p["id"]] = p
            result = {"status": "completed"}
        elif route == ["points"]:
            assert request.method == "POST" and not body["with_vector"]
            result = [points[i] for i in body["ids"] if i in points]
        else:
            assert request.method == "POST" and route == ["points", "query"]
            assert body["params"]["exact"] and not body["with_vector"] and body["with_payload"]
            rows = []
            for uid in body["filter"]["must"][0]["has_id"]:
                if uid in points:
                    p = points[uid]
                    # 用单位向量点积排序，先过滤再截断。
                    score = sum(a*b for a, b in zip(p["vector"], body["query"], strict=True))
                    rows.append({"id": uid, "payload": p["payload"], "score": score})
            rows.sort(key=lambda r: r["score"], reverse=True)
            result = {"points": rows[:body["limit"]]}
        return httpx.Response(200, json={"status": "ok", "result": result})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    return QdrantIndex("http://qdrant:6333", "qa"), points, calls


def _keys(chunks):
    return [sha256((c["title"] + "\n" + c["text"]).encode()).hexdigest() for c in chunks]


def test_prepared_parent_child_version_and_visibility(tmp_path, backend):
    index, points, calls = backend
    library = Library(tmp_path)
    library.upload("说明.md", b"old")
    library.upload("内部.md", b"private", access="admin")
    old = library.chunks(True)
    # 旧版本、内部资料和整段向量的相似度都高于子块，不能进入子块候选。
    encode = lambda keys: {k: [1, 0] for k in keys}
    assert index.prepare(old, _keys(old), 2, encode) == 2
    library.upload("说明.md", ("课程介绍。" * 45).encode())
    parents = library.chunks(False)
    parent, = parents
    assert index.prepare(parents, _keys(parents), 2, encode) == 1
    children = child_chunks(parents)
    keys = _keys(children)
    assert len(children) > 1
    assert index.prepare(children, keys, 2, lambda ids: {k: [0, 1] for k in ids}) == len(children)
    # 重复导入不再生成向量。
    assert index.prepare(children, keys, 2, lambda ids: pytest.fail("向量已存在")) == 0
    plan = index.plan(children, keys)
    for uid, child, key in zip(plan, children, keys, strict=True):
        assert points[uid]["payload"] == {
            "chunk_id": child["id"], "digest": key, "parent_id": parent["id"],
            "document_id": parent["document_id"], "version": 2,
            "start": child["start"], "end": child["end"],
        }
    calls.clear()
    assert index.search_plan(plan, [1, 0], 10) == {c["id"]: 0 for c in children}
    assert index.search_prepared(parents, _keys(parents), [1, 0], 1) == {parent["id"]: 1}
    assert calls == [("POST", ["points", "query"])] * 2
    assert index.search_plan({}, [1, 0], 5) == {}
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["missing", "parent_id", "document_id", "version", "digest"])
def test_missing_or_stale_payload_never_repaired_online(tmp_path, backend, fault):
    index, points, calls = backend
    library = Library(tmp_path)
    library.upload("说明.md", b"short")
    chunks = library.chunks(True)
    plan = index.plan(chunks, _keys(chunks))
    assert index.prepare(chunks, _keys(chunks), 2, lambda ids: {ids[0]: [1, 0]}) == 1
    point, = points.values()
    assert point["payload"]["parent_id"] == chunks[0]["id"]
    if fault == "missing":
        points.clear()
    else:
        point["payload"][fault] = "invalid"
    calls.clear()
    with pytest.raises(ValueError):
        index.search_plan(plan, [1, 0], 1)
    assert calls == [("POST", ["points", "query"])]
