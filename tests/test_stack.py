"""专用内网的三个组件都走真实服务。仅用确定性二维向量代替收费模型。"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.query_cache import QueryCache
from edumind.service import Cloud

pytestmark = pytest.mark.skipif(os.getenv("EDUMIND_TEST_STACK") != "1", reason="只运行于独立 QA 容器")


def test_redis_coalesces_and_expires():
    cache = QueryCache()
    query = uuid4().hex
    calls = []

    def calculate():
        calls.append(1)
        return [1, 0]

    def load(i):
        return cache.resolve("qa-model", query, True, calculate)[1]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(load, range(8)))
    assert len(calls) == 1 and results.count("hit") == 7 and results.count("miss") == 1
    assert cache.resolve("qa-model", query, False, calculate)[1] == "miss"
    assert cache.resolve("qa-v2", query, True, calculate)[1] == "miss"
    from hashlib import sha256
    key = "edumind:q:v1:" + sha256(f"qa-model\0{1}\0{query}".encode()).hexdigest()
    assert 0 < cache.client.ttl(key) <= 900
    assert query.encode() not in cache.client.get(key)
    cache.client.set(key, "bad", ex=5)
    assert load(0) == "error" and load(0) == "hit"
    cache.client.pexpire(key, 1)
    import time
    time.sleep(0.03)
    assert load(0) == "miss"


def test_cached_query_follows_new_versions_and_access(tmp_path, monkeypatch):
    config = Settings(root=tmp_path, docker_stack=True, cloud_embedding=True,
                      embedding_key="qa-no-network", embedding_model="qa-test",
                      password="qa-only")
    marker = "qa" + uuid4().hex
    title = marker + ".txt"
    query = marker + " 放学通知"
    calls = []

    def embed(self, client, texts):
        calls.extend(texts)
        return [[1, 0] if marker in text else [0, 1] for text in texts]

    transport = httpx.HTTPTransport.handle_request
    requests = []

    def watch(self, request):
        # 只旁观 Qdrant 的真实读写。不能只凭应用自己报告的 indexed_points 判断。
        assert request.url.host == "qdrant"
        requests.append((request.method, request.url.path, request.content))
        return transport(self, request)

    monkeypatch.setattr(Cloud, "_embed", embed)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", watch)
    app = create_app(config)
    admin, guest = TestClient(app), TestClient(app)
    assert admin.post("/api/login", json={"password": "qa-only"}).status_code == 200

    def upload(value, access="public", *, repeated=False):
        requests.clear()
        start = len(calls)
        r = admin.post("/api/documents", files={"file": (title, marker + " 放学通知 " + value)},
                       data={"access": access})
        assert r.status_code == 200
        doc = r.json()
        writes = [(path, p) for verb, path, raw in requests if verb == "PUT" and path.endswith("/points")
                  for p in json.loads(raw)["points"] if p["payload"]["document_id"] == doc["id"]]
        if repeated:
            assert not writes and calls[start:] == []
        else:
            assert any(marker in text and value in text for text in calls[start:])
            (path, point), = writes
            # 上传接口返回后、首次提问前，直接回查点和版本。
            with httpx.Client(base_url="http://qdrant:6333", trust_env=False) as client:
                body = {"ids": [point["id"]], "with_payload": True, "with_vector": False}
                stored, = client.post(path, json=body).raise_for_status().json()["result"]
            parent_id = f"{doc['id']}-{doc['version']}-1"
            assert stored["payload"] == point["payload"]
            assert stored["payload"]["version"] == doc["version"]
            assert stored["payload"]["chunk_id"] == stored["payload"]["parent_id"] == parent_id
        return doc

    def ask(client):
        requests.clear()
        start = len(calls)
        r = client.post("/api/ask", json={"question": query, "generate": False})
        rows = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
        assert rows[-1]["type"] == "done" and not rows[-1]["warning"]
        data = rows[0]
        assert data["trace"]["document_store"] == "mysql"
        assert data["trace"]["vector_store"] == "qdrant"
        assert data["trace"]["indexed_points"] == 0
        assert calls[start:] == ([query] if data["trace"]["query_cache"] == "miss" else [])
        (verb, path, _), = requests
        assert verb == "POST" and path.endswith("/points/query")
        return data

    old = upload("旧版甲")
    first = ask(guest)
    assert first["trace"]["query_cache"] == "miss" and "旧版甲" in first["prompt"]
    assert upload("旧版甲", repeated=True) == old
    assert ask(guest)["trace"]["indexed_points"] == 0
    assert upload("新版乙")["version"] == 2
    second = ask(guest)
    assert second["trace"]["query_cache"] == "hit" and second["trace"]["indexed_points"] == 0
    assert "新版乙" in second["prompt"] and "旧版甲" not in second["prompt"]
    assert calls.count(query) == 1
    assert upload("内部丙", "admin")["version"] == 3
    assert "内部丙" in ask(admin)["prompt"]
    path = "/api/documents/" + old["id"]
    assert guest.get(path).status_code == 404
    assert guest.patch(path, json={"active": True}).status_code == 403
    hidden = ask(guest)
    assert hidden["trace"]["query_cache"] == "hit" and marker not in str(hidden["sources"])
    assert all(value not in hidden["prompt"] for value in ("新版乙", "内部丙", "旧版甲"))
    assert admin.patch(path, json={"active": False}).status_code == 200
    # 验收库保留其他轮次的同文案。管理员仍能访问那些启用的文档，须逐个核对本轮 ID。
    disabled = ask(admin)
    assert not any(c["document_id"] == old["id"] for c in disabled["sources"])
    assert marker + " 放学通知 内部丙" not in disabled["prompt"] and title not in disabled["prompt"]
    assert admin.patch(path, json={"active": True}).status_code == 200
    restored = ask(admin)
    assert marker + " 放学通知 内部丙" in restored["prompt"]
    assert any(c["document_id"] == old["id"] and c["version"] == 3 for c in restored["sources"])
    assert not admin.post("/api/logout").json()["admin"]
    assert "内部丙" not in ask(admin)["prompt"]
