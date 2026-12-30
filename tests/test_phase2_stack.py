"""隔离容器走 FastAPI、MySQL、Redis 和 Qdrant，只有云端 HTTP 使用替身。"""
import json
import os
import re
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.hierarchy import child_chunks
from edumind.refinement import RERANK_MODEL, RERANK_URL
from edumind.service import CHAT_URL, EMBEDDING_URL


pytestmark = pytest.mark.skipif(os.getenv("EDUMIND_TEST_STACK") != "1", reason="只运行于独立 QA 容器")


def test_parent_references_and_provider_scope(tmp_path, monkeypatch):
    cfg = Settings(root=tmp_path, docker_stack=True, password="qa-only", cloud_embedding=True,
                   embedding_model="qa-phase-two", embedding_key="qa-ali", chat_key="qa-deepseek")
    marker = "rain" + uuid4().hex
    title = f"{marker}.md"
    target = "登记册" + uuid4().hex
    outbound = []
    writes = []
    transport = httpx.HTTPTransport.handle_request

    def vector(text):
        # 不同轮次使用同一 QA 索引，按资料编号确定向量，避免已缓存的旧样本与本轮全同分。
        match = re.search(r"rain([0-9a-f]{32})", text)
        if match:
            return [v - 127.5 for v in bytes.fromhex(match[1])] + [0]
        return [0] * 16 + [1]

    def provider(self, request):
        if request.url.host == "qdrant":
            if request.method == "PUT" and request.url.path.endswith("/points"):
                writes.extend(p["payload"] for p in json.loads(request.content)["points"])
            return transport(self, request)
        url, data = str(request.url), json.loads(request.content)
        outbound.append((url, data))
        if url == EMBEDDING_URL:
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": vector(text)}
                for i, text in enumerate(data["input"])]})
        if url == CHAT_URL:
            assert data["stream"] is False
            content = json.dumps({"queries": [marker + " 早班交接"]})
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": content}}]})
        assert url == RERANK_URL and data["model"] == RERANK_MODEL
        # 有意优先选取待测资料。若漏掉了授权过滤，最终引文和精排请求都能暴露问题。
        return httpx.Response(200, json={"output": {"results": [
            {"index": i, "relevance_score": 0.99 if target in text else 0.5}
            for i, text in enumerate(data["input"]["documents"])]}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    app = create_app(cfg)
    admin, guest = TestClient(app), TestClient(app)
    assert admin.post("/api/login", json={"password": "qa-only"}).json()["admin"]

    def upload(name, raw, access="public"):
        response = admin.post("/api/documents", files={"file": (name, raw)}, data={"access": access})
        assert response.status_code == 200
        return response.json()

    # 留两条公开对照资料。待测文档不可见时仍然要实际触发精排，避免“没有请求”假通过。
    upload(marker + ".txt", f"# {marker} 早班交接\n雨量观测第一组。\n# {marker} 早班交接\n雨量观测第二组。")

    def publish(version, access="public", *, repeated=False):
        outbound.clear()
        writes.clear()
        body = "".join(f"值班记录第{i}页，早班交接时先检查量筒刻度，再登记测量结果。" for i in range(12))
        raw = f"# {marker} 早班交接 {target}\n{target}第{version}版。" + body
        doc = upload(title, raw, access)
        assert doc["version"] == version and doc["chunks"] == 1
        parent, = admin.get("/api/documents/" + doc["id"]).json()["chunks"]
        children = child_chunks([parent])
        assert len(children) > 1
        encoded = {text for url, d in outbound if url == EMBEDDING_URL
                   for text in d["input"] if target in text}
        indexed = [w for w in writes if w["document_id"] == doc["id"]]
        if repeated:
            assert not encoded and not indexed
        else:
            # 版本变化后未变的子块可共用向量，但每个子块都应关联新版的父块。
            expected = {c["title"] + "\n" + c["text"] for c in [parent, *children]}
            assert encoded and encoded <= expected
            if version == 1:
                assert encoded == expected
            assert {w["chunk_id"] for w in indexed} == {c["id"] for c in [parent, *children]}
            assert all(w["parent_id"] == parent["id"] and w["version"] == version for w in indexed)
        return doc

    first = publish(1)
    path = "/api/documents/" + first["id"]

    def ask(client, version, cache="hit"):
        outbound.clear()
        writes.clear()
        request = dict(question=marker + " 早班交接需要记录什么？", hierarchy=True,
                       rewrite_llm=True, rerank=True, generate=False, top_k=5)
        response = client.post("/api/ask", json=request)
        assert response.status_code == 200
        rows = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
        assert rows[-1]["type"] == "done" and not rows[-1]["warning"]
        result = rows[0]
        trace = result["trace"]
        assert trace["document_store"] == "mysql" and trace["vector_store"] == "qdrant"
        assert trace["query_cache"] == cache and trace["hierarchy"]
        assert trace["indexed_points"] == 0 and not writes
        vectors = [text for url, d in outbound if url == EMBEDDING_URL for text in d["input"]]
        assert vectors == ([request["question"]] if cache == "miss" else [])
        assert trace["rerank_status"] == RERANK_MODEL and trace["rewrite_status"] == "deepseek"
        batches = [d["input"]["documents"] for url, d in outbound if url == RERANK_URL]
        assert len(batches) == 1 and len(batches[0]) >= 2
        references = [s for s in result["sources"] if s["document_id"] == first["id"]]
        candidates = [s for s in batches[0] if target in s]
        if version is None:
            assert not references and not candidates
            assert target not in response.text and target not in json.dumps(outbound, ensure_ascii=False)
            return
        # 精排输入为子块，精排后按父块去重。引用仍应能通过原始文档逐字段回查。
        assert trace["segments"] > trace["parents"]
        assert len(references) == 1 and len(candidates) >= 2
        doc = client.get(path).json()
        parent, = doc["chunks"]
        hit, = references
        assert parent["version"] == version and all(hit[k] == v for k, v in parent.items())
        assert 0 < len(hit["matched_text"]) <= 180 < len(hit["text"])
        assert hit["matched_text"] in hit["text"] and hit["text"] in result["prompt"]
        child_texts = {c["text"] for c in child_chunks([parent])}
        sent = [s.split("\n", 1)[1] for s in candidates]
        assert len(set(sent)) >= 2 and set(sent) <= child_texts
        assert hit["matched_text"] in sent
        assert f"{target}第{version}版" in parent["text"]

    ask(guest, 1, "miss")
    assert publish(1, repeated=True) == first
    assert publish(2)["id"] == first["id"]
    ask(guest, 2)
    assert publish(3, "admin")["id"] == first["id"]
    assert guest.get(path).status_code == 404
    ask(guest, None)
    ask(admin, 3, "miss")
    assert admin.patch(path, json={"active": False}).status_code == 200
    ask(admin, None)
    assert admin.patch(path, json={"active": True}).status_code == 200
    ask(admin, 3)
    assert not admin.post("/api/logout").json()["admin"]
    ask(admin, None)
