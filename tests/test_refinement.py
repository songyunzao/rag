"""通过真实上传、问答与对比接口测试二阶段检索。只替换模型的 HTTP 传输层。"""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.refinement import RERANK_MODEL, RERANK_URL
from edumind.service import CHAT_URL, EMBEDDING_URL


QUESTION = "请根据第 06 组实验笔记说明夜间观测时使用望远镜需要记录哪些内容，并给出建议？"
PROBE = "钟表校时指引"
NOTES = """# 观测笔记
夜间观测时使用望远镜，记录观测时间和地点。
# 补记
夜间观测需记录风向。
# 操作手册
钟表校时应以标准时为准。
# 卡片
SQ-M06 补办卡片需出示凭证。
# 售后
退款请咨询服务台。"""


@pytest.fixture
def api(tmp_path, monkeypatch):
    cloud = SimpleNamespace(calls=[], content=json.dumps({"queries": [PROBE]}), rows=None)

    def provider(self, request):
        url, body = str(request.url), json.loads(request.content)
        if url == EMBEDDING_URL:
            cloud.calls.append(("embed", body))
            # 让问题和正文向量正交，不给无关资料虚构语义命中。
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [0, 1] if "\n" in text else [1, 0]}
                for i, text in enumerate(body["input"])]})
        if url == CHAT_URL and not body["stream"]:
            cloud.calls.append(("rewrite", body))
            return httpx.Response(200, json={"choices": [
                {"finish_reason": "stop", "message": {"content": cloud.content}}]})
        if url == CHAT_URL:
            cloud.calls.append(("generate", body))
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"摘录 [1]"}}]}\n\ndata: [DONE]\n')
        if url == RERANK_URL:
            cloud.calls.append(("rerank", body))
            if cloud.rows == "timeout":
                raise httpx.ReadTimeout("qa-only-timeout", request=request)
            if cloud.rows == "invalid-json":
                return httpx.Response(200, text="{")
            rows = cloud.rows
            if rows is None:
                # 让原本排第二的片段获胜，故意夹带伪造正文。
                rows = [{"index": i, "relevance_score": 0.95 if i == 1 else 0.1,
                         "document": {"text": "伪造正文"}} for i in range(body["parameters"]["top_n"])]
            return httpx.Response(200, json={"output": {"results": rows}})
        pytest.fail(f"意外的外部请求 {url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    cfg = Settings(root=tmp_path, chat_key="qa-chat", embedding_key="qa-embed", cloud_embedding=True)
    client = TestClient(create_app(cfg))
    response = client.post("/api/documents", files={"file": ("实验.md", NOTES)})
    assert response.status_code == 200 and response.json()["chunks"] == 5
    return client, cloud


def ask(api, question=QUESTION, **flags):
    client, cloud = api
    cloud.calls.clear()
    response = client.post("/api/ask", json={"question": question, "generate": False, **flags})
    assert response.status_code == 200
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]
    first, done = events[0], events[-1]
    assert first["type"] == "retrieval" and done["type"] == "done"
    assert done["warning"] == first["warning"]
    assert "qa-only-timeout" not in response.text
    return first, done


def stages(cloud):
    return [stage for stage, _ in cloud.calls if stage != "embed"]


def test_original_question_and_trusted_evidence(api):
    _, cloud = api
    data, done = ask(api, rewrite_llm=True, rerank=True, generate=True, top_k=1)
    assert done["mode"] == "cloud" and not done["warning"]
    assert stages(cloud) == ["rewrite", "rerank", "generate"]
    calls = dict(cloud.calls)
    raw = json.loads(calls["rewrite"]["messages"][-1]["content"])
    assert raw == {"previous": "", "current": QUESTION}
    assert data["trace"]["probes"] == [PROBE] and data["trace"]["rewrite_status"] == "deepseek"
    assert data["trace"]["rerank_status"] == RERANK_MODEL
    request = calls["rerank"]
    assert request["model"] == RERANK_MODEL and request["input"]["query"] == QUESTION
    assert len(request["input"]["documents"]) == 3
    assert request["parameters"] == {"top_n": 3, "return_documents": False}
    hit, = data["sources"]
    assert hit["text"] == "钟表校时应以标准时为准。" and hit["rerank_score"] == 0.95
    prompt = calls["generate"]["messages"][-1]["content"]
    assert prompt.startswith(f"问题：{QUESTION}\n\n检索原文：\n[1]") and prompt in data["prompt"]
    assert hit["text"] in prompt and PROBE not in prompt and "伪造正文" not in str(data)


@pytest.mark.parametrize("content", [
    "{", "[]", '{"queries":[]}', '{"queries":"钟表校时"}', '{"queries":["甲乙","乙丙","丙丁"]}',
    # 原问题已有 06。这个错误只靠数字白名单检不出来，必须同时校验完整编号。
    '{"queries":["钟表校时","SQ-M06"]}', '{"queries":["费用为 299.5 元"]}',
    '{"queries":["更换为数学"]}', '{"queries":["月卡开通"]}', '{"queries":["退款流程"]}',
])
def test_untrusted_rewrite_falls_back_as_a_whole(api, content):
    _, cloud = api
    old, _ = ask(api)
    cloud.content = content
    data, done = ask(api, rewrite_llm=True)
    assert stages(cloud) == ["rewrite"] and data["trace"]["rewrite_status"] == "fallback"
    assert "DeepSeek" in done["warning"] and data["trace"]["probes"] == []
    if "SQ-M06" in content:
        assert data["trace"]["rewrite_reason"] == "改写引入新编号"
        assert "SQ-M06" not in done["warning"]
    assert len(old["sources"]) == 2 and data["sources"] == old["sources"]
    assert data["prompt"] == old["prompt"] and data["query"] == QUESTION


def test_cloud_errors_preserve_local_subqueries(api):
    _, cloud = api
    cloud.content, cloud.rows = "{", "timeout"
    query = "夜间观测记录哪些内容？钟表校时参考什么？"
    local, _ = ask(api, query, rewrite_llm=True)
    data, done = ask(api, query, rewrite_llm=True, rerank=True)
    assert stages(cloud) == ["rewrite", "rerank"]
    assert data["trace"]["probes"] == ["夜间观测记录哪些内容", "钟表校时参考什么？"]
    assert data["sources"] == local["sources"] and data["prompt"] == local["prompt"]
    assert "DeepSeek" in done["warning"] and "精排" in done["warning"]
    assert data["trace"]["rewrite_reason"] == "返回格式异常"
    assert data["trace"]["rerank_reason"] == "请求超时"
    assert "qa-only-timeout" not in done["warning"]


@pytest.mark.parametrize("indices", [
    [0, 1], [0, 0, 2], [0, 1, 3], [-1, 0, 1], [0, True, 2], [0, "1", 2],
    "missing-index", "invalid-score", "invalid-json", "timeout",
])
def test_bad_rerank_keeps_the_order_after_rewrite(api, indices):
    _, cloud = api
    before, _ = ask(api, rewrite_llm=True)
    assert [item["title"] for item in before["sources"]] == ["观测笔记", "操作手册", "补记"]
    if isinstance(indices, list):
        cloud.rows = [{"index": i, "relevance_score": score / 10} for score, i in enumerate(indices)]
    elif indices in {"missing-index", "invalid-score"}:
        cloud.rows = [{"index": i, "relevance_score": i / 10} for i in range(3)]
        if indices == "missing-index":
            del cloud.rows[-1]["index"]
        else:
            cloud.rows[-1]["relevance_score"] = True
    else:
        cloud.rows = indices
    after, done = ask(api, rewrite_llm=True, rerank=True)
    assert stages(cloud) == ["rewrite", "rerank"]
    assert after["trace"]["rerank_status"] == "fallback" and "精排" in done["warning"]
    assert after["sources"] == before["sources"] and after["prompt"] == before["prompt"]


@pytest.mark.parametrize("question, count", [
    ("火山岩浆冷却后晶体结构发生哪些变化，能详细讲解形成过程与机制吗？", 0),
    ("我昨天买的课开通了吗？", 0),
    ("SQ-M06 卡片丢失后如何补办，需要携带哪些资料才能到服务台办理？", 1),
    ("申请退款时请问应该咨询哪个服务台，需要先找到工作人员再提交材料吗？", 1),
])
def test_rewrite_and_rerank_skipped(api, question, count):
    _, cloud = api
    data, done = ask(api, question, rewrite_llm=True, rerank=True)
    assert len(data["sources"]) == count and not stages(cloud)
    assert data["trace"]["rewrite_status"] == data["trace"]["rerank_status"] == "skipped"
    assert not done["warning"] and done["mode"] == ("offline" if count else "refused")


def test_legacy_and_non_hybrid_requests_do_not_enable_paid_steps(api):
    client, cloud = api
    old, _ = ask(api)
    assert not stages(cloud) and all("matched_text" not in s for s in old["sources"])
    disabled, _ = ask(api, hierarchy=False, rewrite_llm=False, rerank=False)
    assert not stages(cloud) and disabled["sources"] == old["sources"]
    assert disabled["prompt"] == old["prompt"]
    for method in ("bm25", "vector"):
        ask(api, method=method, hierarchy=True, rewrite_llm=True, rerank=True)
        assert not stages(cloud)
    for key in ("hierarchy", "rewrite_llm", "rerank"):
        assert client.post("/api/ask", json={"question": QUESTION, key: "true"}).status_code == 422


def test_compare_encodes_question_once_and_only_refines_hybrid(api):
    client, cloud = api
    raw = "夜间观测时校准望远镜。\n" * 22
    assert client.post("/api/documents", files={"file": ("长文.md", raw)}).status_code == 200
    result = client.post("/api/compare", json=dict(question=QUESTION, hierarchy=True,
                                                   rewrite_llm=True, rerank=True)).json()
    assert stages(cloud) == ["rewrite", "rerank"]
    assert sum(body["input"].count(QUESTION) for stage, body in cloud.calls if stage == "embed") == 1
    for method in ("bm25", "vector"):
        assert all("matched_text" not in hit and "rerank_score" not in hit for hit in result[method]["sources"])
    assert any("matched_text" in hit for hit in result["hybrid"]["sources"])
