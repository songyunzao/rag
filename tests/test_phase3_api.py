"""走真实上传、检索和 SSE，仅在 HTTP 传输层替换云服务，不读取本机密钥。"""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.service import CHAT_URL


QUESTION = "观星活动记录了什么？"
NOTES = """# 甲组
观星活动记录了东侧的 12 颗星。
# 乙组
观星活动记录了西侧的 34 颗星。
# 丙组
观星活动记录了北侧的 56 颗星。"""
FIRST = "东侧的 12 颗星"
SECOND = "西侧的 34 颗星"
SENTINEL = "不可发布的草稿"


def upload(client, name, text, access="public"):
    response = client.post("/api/documents", data={"access": access}, files={"file": (name, text)})
    assert response.status_code == 200
    return response.json()


@pytest.fixture
def api(tmp_path, monkeypatch):
    state = SimpleNamespace(calls=[], replies=[])

    def provider(self, request):
        # 所有外部调用必须在预先设定的步骤内，不放行任何真实网络请求。
        if str(request.url) != CHAT_URL or not state.replies:
            pytest.fail("出现计划外的模型请求")
        body = json.loads(request.content)
        state.calls.append(body)
        output = state.replies.pop(0)
        if output == "legacy":
            assert body["stream"] is True
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"旧版回答 [1]"}}]}\n\ndata: [DONE]\n')
        assert body["stream"] is False and body["response_format"]["type"] == "json_object"
        if output == "timeout":
            raise httpx.ReadTimeout("内部超时详情", request=request)
        content = json.dumps(output, ensure_ascii=False) if isinstance(output, dict) else output
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", provider)
    state.client = TestClient(create_app(Settings(root=tmp_path, password="test", chat_key="not-a-key")))
    assert state.client.post("/api/login", json={"password": "test"}).status_code == 200
    assert upload(state.client, "观测.md", NOTES)["chunks"] == 3
    return state


def ask(api, question=QUESTION, **options):
    api.calls.clear()
    response = api.client.post("/api/ask", json={"question": question, **options})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    assert SENTINEL not in response.text and "内部超时详情" not in response.text
    events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
    assert events[0]["type"] == "retrieval" and events[-1]["type"] == "done"
    assert all(e["type"] == "delta" for e in events[1:-1])
    assert not api.replies
    return events[0], "".join(e["text"] for e in events[1:-1]), events[-1]


def plan(*ids):
    return dict(evidence="sufficient", ids=list(ids))


def draft(text=FIRST, idx=1):
    return dict(claims=[dict(text=text, id=idx)])


def verify(quote=FIRST, complete=True):
    return dict(checks=[dict(index=1, ok=True, quote=quote)], complete=complete)


def payload(call):
    return json.loads(call["messages"][-1]["content"])


def test_multiple_facts_keep_the_same_source_number(api):
    # 同一个来源内有两个要点，核验顺序号为 1、2，面向用户的引文号都应是 2。
    api.replies = [plan(2), draft(["西侧的星", "共有 34 颗星"], 2),
                   dict(checks=[dict(index=i, ok=True, quote=SECOND) for i in (1, 2)], complete=True)]
    _, text, done = ask(api, guard=True)
    assert [(c["index"], c["id"]) for c in payload(api.calls[-1])["claims"]] == [(1, 2), (2, 2)]
    assert text.count("[2]") == 2 and "[1]" not in text
    assert done["quality"]["used_ids"] == [2] and done["mode"] == "cloud"


def test_keep_original_citation_even_if_only_second_source_chosen(api):
    api.replies = [plan(2), draft(SECOND, 2), verify(SECOND)]
    first, text, done = ask(api, guard=True)
    quality = done["quality"]
    assert len(first["sources"]) == 3 and SECOND in first["sources"][1]["text"]
    assert done["mode"] == "cloud" and quality["decision"] == "answer" and quality["verifier"] == "passed"
    assert quality["used_ids"] == [2] and text == SECOND + " [2]"
    assert len(api.calls) == quality["calls"] == 3
    assert list(payload(api.calls[1])["sources"]) == ["2"]
    assert SECOND in quality["generation_prompt"] and FIRST not in quality["generation_prompt"]
    assert payload(api.calls[2])["claims"][0]["id"] == 2


@pytest.mark.parametrize("idx,suffix", [
    (0, ""), (True, ""), (2, ""), ("1", ""), (1, " [2]"), (1, "【1】"),
    (1, "\n另一项"), (1, " 34 颗星"), (1, " SQ-J07"), (1, " 00:12:00"),
])
def test_draft_with_unknown_id_or_untraceable_number_never_reaches_stream(api, idx, suffix):
    # 资料 2 确实拥有数字 34，但当前事实只允许引用 1，不能跨来源借用数字。
    api.replies = [plan(1), draft(SENTINEL + suffix, idx)]
    _, _, done = ask(api, guard=True)
    info = done["quality"]
    assert done["mode"] == "refused" and info["verifier"] == "blocked"
    assert info["unsupported"] == 1 and info["used_ids"] == [] and info["calls"] == 2


@pytest.mark.parametrize("quote", [SECOND, "伪造原文", "", None])
def test_verifier_cannot_invent_quote_or_borrow_another_source(api, quote):
    api.replies = [plan(1, 2), draft(SENTINEL), verify(quote)]
    _, _, done = ask(api, guard=True)
    assert len(api.calls) == 3 and SENTINEL in payload(api.calls[2])["claims"][0]["text"]
    assert done["mode"] == "refused" and done["quality"]["unsupported"] == 1


def test_drop_unverified_claims_and_downgrade_to_partial(api):
    # 一个伪造编号在本地被拒绝，另一个事实由核对模型否决，只保留中间一项。
    api.replies = [
        plan(1, 2),
        dict(claims=[dict(id=7, text=SENTINEL), dict(id=2, text=SECOND), dict(id=1, text=SENTINEL)]),
        dict(checks=[dict(index=2, ok=False, quote=""), dict(index=1, ok=True, quote=SECOND)], complete=True),
    ]
    _, text, done = ask(api, guard=True)
    info = done["quality"]
    assert [c["id"] for c in payload(api.calls[2])["claims"]] == [2, 1]
    assert text.startswith(SECOND + " [2]") and "依据" in text
    assert done["mode"] == "partial" and info["decision"] == "partial"
    assert info["verifier"] == "repaired" and info["used_ids"] == [2] and info["unsupported"] == 2


def test_incomplete_response_and_model_generated_gap_do_not_become_facts(api):
    api.replies = [plan(1), draft(), verify(complete=False)]
    _, text, done = ask(api, guard=True)
    assert done["mode"] == "partial" and FIRST in text and "依据" in text
    api.replies = [dict(evidence="partial", ids=[1], gap=SENTINEL), draft(), verify()]
    _, text, done = ask(api, guard=True)
    assert done["mode"] == "partial" and FIRST in text and "依据" in text


@pytest.mark.parametrize("step", [0, 1, 2])
@pytest.mark.parametrize("failure", ["timeout", "{不合法"])
def test_fail_closed_on_every_model_step(api, step, failure):
    api.replies = [plan(1), draft(SENTINEL)][:step] + [failure]
    _, text, done = ask(api, guard=True)
    assert done["mode"] == "fallback" and done["quality"]["verifier"] == "error"
    assert len(api.calls) == done["quality"]["calls"] == step + 1
    assert "核验" in text and "核验" in done["warning"] and FIRST not in text


@pytest.mark.parametrize("ids", [[0], [4], [True], ["1"], [1, 1], []])
def test_invalid_evidence_plan_never_requests_draft(api, ids):
    api.replies = [plan(*ids)]
    _, _, done = ask(api, guard=True)
    assert done["mode"] == "fallback" and done["quality"]["calls"] == 1


@pytest.mark.parametrize("judgment", [
    dict(checks=[], complete=True),
    dict(checks=[dict(index=True, ok=True, quote=FIRST)], complete=True),
    dict(checks=[dict(index=1, ok="true", quote=FIRST)], complete=True),
    dict(checks=[dict(index=1, ok=True, quote=FIRST)], complete="true"),
])
def test_malformed_checks_cannot_release_draft(api, judgment):
    api.replies = [plan(1), draft(SENTINEL), judgment]
    _, _, done = ask(api, guard=True)
    assert done["mode"] == "fallback" and done["quality"]["verifier"] == "error"


def test_logout_hides_admin_material_from_every_cloud_request_and_public_prompt(api):
    hidden = "仅限领队的天文台观测记录"
    record = upload(api.client, "内部.md", "观星活动记录了" + hidden, access="admin")
    visible = api.client.post("/api/compare", json={"question": QUESTION, "guard": True})
    assert hidden in visible.text and not api.calls
    assert api.client.post("/api/logout").json()["admin"] is False
    assert api.client.get("/api/documents/" + record["id"]).status_code == 404
    api.replies = [plan(1), draft(), verify()]
    first, text, done = ask(api, guard=True)
    assert len(api.calls) == 3 and done["mode"] == "cloud"
    assert hidden not in json.dumps([first, text, done, api.calls], ensure_ascii=False)


def test_legacy_stream_and_retrieval_only_modes_skip_guard(api):
    for options in ({}, {"guard": False}):
        api.replies = ["legacy"]
        _, text, done = ask(api, **options)
        assert text == "旧版回答 [1]" and "quality" not in done and done["mode"] == "cloud"
    _, text, done = ask(api, generate=False, guard=True)
    assert not api.calls and done["mode"] == "offline" and FIRST in text and "quality" not in done
    results = api.client.post("/api/compare", json={"question": QUESTION, "guard": True}).json()
    assert set(results) == {"bm25", "vector", "hybrid"} and not api.calls
    assert all("quality" not in row for row in results.values())
    assert api.client.post("/api/ask", json={"question": QUESTION, "guard": "true"}).status_code == 422


def test_no_chat_key_uses_original_offline_excerpts(api, tmp_path):
    api.client = TestClient(create_app(Settings(root=tmp_path)))
    assert api.client.get("/api/status").json()["guard_available"] is False
    _, text, done = ask(api, guard=True)
    assert FIRST in text and done["mode"] == "offline" and "quality" not in done and not api.calls


def test_only_guarded_hybrid_can_recover_independent_part_after_empty_search(api):
    # 问题后半句带单位限制，整句无匹配。前半句独立检索可找到原文。
    question = QUESTION + "观测台高多少米？"
    for options in ({}, {"guard": True, "generate": False}, {"guard": True, "method": "bm25"}):
        first, _, done = ask(api, question, **options)
        assert first["sources"] == [] and "recovery_probes" not in first["trace"]
        assert done["mode"] == "refused" and not api.calls
    cols = api.client.post("/api/compare", json={"question": question, "guard": True}).json()
    assert not cols["hybrid"]["sources"] and not api.calls
    api.replies = [dict(evidence="partial", ids=[1], gap="观测台高多少米"), draft(), verify()]
    first, text, done = ask(api, question, guard=True)
    assert first["trace"]["recovery_hits"] == 1 and len(first["trace"]["recovery_probes"]) == 2
    assert done["mode"] == "partial" and FIRST in text and "观测台高多少米" in text


@pytest.mark.parametrize("suffix", [
    "我昨天的订单号是多少？", "我今天可以申请退款吗？", "能否开具发票？",
    "SQ-A11 有什么权益？", "今天的天气怎么样？",
])
def test_recovery_does_not_bypass_restricted_intents(api, suffix):
    first, _, done = ask(api, QUESTION + suffix, guard=True)
    assert not first["sources"] and "recovery_probes" not in first["trace"]
    assert done["mode"] == "refused" and done["quality"]["calls"] == 0 and not api.calls


def test_prior_two_cards_require_clarification_but_explicit_card_does_not(api):
    upload(api.client, "卡.md", "# 年卡\n数学年卡售价 360 元。\n# 体验卡\n数学体验卡售价 9 元。")
    previous = "数学年卡和数学体验卡分别能用多久？"
    _, text, done = ask(api, "那它多少钱？", guard=True, previous_question=previous)
    assert done["mode"] == "clarify" and "卡" in text and "元" not in text and not api.calls
    api.replies = [plan(1), draft("数学年卡售价 360 元"), verify("数学年卡售价 360 元")]
    _, text, done = ask(api, "那数学年卡多少钱？", guard=True, previous_question=previous)
    assert done["mode"] == "cloud" and "360 元" in text


@pytest.mark.parametrize("evidence,mode", [("ambiguous", "clarify"), ("insufficient", "refused")])
def test_related_sources_are_not_enough_for_a_draft(api, evidence, mode):
    api.replies = [dict(evidence=evidence, ids=[], slot="lesson", gap=SENTINEL)]
    first, _, done = ask(api, guard=True)
    assert first["sources"] and done["mode"] == mode
    assert done["quality"]["calls"] == 1 and done["quality"]["used_ids"] == []


def test_named_lesson_weather_search_is_scoped_to_its_subtitles(api):
    for name in ("节气", "地理"):
        upload(api.client, name+".srt", f"1\n00:00:13,000 --> 00:00:42,000\n《{name}》秋天开始，天气变冷。")
    question = "《节气》讲秋天开始、天气变冷的这段字幕从几分几秒开始？"
    assert ask(api, question)[0]["sources"] == []
    for q in (question.replace("天气", "明天天气"), question.replace("节气", "其他课"), question+"天气预报呢？"):
        assert ask(api, q, guard=True)[0]["sources"] == [] and not api.calls
    api.replies = [plan(1), draft("从 00:00:13 开始"), verify("00:00:13,000")]
    info, text, done = ask(api, question, guard=True)
    assert [s["name"] for s in info["sources"]] == ["节气.srt"]
    assert "00:00:13" in text and done["quality"]["decision"] == "answer"


def test_missing_information_is_not_cited_as_a_positive_fact(api):
    api.replies = [dict(evidence="partial", ids=[1], gap="温度"),
                   draft([FIRST, "资料未说明温度。"]),
                   dict(checks=[dict(index=i, ok=True, quote=FIRST) for i in (1, 2)], complete=False)]
    _, text, done = ask(api, guard=True)
    assert text.count("[1]") == 1 and "资料未说明" not in text and done["mode"] == "partial"
