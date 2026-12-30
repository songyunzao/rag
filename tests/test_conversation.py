"""从上传、问答、SSE 到历史恢复走真实应用；外部模型、Redis 命令和长期向量库用内存替身。"""
from contextlib import nullcontext
import json
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from edumind.api import create_app, Query
from edumind.chat_store import ChatStore, now
from edumind.config import Settings
from edumind.conversation import MemoryManager
from edumind.service import CHAT_URL


SESSIONS = "/api/memory/sessions"
ITEMS = "/api/memory/items"
Q = "数学年卡多少钱？"
A = "数学年卡售价 360 元。[1]"
PREF = "我喜欢通过生活中的例子学习数学"


class RedisStub:
    """仅模拟 ChatStore 需要的命令；真实序列化、键名、版本检查都由 ChatStore 执行。"""
    def __init__(self):
        self.data = {}
        self.headers = []

    def pipeline(self, transaction):
        self.headers = []
        return nullcontext(self)

    def execute(self):
        return self.headers

    def lrange(self, key, start, end):
        assert end == -1
        return self.data.get(key, [])[start:]

    def lindex(self, key, pos):
        self.headers.append(self.data[key][pos] if key in self.data else None)

    def lset(self, key, pos, value):
        self.data[key][pos] = value

    def rpush(self, key, *rows):
        self.data.setdefault(key, []).extend(rows)

    def ltrim(self, key, start, end):
        self.data[key] = self.lrange(key, start, end)

    def expire(self, key, ttl):
        assert ttl == 86400

    def zadd(self, key, scores):
        self.data.setdefault(key, {}).update(scores)

    def zremrangebyscore(self, key, start, end):
        assert start == "-inf"
        self.data[key] = {k: v for k, v in self.data.get(key, {}).items() if v > end}

    def zrevrange(self, key, start, end):
        scores = self.data.get(key, {})
        return sorted(scores, key=scores.get, reverse=True)[start:end + 1]

    def zrem(self, key, member):
        self.data.get(key, {}).pop(member, None)

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)

    def mget(self, keys):
        return [self.data.get(key) for key in keys]

    def strlen(self, key):
        self.headers.append(len(self.data.get(key, "")))

    def set(self, key, value, ex):
        self.expire(key, ex)
        self.data[key] = value

    def get(self, key):
        return self.data.get(key)


class Preferences:
    enabled = True

    def __init__(self):
        self.data = {}

    def save(self, owner, session_id, items):
        for item in items:
            self.data.setdefault(owner, {})[item["type"]] = dict(
                item, id=str(uuid4()), updated_at=now(), source_session_id=session_id)
        return [self.data[owner][x["type"]] for x in items]

    def list_items(self, owner):
        return list(self.data.get(owner, {}).values())

    def search(self, owner, vector):
        return self.list_items(owner)

    def forget(self, owner, item_id):
        for row in self.list_items(owner):
            if row["id"] == item_id:
                del self.data[owner][row["type"]]
                return True
        return False

    def clear(self, owner):
        self.data.pop(owner, None)


def upload(client, price):
    text = f"数学年卡售价 {price} 元，包含月度答疑。\n# 半年卡\n数学半年卡售价 210 元。"
    res = client.post("/api/documents", files={"file": ("学费.md", text)})
    assert res.status_code == 200
    return res.json()


@pytest.fixture
def api(tmp_path, monkeypatch):
    state = SimpleNamespace(streams=[], summaries=[], cut=False, invalid=False)

    def dispatch(self, request):
        # 不允许意外模型调用绕过模拟响应。
        assert str(request.url) == CHAT_URL
        body = json.loads(request.content)
        if body["stream"]:
            state.streams.append(body["messages"])
            chunk = {"choices": [{"delta": {"content": A}}]}
            end = "" if state.cut else "data: [DONE]\n\n"
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\n{end}")
        payload = json.loads(body["messages"][-1]["content"])
        state.summaries.append(payload)
        result = {"summary": "曾咨询年卡。", "keep": [1] if payload["candidates"] else []}
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length" if state.invalid else "stop",
            "message": {"content": json.dumps(result)},
        }]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", dispatch)
    monkeypatch.setattr("edumind.library.save_json", lambda *_: None)
    app = create_app(Settings(root=tmp_path, password="demo", chat_key="mock"))
    state.manager = MemoryManager(app.state.service, ChatStore(RedisStub()), Preferences())
    app.state.memory = state.manager
    state.c = TestClient(app)
    state.other = TestClient(app)
    state.sid = str(uuid4())
    state.path = f"{SESSIONS}/{state.sid}"
    assert state.c.post("/api/login", json={"password": "demo"}).json()["admin"]
    state.doc = upload(state.c, 360)
    assert state.other.get("/api/status").json()["memory_available"]
    return state


def ask(api, q=Q, client=None, **kwargs):
    body = {"session_id": api.sid, "request_id": str(uuid4()), "question": q, "method": "bm25", **kwargs}
    response = (client or api.c).post("/api/ask", json=body)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(s.removeprefix("data: ")) for s in response.iter_lines() if s]


def test_followup_history_and_replay(api):
    rid = str(uuid4())
    assert ask(api, request_id=rid)[-1]["memory"]["recent_turns"] == 1
    assert ask(api, request_id=rid)[0]["type"] == "error"
    assert len(api.streams) == 1
    followup = ask(api, "那半年呢？", previous_question="科学年卡多少钱？")
    assert "数学" in followup[0]["query"] and "半年卡" in followup[0]["query"]
    messages = api.streams[-1]
    assert [(m["role"], m["content"]) for m in messages[1:-1]] == [("user", Q), ("assistant", A)]
    assert len(api.c.get(api.path).json()["turns"]) == 2
    assert [r["session_id"] for r in api.c.get(SESSIONS).json()] == [api.sid]
    assert api.c.delete(api.path).status_code == 200
    assert api.c.get(api.path).status_code == 404


def test_browser_role_and_version_scope(api):
    first = ask(api)
    path = f'{api.path}/turns/{first[-1]["memory"]["turn_id"]}'
    # 两个浏览器即使使用同一角色、同一个会话 ID，也只能看到自己的聊天。
    api.other.post("/api/login", json={"password": "demo"})
    assert api.other.get(api.path).status_code == 404
    assert api.other.patch(path, json={"feedback": "down"}).status_code == 404
    assert api.other.patch(api.path, json={"title": "另一个人"}).status_code == 404
    assert api.other.get(SESSIONS).json() == []
    assert ask(api, client=api.other)[-1]["memory"]["recent_turns"] == 1
    assert len(api.streams[-1]) == 2
    assert not api.c.post("/api/logout").json()["admin"]
    assert api.c.get(api.path).status_code == 404
    api.c.post("/api/login", json={"password": "demo"})
    assert upload(api.c, 420)["version"] == 2
    assert api.other.get(api.path).status_code == 404 and api.c.get(SESSIONS).json() == []
    assert api.c.patch(api.path, json={"title": "新资料"}).status_code == 404
    assert api.c.patch(path, json={"feedback": "up"}).status_code == 404
    result = ask(api, generate=False)
    assert "420" in result[0]["prompt"] and "360" not in result[0]["prompt"]
    assert result[-1]["memory"]["recent_turns"] == 1
    assert "360" not in api.c.get(api.path).json()["turns"][0]["result"]["prompt"]


def test_legacy_request_and_experiment_ignore_saved_chats(api):
    ask(api)
    before = api.c.get(api.path).json()
    old = ask(api, "那半年呢？", session_id=None, previous_question=Q)
    assert "数学" in old[0]["query"] and "memory" not in old[-1]
    assert len(api.streams[-1]) == 2
    result = api.c.post("/api/compare", json={"session_id": api.sid, "question": Q}).json()
    assert set(result) == {"bm25", "vector", "hybrid"}
    assert api.c.get(api.path).json() == before
    assert api.c.post("/api/ask", json={"session_id": "bad:key", "question": Q}).status_code == 422


def test_unfinished_refused_or_sensitive_turns_are_not_saved(api):
    api.cut = True
    assert ask(api)[-1]["mode"] == "fallback"
    api.cut = False
    assert ask(api, "冥王星的气温是多少？")[-1]["mode"] == "refused"
    assert ask(api, "请记住，我的密码是测试值")[-1]["memory"]["saved"] == 0
    assert api.c.get(api.path).status_code == 404
    assert not api.c.get(ITEMS).json()


def test_disconnect_before_done_releases_session_lock(api):
    service = api.manager.service
    params = Query(session_id=api.sid, question=Q, method="bm25")
    view = service.catalog.snapshot(True)
    stream = api.manager.events("owner", params, True, view, perf_counter())
    assert next(stream)["type"] == "retrieval"
    assert next(stream)["type"] == "delta"
    parallel = api.manager.events("owner", params, True, view, perf_counter())
    assert next(parallel)["type"] == "error"
    stream.close()
    # 中断后可以再次提交，此时没有上一轮的半条回答。
    saved = list(api.manager.events("owner", params, True, view, perf_counter()))
    assert saved[-1]["memory"]["recent_turns"] == 1 and len(api.streams[-1]) == 2


@pytest.mark.parametrize("stage", ["read", "write"])
def test_redis_failure_preserves_answer_and_history(api, monkeypatch, stage):
    ask(api)
    before = api.c.get(api.path).json()

    def fail(*args):
        raise RedisError("internal-secret")

    with monkeypatch.context() as patch:
        patch.setattr(api.manager.store, stage, fail)
        result = ask(api)
        assert result[-1]["mode"] == "cloud"
        assert "".join(s["text"] for s in result if s["type"] == "delta") == A
        assert result[-1]["memory"]["warning"] and "internal-secret" not in str(result)
        assert "turn_id" not in result[-1]["memory"]
        if stage == "read":
            assert len(api.streams[-1]) == 2
            assert api.c.get(api.path).status_code == 503
    assert api.c.get(api.path).json() == before


def test_summary_failure_retry_and_replay_after_compression(api):
    # 预算设为三轮。前两轮未触发，第三轮达到阈值时模拟云端输出截断。
    first = str(uuid4())
    used = ask(api, request_id=first)[-1]["memory"]["tokens"]
    api.manager.budget = used * 3
    ask(api)
    assert not api.summaries
    api.invalid = True
    old_events = ask(api)
    assert not any(s["type"] == "compressing" for s in old_events)
    stats = old_events[-1]["memory"]
    assert not stats["summarized"] and stats["warning"]
    assert stats["compressed_tokens"] == 0 and stats["summary_count"] == 0
    assert stats["compression_ms"] >= 0
    before = api.c.get(api.path).json()
    assert not before["summary"] and len(before["turns"]) == 3
    api.invalid = False
    events = ask(api, progress=True)
    assert [e["type"] for e in events][-2:] == ["compressing", "done"]
    stats = events[-1]["memory"]
    assert stats["summarized"] and not stats["warning"]
    assert stats["compressed_tokens"] == 2 * used and stats["summary_count"] == 1
    assert stats["compression_ms"] >= 0
    after = api.c.get(api.path).json()
    assert after["summary_count"] == 1 and after["compressed_tokens"] == 2 * used
    assert not any(first in key for key in api.manager.store.client.data)
    assert api.c.patch(f"{api.path}/turns/{first}", json={"feedback": "up"}).status_code == 404
    assert after["summary"] == "曾咨询年卡。" and len(after["turns"]) == 2
    assert len(api.summaries[-1]["turns"]) == 2
    assert ask(api, request_id=first)[0]["type"] == "error"
    repeated = ask(api)
    assert repeated[-1]["memory"]["summary_count"] == 2
    assert repeated[-1]["memory"]["compressed_tokens"] == used
    assert repeated[-1]["memory"]["budget"] == 3 * used
    assert after["summary"] in repeated[0]["prompt"]
    assert api.summaries[-1]["previous_summary"] == after["summary"]


def test_explicit_preference_cross_session_and_owner(api):
    saved = ask(api, "请记住，" + PREF)
    assert saved[-1]["memory"]["saved"] == 1 and not api.streams
    assert api.c.get(api.path).status_code == 404
    item, = api.c.get(ITEMS).json()
    assert item["content"] == PREF
    result = ask(api, session_id=str(uuid4()))
    assert result[-1]["memory"]["recalled"] == 1 and PREF in result[0]["prompt"]
    api.other.post("/api/login", json={"password": "demo"})
    path = f'{ITEMS}/{item["id"]}'
    assert api.other.get(ITEMS).json() == []
    assert api.other.delete(path).status_code == 404
    assert PREF not in ask(api, client=api.other)[0]["prompt"]
    assert api.c.delete(path).status_code == 200 and not api.c.get(ITEMS).json()
    assert ask(api, "删除账号后还能学习吗？")[-1]["mode"] != "memory"


@pytest.mark.parametrize("forget", [False, True])
def test_only_extract_valid_candidates_and_respect_user_deletion(api, forget):
    # 明确遗忘前的原文仍在其他会话，不允许晚到的摘要作业把偏好重新写回。
    result = ask(api, PREF + "。" + Q)
    assert result[-1]["memory"]["recent_turns"] == 1
    if forget:
        ask(api, "记住，" + PREF, session_id=str(uuid4()))
        assert api.c.delete(ITEMS).status_code == 200
    else:
        assert api.c.delete(f"{ITEMS}/{uuid4()}").status_code == 404
    api.manager.budget = 120
    for _ in range(6):
        if ask(api)[-1]["memory"]["summarized"]:
            break
    assert api.summaries[0]["candidates"]
    assert [row["content"] for row in api.c.get(ITEMS).json()] == ([] if forget else [PREF])


def test_detail_feedback_and_rename_round_trip(api):
    events = ask(api, progress=True)
    assert [event["type"] for event in events] == ["retrieval", "delta", "done"]
    stats = events[-1]["memory"]
    assert stats["budget"] == 15000 and stats["read_ms"] >= 0
    assert stats["compressed_tokens"] == 0 and stats["compression_ms"] is None
    path = f'{api.path}/turns/{stats["turn_id"]}'
    restored = api.c.get(api.path).json()
    turn, = restored["turns"]
    assert turn["result"] == events[0] and turn["done"] == events[-1]
    assert restored["budget"] == stats["budget"] and turn["feedback"] is None
    raw = api.manager.store.client.data
    key, = [k for k in raw if k.endswith(api.sid)]
    assert "prompt" not in raw[key][1] and "sources" not in raw[key][1]
    for rating in ("up", "down", None, "up"):
        assert api.c.patch(path, json={"feedback": rating}).json() == {"ok": True, "feedback": rating}
        assert api.c.get(api.path).json()["turns"][0]["feedback"] == rating
    assert api.c.patch(api.path, json={"title": "  新标题 "}).json() == {"ok": True, "title": "新标题"}
    assert api.c.get(SESSIONS).json()[0]["title"] == "新标题"
    # 继续提问不会重置手工标题、上一条评价或当时的耗时。
    ask(api, "那半年呢？")
    restored = api.c.get(api.path).json()
    assert restored["title"] == "新标题" and restored["summary_count"] == 0
    assert restored["turns"][0] == dict(turn, feedback="up")
    assert len(api.streams) == 2 and not api.summaries
    assert api.c.delete(api.path).status_code == 200 and not any(api.sid in k for k in raw)


def test_draft_and_retrieval_prompt_expire_without_evicting_sources(api):
    result, _, event = ask(api)
    store = api.manager.store
    raw = store.client.data
    key, = [k for k in raw if k.endswith(api.sid)]
    owner = key.split(":")[-2]
    chat = store.read(owner, api.sid, json.loads(raw[key][0])["manifest"])
    done = dict(event, quality={"generation_prompt": "草稿依据", "calls": 3})
    store.save_detail(owner, chat, result, done)
    restored, = api.c.get(api.path).json()["turns"]
    assert restored["done"]["quality"]["generation_prompt"] == "草稿依据"
    assert restored["result"] == result
    raw.pop(next(k for k in raw if k.endswith(":prompt")))
    retained, = api.c.get(api.path).json()["turns"]
    assert retained["result"] == dict(result, prompt="")
    assert retained["done"]["quality"] == {"calls": 3}
    assert done["quality"]["generation_prompt"] == "草稿依据"


def test_edit_validation_and_concurrent_ask(api):
    ask(api)
    store = api.manager.store
    key, = [k for k in store.client.data if k.endswith(api.sid)]
    owner = key.split(":")[-2]
    restored = api.c.get(api.path).json()
    path = f'{api.path}/turns/{restored["turns"][0]["id"]}'
    for title in ("     ", "数\n学", "x" * 43):
        assert api.c.patch(api.path, json={"title": title}).status_code == 422
    for invalid in ({}, {"feedback": "maybe"}, {"feedback": True}, {"feedback": "up", "answer": "改写"}):
        assert api.c.patch(path, json=invalid).status_code == 422
    with api.manager.exclusive(owner):
        assert api.c.patch(api.path, json={"title": "其他"}).status_code == 409
        assert api.c.patch(path, json={"feedback": "down"}).status_code == 409
    assert api.c.get(api.path).json() == restored


def test_legacy_chat_and_missing_metadata_do_not_hide_turns(api, monkeypatch):
    events = ask(api)
    store = api.manager.store
    raw = store.client.data
    key, = [k for k in raw if k.endswith(api.sid)]
    header = json.loads(raw[key][0])
    del header["summary_count"], header["compressed_tokens"]
    raw[key][0] = json.dumps(header)
    raw.pop(next(k for k in raw if k.endswith(":prompt")))
    legacy = api.c.get(api.path).json()
    assert legacy["summary_count"] is None and legacy["compressed_tokens"] is None
    assert legacy["turns"][0]["result"] == dict(events[0], prompt="")
    raw[next(k for k in raw if k.endswith(":result"))] = "broken"
    assert api.c.get(api.path).json()["turns"][0]["result"] is None

    def fail(*args):
        raise RedisError("internal-secret")

    monkeypatch.setattr(store.client, "mget", fail)
    monkeypatch.setattr(store, "save_detail", fail)
    new = ask(api)
    assert new[-1]["memory"]["turn_id"] and new[-1]["memory"]["warning"]
    history = api.c.get(api.path).json()
    assert [t["answer"] for t in history["turns"]] == [A, A]
    assert all(t["result"] is None and t["done"] is None for t in history["turns"])


def test_prefer_sources_to_prompts_when_detail_budget_is_tight(api):
    store = api.manager.store
    events = ask(api)
    raw = store.client.data
    base = next(len(v) for k, v in raw.items() if k.endswith(":result"))
    # 限额只够存两份引用详情，Prompt 被优先淘汰。长度计算按实际压缩结果进行。
    store.DETAIL_BUDGET = base * 2 + 256
    ask(api)
    before, latest = api.c.get(api.path).json()["turns"]
    assert before["result"] == dict(events[0], prompt="")
    assert latest["result"]["sources"] and latest["done"]["mode"] == "cloud"
    assert sum(len(v) for k, v in raw.items() if k.endswith((":prompt", ":result"))) <= store.DETAIL_BUDGET
    # 之后即使单份详情超限，完整对话仍可恢复。
    store.PART_LIMIT = 10
    ask(api)
    last = api.c.get(api.path).json()["turns"][-1]
    assert last["result"] is None and last["answer"] == A


def test_memory_save_failure_after_compress_does_not_report_saved_turn(api, monkeypatch):
    used = ask(api)[-1]["memory"]["tokens"]
    api.manager.budget = used * 3
    ask(api)
    before = api.c.get(api.path).json()

    def fail(*args):
        raise RedisError("write failed")

    monkeypatch.setattr(api.manager.store, "write", fail)
    events = ask(api, progress=True)
    assert events[-2]["type"] == "compressing" and len(api.summaries) == 1
    stats = events[-1]["memory"]
    assert not stats["summarized"] and not stats["summary_count"] and not stats["compressed_tokens"]
    assert "turn_id" not in stats and stats["warning"]
    assert api.c.get(api.path).json() == before


def test_history_denied_when_manifest_changes_during_restore(api, monkeypatch):
    ask(api)
    store = api.manager.store
    restore = store.restore

    def change_between_reads(owner, chat):
        result = restore(owner, chat)
        service = api.manager.service
        service.catalog.publish(service.library.toggle, api.doc["id"], False)
        return result

    monkeypatch.setattr(store, "restore", change_between_reads)
    response = api.c.get(api.path)
    assert response.status_code == 503 and "360" not in response.text
    assert api.c.get(api.path).status_code == 404

