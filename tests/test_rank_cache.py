"""不依赖外部网络，验证缓存键、损坏数据和故障时的精排契约。"""
from copy import deepcopy
import json
from types import SimpleNamespace

import httpx
import pytest
from redis.exceptions import RedisError

from edumind.query_cache import QueryCache
from edumind.refinement import rerank


class MemoryRedis:
    def __init__(self):
        self.data = {}
        self.error = ""

    def get(self, key):
        if self.error == "read":
            raise RedisError()
        return self.data.get(key)

    def set(self, key, value, ex):
        if self.error == "write":
            raise RedisError()
        assert ex == 300
        self.data[key] = value


@pytest.fixture
def setup_rank():
    cache = QueryCache()
    cache.client = MemoryRedis()
    hits = [dict(id=str(i), title="原文", text=str(i) + "段正文", location="第一章", version=1)
            for i in range(2)]
    rows = [dict(index=i, relevance_score=0.9, document="多余内容") for i in (1, 0)]
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"output": {"results": rows}})

    cloud = SimpleNamespace(settings=SimpleNamespace(embedding_key="test"),
                            client=lambda key: httpx.Client(transport=httpx.MockTransport(handler)))

    def ask(question="课程介绍", batch=hits, admin=False):
        info = {"rerank_calls": 0}
        ordered = rerank(cloud, question, batch, admin=admin, cache=cache, info=info)
        return info["rerank_cache"], info["rerank_calls"], ordered

    return ask, hits, rows, calls, cache.client


def test_key_and_projection(setup_rank, monkeypatch):
    ask, hits, _, calls, redis = setup_rank
    assert ask()[:2] == ("miss", 1)
    hits[0]["score"] = 0.12  # 初排分数不发给模型，本次展示时仍要用最新值。
    state, count, result = ask()
    assert (state, count) == ("hit", 0)
    assert [row["id"] for row in result] == ["1", "0"] and result[1]["score"] == 0.12
    assert len(calls) == 1
    stored, = redis.data.values()
    assert set(json.loads(stored)["rows"][0]) == {"index", "relevance_score"}
    assert all(word not in str(redis.data) for word in ("课程介绍", "段正文", "多余内容"))
    assert ask(admin=True)[0] == ask(question="不同问题")[0] == ask(batch=hits[::-1])[0] == "miss"
    for field, value in (("version", 2), ("id", "other"), ("text", "新内容")):
        batch = deepcopy(hits)
        batch[0][field] = value
        assert ask(batch=batch)[0] == "miss"
    monkeypatch.setattr("edumind.refinement.RERANK_MODEL", "another")
    assert ask()[0] == "miss"


def test_reject_invalid_data(setup_rank):
    ask, _, rows, calls, redis = setup_rank
    rows[1]["index"] = 1
    with pytest.raises(ValueError):
        ask()
    assert not redis.data and len(calls) == 1
    rows[1]["index"] = 0
    assert ask()[0] == "miss"
    key, = redis.data
    valid = json.loads(redis.data[key])
    for invalid in ("bad json", '{"key":"wrong"}', json.dumps(dict(valid, rows=rows[:1])),
                    json.dumps(dict(valid, rows=[rows[0], rows[0]])),
                    json.dumps(dict(valid, rows=[rows[0], dict(rows[1], relevance_score=float("inf"))]))):
        redis.data[key] = invalid
        assert ask()[:2] == ("error", 1)
        assert ask()[:2] == ("hit", 0)


@pytest.mark.parametrize("error", ["read", "write"])
def test_redis_failure_never_repeats_model(setup_rank, error):
    ask, _, _, calls, redis = setup_rank
    redis.error = error
    state, count, ordered = ask()
    assert (state, count, len(calls)) == ("error", 1, 1)
    assert [r["id"] for r in ordered] == ["1", "0"]
