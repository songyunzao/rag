"""Redis 复用问题向量和可选的精排分数。权限、原文和答案每次重新获取。"""
from hashlib import sha256
import json
import math
from threading import Lock


class QueryCache:
    TTL = 900
    RANK_TTL = 300

    def __init__(self):
        from redis import Redis
        from redis.backoff import NoBackoff
        from redis.retry import Retry

        # 缓存故障时直接请求向量模型，避免默认重试拖慢每次回答。
        self.client = Redis(host="redis", socket_timeout=0.35, socket_connect_timeout=0.35,
                            retry=Retry(NoBackoff(), 0))
        # 给相同问题的首次并发访问排队。固定数量的锁，避免按问题无限增长。
        self.guards = [Lock() for _ in range(64)]
        # 独立锁组，避免慢精排占用向量缓存的锁。只合并同一进程内的请求。
        self.rank_guards = [Lock() for _ in range(64)]

    def resolve(self, model, query, admin, compute):
        from redis.exceptions import RedisError

        digest = sha256(f"{model}\0{int(admin)}\0{query}".encode()).hexdigest()
        key = f"edumind:q:v1:{digest}"
        with self.guards[int(digest[:2], 16) % len(self.guards)]:
            failed = False
            try:
                raw = self.client.get(key)
                if raw is not None:
                    data = json.loads(raw)
                    vector = data["embedding"]
                    if (data["key"] == digest and isinstance(vector, list)
                            and (model != "text-embedding-v3" or len(vector) == 1024)
                            and math.isclose(math.hypot(*vector), 1, abs_tol=1e-6)):
                        return vector, "hit"
                    failed = True
            except (RedisError, ValueError, TypeError, KeyError, OverflowError):
                failed = True

            # API 异常交给调用方处理，绝不把异常、空结果或降级结果写入缓存。
            vector = compute()
            try:
                self.client.set(key, json.dumps({"key": digest, "embedding": vector},
                                                allow_nan=False), ex=self.TTL)
            except RedisError:
                failed = True
            return vector, "error" if failed else "miss"

    def resolve_rank(self, payload, hits, admin, fetch, validate):
        from redis.exceptions import RedisError

        # 精排按输入位置返回分数。保留顺序，并将角色、片段版本、模型及完整输入纳入摘要。
        identity = [bool(admin), [(h["id"], h["version"]) for h in hits], payload]
        digest = sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")).encode()).hexdigest()
        key = "edumind:rank:v1:" + digest
        with self.rank_guards[int(digest[:2], 16) % len(self.rank_guards)]:
            # 等待者拿到锁之后才读 Redis，前一个请求已写入时就不再付费调用。
            state = "miss"
            try:
                raw = self.client.get(key)
                if raw is not None:
                    cached = json.loads(raw)
                    if cached["key"] == digest:
                        return validate(cached["rows"]), "hit"
                    state = "error"
            except (RedisError, ValueError, TypeError, KeyError, OverflowError):
                state = "error"

            # 外呼与响应校验独立于缓存异常处理。模型失败沿用初排回退，写失败也不重复外呼。
            rows = validate(fetch())
            try:
                self.client.set(key, json.dumps({"key": digest, "rows": rows}, allow_nan=False),
                                ex=self.RANK_TTL)
            except RedisError:
                state = "error"
            return rows, state
