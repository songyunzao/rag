"""主 List 只存摘要和问答。检索详情按轮独立缓存，缓存缺失不影响恢复原问答。"""
from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import time
import zlib

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass
class Conversation:
    session_id: str
    manifest: str
    summary: str = ""
    title: str = ""
    updated_at: str = ""
    tokens: int = 0
    turns: list = field(default_factory=list)
    recent_ids: list = field(default_factory=list)
    # 旧会话只有摘要正文，无法据此推断历史压缩次数和最近压缩量。
    summary_count: int | None = None
    compressed_tokens: int | None = None

    def public(self):
        return dict(session_id=self.session_id, title=self.title, updated_at=self.updated_at,
                    tokens=self.tokens, summary=self.summary, turns=self.turns,
                    summary_count=self.summary_count, compressed_tokens=self.compressed_tokens)


class ChatStore:
    TTL = 24 * 3600
    # 与请求去重窗口一致。Redis 仅 64 MB，单会话额外缓存按编码后的值长度限额。
    DETAIL_TURNS = 128
    DETAIL_BUDGET = 256 * 1024
    PART_LIMIT = 16 * 1024
    RAW_LIMIT = 192 * 1024

    def __init__(self, client=None):
        self.client = client if client is not None else Redis(
            host="redis", socket_timeout=0.6, socket_connect_timeout=0.35,
            retry=Retry(NoBackoff(), 0), decode_responses=True)

    @staticmethod
    def key(owner):
        return "edumind:memory:v1:" + owner

    def read(self, owner, sid, manifest):
        rows = self.client.lrange(self.key(owner) + ":" + sid, 0, -1)
        if not rows:
            return None
        header = json.loads(rows[0])
        # 原文权限、启停或版本有变化时，历史引用和摘要不再注入，也不向前端返回。
        if header["manifest"] != manifest or header["session_id"] != sid:
            return None
        return Conversation(**header, turns=[json.loads(row) for row in rows[1:]])

    @staticmethod
    def _detail_keys(key, turns):
        # 原文、Trace、耗时一份，较大的 Prompt 单独一份。优先淘汰 Prompt。
        return [f"{key}:{turn['id']}:{part}" for part in ("result", "prompt") for turn in reversed(turns)]

    def _old_turns(self, key):
        rows = self.client.lrange(key, -self.DETAIL_TURNS, -1)
        turns = []
        for raw in rows:
            try:
                row = json.loads(raw)
            except ValueError:
                continue  # 某行损坏不应使整个会话无法删除，孤立缓存仍按 TTL 过期。
            if isinstance(row, dict) and "id" in row:
                turns.append(row)
        return turns

    def edit(self, owner, chat, position):
        # 调用方已经持有身份锁。LSET 仅替换标题所在头部或一条反馈，不打乱顺序、不续期。
        if position == 0:
            row = asdict(chat)
            del row["turns"]
        else:
            row = chat.turns[position - 1]
        self.client.lset(self.key(owner) + ":" + chat.session_id, position,
                         json.dumps(row, ensure_ascii=False, separators=(",", ":")))

    def write(self, owner, chat, previous=None):
        # 先完成所有序列化。RPUSH 和 LTRIM 同一事务发布，读者看不到一半新一半旧的摘要。
        index = self.key(owner)
        key = index + ":" + chat.session_id
        header = asdict(chat)
        turns = header.pop("turns")
        rows = [json.dumps(d, ensure_ascii=False, separators=(",", ":")) for d in [header, *turns]]
        expired = []
        if previous is not None:
            # 同一 ID 在资料更新后重开时，旧会话对上层不可见，仍应清掉旧版本详情。
            before = previous.turns[-self.DETAIL_TURNS:] or self._old_turns(key)
            keep = {t["id"] for t in turns[-self.DETAIL_TURNS:]} if previous.turns else set()
            expired = self._detail_keys(key, [t for t in before if t["id"] not in keep])
        ts = time.time()
        with self.client.pipeline(transaction=True) as pipe:
            if expired:
                pipe.delete(*expired)
            pipe.rpush(key, *rows)
            pipe.ltrim(key, -len(rows), -1)
            pipe.expire(key, self.TTL)
            pipe.zremrangebyscore(index, "-inf", ts - self.TTL)
            pipe.zadd(index, {chat.session_id: ts})
            pipe.expire(index, self.TTL)
            # 会话被后续问答续期时，删除屏障也要续期，避免旧原文再次提取已删除的偏好。
            pipe.expire(index + ":forgotten", self.TTL)
            pipe.execute()

    def _pack(self, chat, turn, value):
        # Redis 客户端按 UTF-8 解码，所以压缩结果还需转为 ASCII。禁止缓存超大明文。
        raw = json.dumps([chat.manifest, turn["time"], value], ensure_ascii=False,
                         separators=(",", ":")).encode()
        if len(raw) > self.RAW_LIMIT:
            return None
        blob = b64encode(zlib.compress(raw, 3)).decode("ascii")
        return blob if len(blob) <= self.PART_LIMIT else None

    def _unpack(self, blob, chat, turn):
        if not blob or len(blob) > self.PART_LIMIT:
            return None
        try:
            stream = zlib.decompressobj()
            raw = stream.decompress(b64decode(blob, validate=True), self.RAW_LIMIT + 1)
            if not stream.eof or len(raw) > self.RAW_LIMIT:
                return None
            manifest, stamp, data = json.loads(raw)
            if manifest == chat.manifest and stamp == turn["time"]:
                return data
        except (ValueError, TypeError, zlib.error):
            pass
        return None

    def save_detail(self, owner, chat, result, done):
        """只在主记录确认成功后执行。详情缓存独立过期，不随问答或改名续期。"""
        key = self.key(owner) + ":" + chat.session_id
        turns = chat.turns[-self.DETAIL_TURNS:]
        turn = turns[-1]
        # 核验模式的真实草稿 Prompt 可能比检索上下文更长，不能挤掉原文和链路。
        # 拷贝后再拆分，避免改变正在发送给浏览器的 SSE。
        prompts = result["prompt"]
        if "generation_prompt" in done.get("quality", {}):
            quality = dict(done["quality"])
            prompts = {"retrieval": prompts, "draft": quality.pop("generation_prompt")}
            done = dict(done, quality=quality)
        base = self._pack(chat, turn, {"result": dict(result, prompt=""), "done": done})
        if not base:
            return
        prompt = self._pack(chat, turn, prompts)
        keys = self._detail_keys(key, turns)
        additions = {keys[0]: base, keys[len(turns)]: prompt}
        evict = []
        if len(keys) * self.PART_LIMIT > self.DETAIL_BUDGET:
            # 超出理论上界才一次批量查长度，不读回历史大段文本。新引用优先于旧引用和 Prompt。
            with self.client.pipeline(transaction=False) as pipe:
                for k in keys:
                    pipe.strlen(k)
                sizes = pipe.execute()
            left = self.DETAIL_BUDGET
            retained = set()
            for i, (k, size) in enumerate(zip(keys, sizes)):
                if k in additions:
                    size = len(additions[k] or "")
                if not size:
                    continue
                # 详情已被 LRU 淘汰时，不为无法恢复的孤立 Prompt 占用预算。
                if size <= left and (i < len(turns) or i - len(turns) in retained):
                    left -= size
                    retained.add(i)
                else:
                    evict.append(k)
        with self.client.pipeline(transaction=True) as pipe:
            if evict:
                pipe.delete(*evict)
            for k, blob in additions.items():
                if blob and k not in evict:
                    pipe.set(k, blob, ex=self.TTL)
            pipe.execute()

    def restore(self, owner, chat):
        """仅恢复页面时批量加载。下轮模型输入、摘要和原始 List 都不会带上详情。"""
        output = chat.public()
        rows = [dict(t, feedback=t.get("feedback"), result=None, done=None) for t in chat.turns]
        output["turns"] = rows
        selected = rows[-self.DETAIL_TURNS:][::-1]
        if not selected:
            return output
        key = self.key(owner) + ":" + chat.session_id
        try:
            blobs = self.client.mget(self._detail_keys(key, rows[-self.DETAIL_TURNS:]))
        except (RedisError, UnicodeError):
            return output
        for i, row in enumerate(selected):
            detail = self._unpack(blobs[i], chat, row)
            if not isinstance(detail, dict):
                continue
            result, done = detail.get("result"), detail.get("done")
            if isinstance(result, dict) and isinstance(done, dict):
                prompt = self._unpack(blobs[i + len(selected)], chat, row)
                # 兼容只有检索 Prompt 的字符串缓存。过期时保留可独立展示的引用。
                if isinstance(prompt, dict):
                    if isinstance(done.get("quality"), dict) and isinstance(prompt.get("draft"), str):
                        done["quality"]["generation_prompt"] = prompt["draft"]
                    prompt = prompt.get("retrieval")
                row.update(result=dict(result, prompt=prompt if isinstance(prompt, str) else ""), done=done)
        return output

    def sessions(self, owner, manifest):
        index = self.key(owner)
        ids = self.client.zrevrange(index, 0, 99)
        with self.client.pipeline(transaction=False) as pipe:
            for sid in ids:
                pipe.lindex(index + ":" + sid, 0)
            rows = pipe.execute()
        result = []
        for sid, raw in zip(ids, rows):
            if raw:
                data = json.loads(raw)
                if data["manifest"] == manifest and data["session_id"] == sid:
                    result.append({k: data[k] for k in ("session_id", "title", "updated_at")})
        return result

    def remove(self, owner, sid):
        index = self.key(owner)
        key = index + ":" + sid
        expired = self._detail_keys(key, self._old_turns(key))
        with self.client.pipeline(transaction=True) as pipe:
            pipe.delete(key, *expired)
            pipe.zrem(index, sid)
            pipe.execute()

    def block_old_candidates(self, owner):
        # 用户删除后，其他旧会话日后压缩也不能重新注册先前的偏好。
        self.client.set(self.key(owner) + ":forgotten", now(), ex=self.TTL)

    def cutoff(self, owner):
        return self.client.get(self.key(owner) + ":forgotten") or ""
