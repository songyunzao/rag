"""EduMind 三层记忆。只包装具有会话 ID 的问答，检索实验和旧请求不接入这里。"""
from contextlib import contextmanager
from hashlib import sha256
import json
import re
from threading import Lock
from time import perf_counter
from uuid import uuid4

from redis.exceptions import RedisError

from .chat_store import ChatStore, Conversation, now
from .long_memory import LongMemory
from .memory_summary import compress, explicit_item, is_sensitive, split_history, turn_tokens
from .retrieval import _COURSE, _PLAN


class Busy(Exception):
    """当前身份有尚未结束的写操作。"""


def scope(view):
    # 与知识库版本绑定，原始文档未纳入 Redis key。
    return sha256(json.dumps(view.manifest).encode()).hexdigest()


def history_hint(question, turns, summary):
    """优先沿用原上轮补全。明确要求对比时，找回最近提及的两个卡种。"""
    previous = turns[-1]["query"] if turns else ""
    if re.search(r"这两|那两|两张|两种|两者|刚才.*对比", question):
        context = "\n".join([summary, *(t["query"] for t in turns)])
        topics = _COURSE.findall(context)
        plans = list(dict.fromkeys(reversed(_PLAN.findall(context))))[:2]
        if len(plans) == 2:
            return " ".join([*topics[-1:], *reversed(plans)])
    # 限定在课程与卡种，避免把摘要中的个人信息发送到检索接口。
    if not previous and summary:
        previous = " ".join(_COURSE.findall(summary)[-1:] + _PLAN.findall(summary)[-1:])
    return previous[-2000:]


class TurnContext:
    def __init__(self, manager, owner, chat, data):
        self.manager = manager
        self.owner = owner
        self.chat = chat
        self.data = data
        self.prompt = None
        self.warning = ""
        self.summarized = False
        self.saved = 0
        self.recalled = 0
        self.turn_id = None
        self.read_ms = None
        self.recall_ms = None
        self.compressed_tokens = 0
        self.compression_ms = None

    def recall(self, vector, has_docs):
        if not has_docs:
            return
        # 摘要服务暂时失败也要限制下一轮的上下文，原 Redis 记录仍可重试。
        recent, used = [], 0
        for row in reversed(self.chat.turns):
            used += turn_tokens(row)
            if used > self.manager.budget:
                break
            recent.append({"question": row["question"], "answer": row["answer"]})
        items = []
        if self.data.generate and self.manager.service.settings.chat_key and self.manager.long.enabled:
            start = perf_counter()
            try:
                items = self.manager.long.search(self.owner, vector)
            except Exception:
                self.warning += "长期记忆暂不可用，已按本轮资料回答。"
            finally:
                self.recall_ms = round((perf_counter() - start) * 1000, 2)
        self.recalled = len(items)
        if recent or items or self.chat.summary:
            self.prompt = {"turns": recent[::-1], "summary": self.chat.summary,
                           "preferences": [r["content"] for r in items]}

    def stats(self):
        stats = dict(recent_turns=len(self.chat.turns), tokens=self.chat.tokens,
                     summarized=self.summarized, saved=self.saved, recalled=self.recalled,
                     warning=self.warning, budget=self.manager.budget, read_ms=self.read_ms,
                     summary_count=self.chat.summary_count, compressed_tokens=self.compressed_tokens,
                     compression_ms=self.compression_ms)
        if self.turn_id:
            stats["turn_id"] = self.turn_id
        return stats

    def _save_candidates(self, older, candidates):
        if not candidates:
            return
        if not self.manager.long.enabled:
            self.warning += "未配置向量服务，本次仅生成会话摘要。"
            return
        # 晚压缩的旧对话不能覆盖新偏好，也不能复活已遗忘的记录。
        cutoff = self.manager.store.cutoff(self.owner)
        updated = {i["type"]: i["updated_at"] for i in self.manager.long.list_items(self.owner)}
        fresh = []
        for item in candidates:
            since = max(cutoff, updated.get(item["type"], ""))
            if any(t["time"] > since and item["content"] in t["question"] for t in older):
                fresh.append(item)
        self.saved = len(self.manager.long.save(self.owner, self.chat.session_id, fresh))

    def finish(self, query, answer):
        chat, data = self.chat, self.data
        if not answer.strip() or is_sensitive(answer):
            self.warning += "本轮未保存。"
            return
        stamp = now()
        rid = data.request_id or str(uuid4())
        turns = chat.turns + [dict(id=rid, question=data.question, answer=answer, query=query, time=stamp)]
        older, recent = split_history(turns, self.manager.budget)
        summary = chat.summary
        count, removed = chat.summary_count, chat.compressed_tokens
        summarized = False
        if older and data.generate and self.manager.service.settings.chat_key:
            if data.progress:
                yield {"type": "compressing"}
            start = perf_counter()
            try:
                new_summary, items = compress(self.manager.service.cloud, summary, older)
                self._save_candidates(older, items)
                # 旧会话如已有摘要但没有次数，无法精确推断历史总数。
                if count is not None or not summary:
                    count = (count or 0) + 1
                removed = sum(map(turn_tokens, older))
                summary, turns = new_summary, recent
                summarized = True
            except Exception:
                # 输出格式错误、云调用失败、向量写入失败均不发布半份摘要。
                self.warning += "记忆压缩未完成，保留原对话待下次重试。"
            finally:
                self.compression_ms = round((perf_counter() - start) * 1000, 2)
        tokens = sum(map(turn_tokens, turns))
        if tokens > self.manager.budget * 2:
            self.warning += "历史暂存已满，本轮未写入。开启模型回答后可重试压缩。"
            return
        revised = Conversation(chat.session_id, chat.manifest, summary, chat.title or data.question[:42],
                               stamp, tokens, turns, (chat.recent_ids + [rid])[-128:],
                               summary_count=count, compressed_tokens=removed)
        try:
            self.manager.store.write(self.owner, revised, chat)
            self.chat = revised
            if summarized:
                self.summarized = True
                self.compressed_tokens = removed
            # 极长单轮可能被直接压入摘要，不能将其 ID 作为仍可反馈的原始问答返回。
            if turns and turns[-1]["id"] == rid:
                self.turn_id = rid
        except RedisError:
            self.warning += "Redis 不可用，本轮未确认保存。"


_REMEMBER = re.compile(r"^(?:以后|今后)?(?:请你?|麻烦你|我希望你|你)?(?:帮我)?(?:记住|记一下|记下|记着)")
_SHOW = re.compile(r"^(?:请)?(?:列出我的长期记忆|查看长期记忆|你(?:还)?记得我什么|你记住了什么|我的(?:学习|回答)?偏好是什么)[？?。]?$")
_FORGET = re.compile(r"^(?:请你?|麻烦你|你)?(?:帮我)?(?:忘记|忘掉|删除|清空)(.+)$")


class MemoryManager:
    def __init__(self, service, store=None, long=None, budget=15000):
        self.service = service
        self.store = store or ChatStore()
        self.long = long or LongMemory(service.cloud)
        self.budget = budget
        self._active = set()
        self._lock = Lock()

    @contextmanager
    def exclusive(self, owner):
        # 本项目的单 worker 模式。只锁定同一浏览器身份，不跨云调用持有全局锁。
        with self._lock:
            if owner in self._active:
                raise Busy()
            self._active.add(owner)
        try:
            yield
        finally:
            with self._lock:
                self._active.discard(owner)

    def forget(self, owner, item_id=None):
        if item_id is not None and not any(r["id"] == item_id for r in self.long.list_items(owner)):
            return False
        self.store.block_old_candidates(owner)
        if item_id is not None:
            return self.long.forget(owner, item_id)
        self.long.clear(owner)
        return True

    def command(self, ctx):
        q = ctx.data.question
        remember = _REMEMBER.match(q)
        forget = _FORGET.fullmatch(q)
        # “忘记密码怎么办”“删除课程后还能学习吗”属于普通课程问答。
        if forget and not re.match(r"^[ ，,：:]*(?:我|全部长期记忆|所有长期记忆|长期记忆|这条记忆|回答|用|先给|分点)", forget[1]):
            return None
        if forget and re.search(r"[?？]|怎么|是否|能否|[吗呢]。?$", q):
            return None
        show = _SHOW.fullmatch(q)
        if not (remember or show or forget):
            return None
        if not self.long.enabled:
            return "当前未启用长期记忆。"
        if remember:
            item = explicit_item(q)
            if not item:
                return "这条信息没有保存。请只描述一项明确的非敏感偏好，例如“请记住，我喜欢用例子学习”。"
            if not ctx.data.generate:
                return "请先打开模型回答，再请求保存偏好。"
            ctx.saved = len(self.long.save(ctx.owner, ctx.chat.session_id, [item]))
            return "已记住：" + item["content"]
        records = self.long.list_items(ctx.owner)
        if show:
            ctx.recalled = len(records)
            return ("已保存的长期记忆：\n" + "\n".join("• " + r["content"] for r in records)
                    if records else "当前没有保存的长期记忆。")
        target = forget[1].strip(" ，,。！!：:")
        if target in {"我的所有长期记忆", "全部长期记忆", "所有长期记忆", "我的全部长期记忆"}:
            self.forget(ctx.owner)
            return "已清空当前身份的长期记忆，原对话仍保留。"
        matches = [r for r in records if r["content"] == target]
        if len(matches) == 1 and self.forget(ctx.owner, matches[0]["id"]):
            return "已删除这条长期记忆，原对话仍保留。"
        if "记忆" not in target and "偏好" not in target:
            return None
        return "请在「记忆管理」中选择要删除的具体条目。"

    def events(self, owner, data, admin, view, started):
        try:
            with self.exclusive(owner):
                yield from self._events(owner, data, admin, view, started)
        except Busy:
            yield {"type": "error", "message": "当前身份正在处理另一条请求，请稍后重试。"}

    def _events(self, owner, data, admin, view, started):
        identity = scope(view)
        failed = False
        start = perf_counter()
        try:
            chat = self.store.read(owner, data.session_id, identity)
        except (RedisError, ValueError, KeyError, TypeError):
            failed, chat = True, None
        read_ms = round((perf_counter() - start) * 1000, 2)
        if chat and data.request_id in chat.recent_ids:
            yield {"type": "error", "message": "本轮已经保存，请勿重复提交。"}
            return
        ctx = TurnContext(self, owner, chat or Conversation(
            data.session_id, identity, summary_count=None if failed else 0), data)
        ctx.read_ms = read_ms
        if failed:
            ctx.warning = "会话读取失败，已暂时跳过对话记忆。"
        if is_sensitive(data.question) and _REMEMBER.match(data.question):
            reply = "涉及敏感信息，没有保存。请不要发送密码、密钥或私人联系方式。"
        else:
            try:
                reply = self.command(ctx)
            except Exception:
                reply = "记忆服务暂不可用，请稍后查看记忆管理确认结果。"
                ctx.warning += "本次操作未确认。"
        if reply is not None:
            # 记住和遗忘命令不参与教材检索，也不让后续摘要恢复已删除的记忆。
            yield dict(type="retrieval", query=data.question, method=data.method, embedding="无需检索",
                       sources=[], prompt="", trace={}, elapsed_ms=0, warning="")
            yield dict(type="delta", text=reply)
            yield dict(type="done", mode="memory", warning="", memory=ctx.stats(),
                       elapsed_ms=round((perf_counter() - started) * 1000, 2))
            return
        previous = history_hint(data.question, ctx.chat.turns, ctx.chat.summary)
        params = data.model_copy(update={"previous_question": previous})
        query, answer, result = data.question, [], None
        for event in self.service.events(params, admin, chunks=view, started=started,
                                         memory=None if failed else ctx):
            if event["type"] == "retrieval":
                query = event["query"]
                result = event
            elif event["type"] == "delta":
                answer.append(event["text"])
            elif event["type"] == "done":
                # 未收到完整 done、不可信的回退和拒答都不能污染历史。
                if not failed and event["mode"] in ("cloud", "partial", "offline"):
                    try:
                        if is_sensitive(data.question):
                            ctx.warning += "本轮包含敏感字段，未写入记忆。"
                        else:
                            self.service.catalog.check(view, admin)
                            yield from ctx.finish(query, "".join(answer))
                    except Exception:
                        ctx.warning += "记忆保存未完成，已保留本轮回答。"
                event["memory"] = ctx.stats()
                # 将摘要、向量写入和会话发布耗时也计入本轮服务端总耗时。
                event["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
                if ctx.turn_id and result is not None:
                    try:
                        self.store.save_detail(owner, ctx.chat, result, event)
                    except (RedisError, TypeError, ValueError):
                        # 原问答已经写入。详情只是可过期的辅助缓存，不触发重新问答或摘要。
                        event["memory"]["warning"] += "本轮问答已保存，历史详情暂不可用。"
            yield event
