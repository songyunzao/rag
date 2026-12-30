"""问答链路。相同的命中结果同时供网页、提示词和实验页使用。"""
import json
import math
import time
from threading import Lock

import httpx
from langsmith import tracing_context

from .chains import (BailianEmbeddings, EduRetriever, SYSTEM, answer_chain,
                     messages_for, preview_messages, sources, stream_text)
from .ingestion import Catalog, Snapshot
from .library import save_json
from .quality import guarded_answer
from .refinement import refine, recover_parts
from .retrieval import rewrite, rank

# 固定各自的服务地址，避免将一家的密钥发到另一家。
EMBEDDING_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
CHAT_URL = "https://api.deepseek.com/chat/completions"
LOCAL = "本地 TF-IDF"
REFUSAL = "当前知识库没有足够的依据回答这个问题。请补充课程名、商品编号或相关资料。"


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 2)


def unit(vector):
    # 预先归一化，后续点积就是余弦相似度。
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("无效向量")
    return [v / norm for v in vector]


class Cloud:
    def __init__(self, settings):
        self.settings = settings
        self.lock = Lock()
        self.cache = settings.root / "storage" / "vectors.json"
        self.index = self.queries = None
        if settings.docker_stack and settings.embedding_enabled:
            from .qdrant import QdrantIndex
            from .query_cache import QueryCache

            self.index = QdrantIndex("http://qdrant:6333", settings.embedding_model)
            self.queries = QueryCache()

    @staticmethod
    def client(key):
        return httpx.Client(timeout=httpx.Timeout(45.0, connect=8.0),
                            headers={"Authorization": f"Bearer {key}"})

    def _embed(self, client, texts):
        response = client.post(EMBEDDING_URL, json={"input": texts, "model": self.settings.embedding_model})
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        if [r["index"] for r in rows] != list(range(len(texts))):
            raise ValueError("向量数量或顺序不一致")
        return [unit(r["embedding"]) for r in rows]

    def _documents(self, wanted, texts):
        """仅在导入时批量生成缺少的向量，沿用旧缓存键和分批上限。"""
        with self.lock:
            cache = json.loads(self.cache.read_text("utf8")) if self.cache.exists() else {}
            pending = list(dict.fromkeys(k for k in wanted if k not in cache))
            if pending:
                with self.client(self.settings.embedding_key) as client:
                    embeddings = BailianEmbeddings(self._embed, client)
                    for start in range(0, len(pending), 10):
                        batch = pending[start:start + 10]
                        vectors = embeddings.embed_documents([texts[k] for k in batch])
                        cache.update(zip(batch, vectors))
                        save_json(self.cache, cache)
            return {k: cache[k] for k in wanted}

    def similarity(self, query, chunks, *, admin=False, limit=20, trace=None, memo=None):
        """先得到问题向量，再使用同一份授权快照做向量召回或本地精确计算。"""
        trace = trace if trace is not None else {}
        model = self.settings.embedding_model
        if len(chunks.vectors) != len(chunks):
            raise ValueError("导入阶段未能生成全部文档向量")

        def embed_query():
            with self.client(self.settings.embedding_key) as client:
                return BailianEmbeddings(self._embed, client).embed_query(query)

        if memo is not None and "vector" in memo:
            q, trace["query_cache"] = memo["vector"], memo["cache"]
        else:
            before = time.perf_counter()
            try:
                if self.queries:
                    q, trace["query_cache"] = self.queries.resolve(model, query, admin, embed_query)
                else:
                    q = embed_query()
            finally:
                # 命中时记录读缓存耗时，未命中时包含实际编码；失败回退也保留这次等待。
                trace["embedding_ms"] = elapsed(before)
        if memo is not None:
            memo.update(vector=q, cache=trace.get("query_cache", "bypass"))

        before = time.perf_counter()
        if self.index and chunks.plan is not None:
            try:
                scores = self.index.search_plan(chunks.plan, q, limit)
                trace.update(vector_store="qdrant", indexed_points=0, vector_ms=elapsed(before))
                return scores
            except Exception:
                # 查询服务临时不可用时，当前请求回退；后续仍可重用准备好的索引。
                pass
        if self.index:
            # 包括导入未完成的情况。只使用导入时已算好的向量，查询不补写。
            trace["index_fallback"] = True
        trace["vector_store"] = "local"
        scores = {key: math.fsum(a*b for a, b in zip(q, vector, strict=True))
                  for key, vector in chunks.vectors.items()}
        trace["vector_ms"] = elapsed(before)
        return scores

    def generate(self, messages):
        # 普通资料问答关闭深度思考，向页面流式转发最终回答。
        payload = {"model": self.settings.model, "messages": messages, "temperature": 0,
                   "stream": True, "max_tokens": 1200, "thinking": {"type": "disabled"}}
        with self.client(self.settings.chat_key) as client, client.stream("POST", CHAT_URL, json=payload) as response:
            response.raise_for_status()
            complete = False
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                value = json.loads(data)
                for choice in value.get("choices", []):
                    if choice.get("finish_reason") == "stop":
                        complete = True
                    if token := choice.get("delta", {}).get("content"):
                        yield token
            if not complete:
                raise ValueError("模型流提前终止")


class Service:
    def __init__(self, settings, library):
        self.settings = settings
        self.library = library
        self.cloud = Cloud(settings)
        self.answer = answer_chain(lambda messages: self.cloud.generate(messages))
        self.catalog = Catalog(library, self.cloud)
        self._empty = Snapshot([], {}, self.cloud)

    @property
    def embedding(self):
        if self.settings.embedding_enabled:
            return self.settings.embedding_model
        return LOCAL

    def search(self, params, admin, compare=False, *, chunks=None, started=None, audit=None):
        """实验页和评测脚本继续拿到原 JSON 结构，不暴露框架对象。"""
        result, _ = self._retrieve(params, admin, compare, chunks, started, audit)
        return result

    def _retrieve(self, params, admin, compare, chunks, started, audit, memory=None):
        start = started if started is not None else time.perf_counter()
        before = time.perf_counter()
        query = rewrite(params.question, params.previous_question)
        rule_ms = elapsed(before)
        if chunks is None:
            chunks = self.catalog.snapshot(admin)
        # 显式传入空授权集合时禁止重新读库，保留原有拒答行为。
        if not isinstance(chunks, Snapshot) and chunks:
            raise TypeError("请传入已构建完成的授权索引")
        view = chunks if isinstance(chunks, Snapshot) else self._empty
        chunks = view.parents
        read_ms = elapsed(start)
        methods = ("bm25", "vector", "hybrid") if compare else (params.method,)
        base = dict(rule_ms=rule_ms, document_store="mysql" if self.settings.docker_stack else "file",
                    query_cache="bypass", vector_store="none", indexed_points=0)
        # 仅限本次请求。比较页同一问题只需一次云编码，父块与子块的检索结果分别保存。
        results, scores, memo = {}, {}, {}
        for method in methods:
            ticking = time.perf_counter()
            keywords = method == "bm25"
            enhanced = method == "hybrid" and (params.hierarchy or params.rewrite_llm or params.rerank)
            split = enhanced and params.hierarchy and view.children is not chunks
            segments = view.children if split else chunks
            semantic, warning, trace, reused_ms = None, "", base.copy(), 0
            if not keywords and segments:
                if split in scores:
                    semantic, warning, cached_trace, reused_ms = scores[split]
                    trace = cached_trace.copy()
                else:
                    before = time.perf_counter()
                    trace["vector_store"] = "tfidf"
                    if self.settings.embedding_enabled:
                        try:
                            semantic = self.cloud.similarity(query, segments, admin=admin,
                                limit=max(20, params.top_k * 4), trace=trace, memo=memo)
                            if trace.get("index_fallback"):
                                warning = "向量索引暂时不可用，本次使用本地向量计算。"
                        except Exception:
                            warning = "阿里云百炼向量或本地向量缓存不可用，已切换到本地 TF-IDF。"
                    scores[split] = semantic, warning, trace.copy(), elapsed(before)
            # 只在当前方法、当前请求中使用这个检索器。语义分数在外层按需复用，
            # 本层不能再次编码或自行读取数据库，否则可能跨越本次授权快照。
            def lookup(text):
                nonlocal warning
                if enhanced:
                    found, detail = refine(params, text, chunks, segments, semantic, self.cloud,
                                           CHAT_URL, trace, audit, admin=admin,
                                           check_access=lambda: self.catalog.check(view, admin))
                    warning += detail
                else:
                    found = rank(text, chunks, method, params.top_k, semantic, trace=trace)
                if (not found and not compare and method == "hybrid" and params.guard
                        and params.generate and self.settings.chat_key):
                    found, probes = recover_parts(params.question, text, segments, chunks, params.top_k)
                    if probes:
                        trace.update(recovery_probes=probes, recovery_hits=len(found))
                # BM25、向量、改写补查都只产生候选，可信原文在最终排序后统一读取。
                resolving = time.perf_counter()
                resolved = self.catalog.resolve(found, admin, params.top_k)
                if found:
                    trace["parent_ms"] = elapsed(resolving)
                trace["parent_rows"] = len(resolved)
                return resolved

            with tracing_context(enabled=False):
                documents = EduRetriever(lookup=lookup).invoke(query)
            hits = sources(documents)
            # 仅问答复用这一轮的问题向量。个人记忆不进入知识库候选、引用或共享精排缓存。
            if memory is not None:
                memory.recall(memo.get("vector"), bool(hits))
                if memory.recall_ms is not None:
                    trace["memory_ms"] = memory.recall_ms
            before = time.perf_counter()
            messages = preview_messages(query, documents, memory.prompt if memory else None)
            prompt = "\n\n".join(f"{m['role']}\n{m['content']}" for m in messages)
            trace["prompt_ms"] = elapsed(before)
            results[method] = {
                "query": query, "sources": hits, "method": method,
                "embedding": "关键词" if keywords else (self.embedding if semantic else LOCAL),
                "prompt": prompt,
                "elapsed_ms": round(elapsed(ticking) + read_ms + reused_ms, 2),
                "trace": trace,
                "warning": "" if keywords else warning,
            }
        # 问答沿用本次检索的 Document，生成时不再重新查库或重新跑检索器。
        return (results, None) if compare else (results[params.method], documents)

    def events(self, params, admin, *, chunks=None, started=None, memory=None):
        start = started if started is not None else time.perf_counter()
        result, documents = self._retrieve(params, admin, False, chunks, start, None, memory)
        context = memory.prompt if memory else None
        yield {"type": "retrieval", **result}
        hits = result["sources"]
        mode, warning = "offline", result["warning"]
        metrics = {}
        # 核验模式仍先发送可检查的检索记录。正文只发送通过核验的事实，不能撤回的 SSE 不透传草稿。
        if params.guard and params.generate and self.settings.chat_key:
            text, mode, quality, detail = guarded_answer(
                self.cloud, CHAT_URL, params.question, result["query"], hits, params.previous_question,
                memory=context)
            # 草稿调用前才设置 generation_prompt。不能用耗时是否大于零来判断是否执行。
            if "generation_prompt" in quality:
                metrics["generation_ms"] = quality["draft_ms"]
            yield {"type": "delta", "text": text}
            yield {"type": "done", "mode": mode, "warning": warning + detail,
                   "elapsed_ms": elapsed(start), "quality": quality, **metrics}
            return
        if not hits:
            mode = "refused"
            yield {"type": "delta", "text": REFUSAL}
        elif self.settings.chat_key and params.generate:
            mode, started = "cloud", False
            generating = time.perf_counter()
            try:
                for token in stream_text(self.answer, result["query"], documents, context):
                    started = True
                    # 扣除生成器暂停、等待 SSE 消费方取下一段的时间。
                    paused = time.perf_counter()
                    yield {"type": "delta", "text": token}
                    generating += time.perf_counter() - paused
                if not started:
                    raise ValueError("空回复")
            except Exception:
                mode = "fallback"
                warning += "DeepSeek 对话请求中断，请核对其密钥、额度和网络。以下提供原文摘录。"
            metrics["generation_ms"] = elapsed(generating)
            if mode == "fallback" and started:
                yield {"type": "delta", "text": "\n\n（以上生成中断，以下为原文）\n"}
        if hits and mode in {"offline", "fallback"}:
            # 离线模式展示逐字可核对的摘录，不把拼接原文冒充模型生成。
            for i, hit in enumerate(hits[:3], 1):
                position = f"{hit['location']}  " if hit["name"].lower().endswith(".srt") else ""
                prefix = "\n\n" if i > 1 else ""
                yield {"type": "delta", "text": f"{prefix}[{i}] {position}{hit['text']}"}
        yield {"type": "done", "mode": mode, "warning": warning, "elapsed_ms": elapsed(start), **metrics}
