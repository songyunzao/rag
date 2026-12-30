"""Qdrant 是可以重建的向量索引。授权和当前版本由知识库决定。"""
from collections.abc import Callable
from functools import cache
from hashlib import sha256
from itertools import batched
import math
from threading import Lock
from uuid import NAMESPACE_URL, uuid5

import httpx


@cache
def _tls_context():
    # 即使走内网 HTTP，httpx 新建客户端时也会加载 CA。复用默认校验配置，避免重复读证书。
    return httpx.create_ssl_context(trust_env=False)


def _result(response: httpx.Response):
    response.raise_for_status()
    body = response.json()
    if body.get("status") != "ok":
        raise ValueError("Qdrant 操作未成功")
    return body["result"]


def _validate_vector(vector, size):
    if not size or len(vector) != size or not 0 < math.hypot(*vector) < math.inf:
        raise ValueError("向量维度或数值无效")


class QdrantIndex:
    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model_id = sha256(model.encode()).hexdigest()
        self.lock = Lock()

    @staticmethod
    def _ensure_collection(client, path, size):
        # 同名集合只校验，遇到不兼容的配置不清库、不修改原结构。
        expected = {"size": size, "distance": "Cosine"}
        response = client.get(path)
        if response.status_code == 404:
            created = client.put(path, json={"vectors": expected})
            if created.status_code != 409:  # 其他实例可能先一步建好集合
                _result(created)
            response = client.get(path)
        actual = _result(response)["config"]["params"]["vectors"]
        if not expected.items() <= actual.items():
            raise ValueError("Qdrant 集合与模型不兼容")

    @staticmethod
    def _missing(client, path, allowed):
        # 只读 ID 和元数据，不把全量文档向量拉回 Python。
        found = set()
        for ids in batched(allowed, 512):
            body = {"ids": ids, "with_payload": True, "with_vector": False}
            for row in _result(client.post(path, json=body)):
                uid = row["id"]
                if uid not in allowed or uid in found or row["payload"] != allowed[uid]:
                    raise ValueError("Qdrant 片段标识冲突")
                found.add(uid)
        return [uid for uid in allowed if uid not in found]

    @staticmethod
    def _points(chunks, keys, *, legacy=False):
        if len(keys) != len(chunks) or len({c["id"] for c in chunks}) != len(chunks):
            raise ValueError("片段标识重复或缺少摘要")
        # 版本包含在 chunk.id 内。相同文本可以共用一次向量计算，但各自有独立授权。
        allowed = {}
        for chunk, key in zip(chunks, keys, strict=True):
            uid = str(uuid5(NAMESPACE_URL, f"edumind/{chunk['id']}/{key}"))
            if uid in allowed:
                raise ValueError("片段标识冲突")
            payload = {"chunk_id": chunk["id"], "digest": key}
            if not legacy:
                # 短块自成父块；子块持久化所属原文和位置。正文只从主库按权限读取。
                payload.update(parent_id=chunk.get("parent_id", chunk["id"]),
                               document_id=chunk["document_id"], version=chunk["version"])
                if "parent_id" in chunk:
                    payload.update(start=chunk["start"], end=chunk["end"])
            allowed[uid] = payload
        return allowed

    @staticmethod
    def plan(chunks, keys):
        """在索引构建时为每种权限、检索模式分别生成可见点集合。"""
        return QdrantIndex._points(chunks, keys)

    def _collection(self, size):
        # 新旧 payload 不兼容，使用独立集合；不修改、删除原有点。
        return f"/collections/edumind_v2_{self.model_id}_{size}"

    def _client(self):
        return httpx.Client(base_url=self.url, timeout=httpx.Timeout(8, connect=1),
                            trust_env=False, verify=_tls_context())

    def _prepare(self, client, collection, allowed, size, fetch_vectors):
        path = f"{collection}/points"
        with self.lock:
            self._ensure_collection(client, collection, size)
            missing = self._missing(client, path, allowed)
            if not missing:
                return 0
            vectors = fetch_vectors(list(dict.fromkeys(allowed[i]["digest"] for i in missing)))
            for ids in batched(missing, 64):
                points = []
                for uid in ids:
                    payload = allowed[uid]
                    vector = vectors[payload["digest"]]
                    _validate_vector(vector, size)
                    points.append({"id": uid, "vector": vector, "payload": payload})
                result = _result(client.put(path, params={"wait": "true"}, json={"points": points}))
                if result["status"] != "completed":
                    raise ValueError("Qdrant 写入尚未完成")
            if self._missing(client, path, {i: allowed[i] for i in missing}):
                raise ValueError("Qdrant 写入结果不完整")
            return len(missing)

    def prepare(self, chunks, keys, size, fetch_vectors) -> int:
        """导入阶段检查并补写当前资料的向量，写后核对索引元数据。"""
        allowed = self.plan(chunks, keys)
        if not allowed:
            return 0
        if type(size) is not int or size < 1:
            raise ValueError("向量维度无效")
        with self._client() as client:
            return self._prepare(client, self._collection(size), allowed, size, fetch_vectors)

    @staticmethod
    def _query(client, collection, allowed, query_vector, limit):
        # 必须在取 Top-K 前按本次授权范围过滤，否则旧版本和私有资料会挤掉有效结果。
        count = min(limit, len(allowed))
        body = {"query": query_vector, "limit": count, "params": {"exact": True},
                "filter": {"must": [{"has_id": list(allowed)}]},
                "with_vector": False, "with_payload": True}
        rows = _result(client.post(f"{collection}/points/query", json=body))["points"]
        scores = {}
        for row in rows:
            uid = row["id"]
            if uid not in allowed or row["payload"] != allowed[uid] or not math.isfinite(row["score"]):
                raise ValueError("Qdrant 返回了授权范围外或无效的结果")
            scores[allowed[uid]["chunk_id"]] = row["score"]
        if len(rows) != count or len(scores) != count:
            raise ValueError("Qdrant 召回数量异常")
        return scores

    def search_plan(self, plan, query_vector, limit) -> dict[str, float]:
        """在线只发送一次带过滤条件的查询，索引缺失交给上层降级。"""
        if not plan or limit <= 0:
            return {}
        size = len(query_vector)
        _validate_vector(query_vector, size)
        with self._client() as client:
            return self._query(client, self._collection(size), plan, query_vector, limit)

    def search_prepared(self, chunks, keys, query_vector, limit) -> dict[str, float]:
        return self.search_plan(self.plan(chunks, keys), query_vector, limit)

    def sync_and_search(
        self, chunks: list[dict], keys: list[str], query_vector: list[float],
        fetch_vectors: Callable[[list[str]], dict[str, list[float]]], limit: int,
    ) -> tuple[dict[str, float], int]:
        """保留旧版评测对照入口。在线检索使用 search_plan。"""
        allowed = self._points(chunks, keys, legacy=True)
        if not allowed or limit <= 0:
            return {}, 0
        size = len(query_vector)
        _validate_vector(query_vector, size)
        collection = f"/collections/edumind_{self.model_id}_{size}"
        with self._client() as client:
            missing = self._prepare(client, collection, allowed, size, fetch_vectors)
            scores = self._query(client, collection, allowed, query_vector, limit)
            return scores, missing
