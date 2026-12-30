"""用户跨会话偏好。每个身份每类一条，读写由上层在同一身份的锁中调度。"""
from datetime import datetime, timezone
import math
from uuid import NAMESPACE_URL, uuid5

from .chains import BailianEmbeddings
from .qdrant import _result, _validate_vector


_GLOBAL = ("response_style", "learning_preference")
_TYPES = (*_GLOBAL, "background", "goal", "interest")
_FIELDS = ("type", "content", "source_session_id", "updated_at")


def _point_id(owner, kind):
    # 主键与会话无关，用户改口时覆盖同一条。不能用内容摘要当主键，否则会留下冲突的旧偏好。
    return str(uuid5(NAMESPACE_URL, f"edumind/memory/v1/{owner}/{kind}"))


def _scope(owner):
    if not isinstance(owner, str) or not owner.strip():
        raise ValueError("缺少记忆所属身份")
    return {"must": [{"key": "owner", "match": {"value": owner}},
                     {"key": "state", "match": {"value": "active"}}]}


class LongMemory:
    def __init__(self, cloud):
        self.cloud = cloud
        self.index = cloud.index
        self.enabled = self.index is not None and cloud.settings.embedding_enabled
        # 集合和知识库完全独立。模型或维度不匹配时沿用原客户端的拒写逻辑。
        if self.enabled:
            self.collection = f"/collections/edumind_memory_v1_{self.index.model_id}"

    def _read(self, owner, vector=None, global_only=False):
        if not self.enabled:
            return []
        filters = _scope(owner)
        if global_only:
            filters["must"].append({"key": "type", "match": {"any": list(_GLOBAL)}})
        body = {"filter": filters, "limit": len(_TYPES), "with_payload": True, "with_vector": False}
        route = "scroll"
        if vector is not None:
            _validate_vector(vector, len(vector))
            route = "query"
            body.update(query=vector, params={"exact": True})
        with self.index._client() as client:
            response = client.post(f"{self.collection}/points/{route}", json=body)
            if response.status_code == 404:  # 尚无任何记忆时不为一次查询建集合
                return []
            rows = _result(response)["points"]
        # 复核归属和主键。不能信任外部返回值直接送入提示词或浏览器。
        result = {}
        for row in rows:
            p = row["payload"]
            kind = p["type"]
            if (p["owner"] != owner or p["state"] != "active" or kind not in _TYPES
                    or (global_only and kind not in _GLOBAL) or kind in result
                    or row["id"] != _point_id(owner, kind)
                    or (vector is not None and not math.isfinite(row["score"]))):
                raise ValueError("长期记忆返回了范围外或无效的结果")
            result[kind] = {"id": row["id"], **{field: p[field] for field in _FIELDS}}
        return list(result.values())

    def list_items(self, owner):
        return sorted(self._read(owner), key=lambda item: item["updated_at"], reverse=True)

    def search(self, owner, vector, limit=3):
        if limit <= 0:
            return []
        # “请用案例解释”不一定与课程问题相似。先保留两类通用表达偏好，其他条目沿用向量排名。
        rows = self._read(owner, vector, global_only=vector is None)
        rows.sort(key=lambda row: row["type"] not in _GLOBAL)
        return rows[:limit]

    def save(self, owner, session_id, items):
        """同批同类以最后一条为准。一次只编码真正变更的内容，不写知识库向量文件。"""
        if not items:
            return []
        if not self.enabled:
            raise RuntimeError("长期记忆需要 Docker 向量服务与向量模型")
        wanted = {}
        for item in items:
            kind, text = item["type"], item["content"].strip()
            if kind not in _TYPES or not 1 <= len(text) <= 120:
                raise ValueError("长期记忆格式错误")
            wanted[kind] = text
        saved = {row["type"]: row for row in self._read(owner)}
        changed = [k for k, text in wanted.items() if saved.get(k, {}).get("content") != text]
        if changed:
            with self.cloud.client(self.cloud.settings.embedding_key) as client:
                embed = BailianEmbeddings(self.cloud._embed, client)
                vectors = embed.embed_documents([wanted[k] for k in changed])
            size = len(vectors[0])
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            points = []
            for kind, vector in zip(changed, vectors, strict=True):
                _validate_vector(vector, size)
                uid = _point_id(owner, kind)
                payload = dict(type=kind, content=wanted[kind], source_session_id=session_id, updated_at=now)
                saved[kind] = dict(id=uid, **payload)
                points.append(dict(id=uid, vector=vector, payload=dict(owner=owner, state="active", **payload)))
            with self.index._client() as client:
                self.index._ensure_collection(client, self.collection, size)
                path = self.collection + "/points"
                result = _result(client.put(path, params={"wait": "true"}, json={"points": points}))
                if result["status"] != "completed":
                    raise ValueError("长期记忆写入未完成")
        return [saved[k] for k in wanted]

    def _delete(self, owner, ids):
        # 即使传入的是点 ID，删除时仍要求 Qdrant 同时匹配身份和活动状态。
        scope = _scope(owner)
        scope["must"].append({"has_id": ids})
        with self.index._client() as client:
            result = _result(client.post(self.collection + "/points/delete", params={"wait": "true"},
                                         json={"filter": scope}))
            if result["status"] != "completed":
                raise ValueError("长期记忆删除未完成")

    def forget(self, owner, id):
        if not any(item["id"] == id for item in self._read(owner)):
            return False
        self._delete(owner, [id])
        return True

    def clear(self, owner):
        ids = [item["id"] for item in self._read(owner)]
        if ids:
            self._delete(owner, ids)
