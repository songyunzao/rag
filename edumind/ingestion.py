"""导入阶段构造检索索引。单进程仅在启动、上传和启停时发布新快照。"""
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock

from .hierarchy import child_chunks, collapse, needs_split
from .mysql_library import StoreUnavailable
from .retrieval import IndexedChunks


@dataclass(frozen=True)
class Material:
    """一个版本的检索材料。向量按片段 ID 对齐，短块与原块共享点。"""
    parents: list
    children: list
    keys: dict
    vectors: dict
    warning: str = ""


def _prepare(docs, cloud):
    # 旧客户端和实验页仍使用原块，开启父子检索的混合通道使用子块。
    pairs, distinct = {}, {}
    for doc in docs:
        parents = doc["parts"]
        children = child_chunks(parents) if needs_split(parents) else parents
        pairs[(doc["id"], doc["version"])] = (parents, children)
        for part in parents + children:
            distinct[part["id"]] = part

    rows = list(distinct.values())
    digests, vectors, warning = {}, {}, ""
    if rows and cloud.settings.embedding_enabled:
        texts = {}
        for row in rows:
            text = row["title"] + "\n" + row["text"]
            key = sha256((cloud.settings.embedding_model + "\0" + text).encode()).hexdigest()
            digests[row["id"]] = key
            texts[key] = text
        keys = list(digests.values())
        try:
            # 只编码新增的内容。缓存还让 Qdrant 中断时能按同一版本本地计算余弦。
            vectors = cloud._documents(keys, texts)
        except Exception:
            warning = "百炼文档向量未准备好，已保留本地检索。可重新上传原文件或重启服务重试。"
        if cloud.index and vectors:
            try:
                cloud.index.prepare(rows, keys, len(vectors[keys[0]]),
                                    lambda wanted: {k: vectors[k] for k in wanted})
            except Exception:
                warning = "向量库同步未完成，已保留本地向量。可重新上传原文件或重启服务重试。"

    materials = {}
    for identity, (parents, children) in pairs.items():
        keys = {p["id"]: digests[p["id"]] for p in parents + children if p["id"] in digests}
        material_vectors = {i: vectors[k] for i, k in keys.items() if k in vectors}
        materials[identity] = Material(parents, children, keys, material_vectors, warning)
    return materials


class SearchIndex(IndexedChunks):
    """本次权限范围的关键词索引、Qdrant 过滤条件和断网回退向量。"""

    def __init__(self, materials, field, cloud):
        super().__init__(row for doc in materials for row in getattr(doc, field))
        self.plan = None
        self.vectors = {}
        if cloud.settings.embedding_enabled:
            keys = [doc.keys[p["id"]] for doc in materials for p in getattr(doc, field)]
            # 分批写入中途失败时，即使库中旧点已足够填满 Top-K 也不能当作完整索引。
            if cloud.index and not any(doc.warning for doc in materials):
                self.plan = cloud.index.plan(self, keys)
            self.vectors = {p["id"]: doc.vectors[p["id"]] for doc in materials
                            for p in getattr(doc, field) if p["id"] in doc.vectors}


class Snapshot:
    def __init__(self, manifest, assets, cloud):
        self.manifest = manifest
        docs = [assets[key] for key in manifest]
        self.parents = SearchIndex(docs, "parents", cloud)
        self.children = self.parents
        if any(doc.children is not doc.parents for doc in docs):
            self.children = SearchIndex(docs, "children", cloud)


class Catalog:
    def __init__(self, library, cloud):
        self.library, self.cloud = library, cloud
        self._write = Lock()
        self._assets = {}
        self._views = {}
        self._refresh()

    def _refresh(self):
        # 只在导入侧读取资料。重复上传、启停和重启均沿用原版本与内容摘要。
        docs = [d for d in self.library.visible(True) if d["active"]]
        active = {(d["id"], d["version"]): d for d in docs}
        public = [key for key, d in active.items() if d["access"] == "public"]
        ready = {k: v for k, v in self._assets.items() if k in active and not v.warning}
        missing = [d for k, d in active.items() if k not in ready]
        if (not missing and self._views and list(active) == self._views[True].manifest
                and public == self._views[False].manifest):
            return
        ready.update(_prepare(missing, self.cloud))
        admin = Snapshot(list(active), ready, self.cloud)
        guest = admin if public == admin.manifest else Snapshot(public, ready, self.cloud)
        self._assets = ready
        self._views = {True: admin, False: guest}

    def publish(self, operation, *args):
        # MySQL 先提交原有上传事务，外部模型请求不占数据库行锁。
        # 旧索引即使仍在 Qdrant 中，也不会进入新版本的候选范围。
        with self._write:
            result = operation(*args)
            self._refresh()
            doc = self._assets.get((result["id"], result["version"]))
            if doc and doc.warning:
                return dict(result, index_warning=doc.warning)
            return result

    def snapshot(self, admin):
        view = self._views[admin]
        if self.library.manifest(admin) == view.manifest:
            return view
        # 若正好撞上同进程发布，等新快照就绪。禁止拿旧范围继续查询或在提问时补建。
        with self._write:
            view = self._views[admin]
            self.check(view, admin)
            return view

    def check(self, view, admin):
        if self.library.manifest(admin) != view.manifest:
            raise StoreUnavailable("授权或版本已变化")

    def resolve(self, hits, admin, limit):
        """精排后按父 ID 去重。一次批量取回最终 K 条，引用仅信任主库的最新版原文。"""
        chosen = {}
        for hit in hits:
            key = hit.get("parent_id", hit["id"])
            chosen.setdefault(key, hit)
            if len(chosen) == limit:
                break
        if not chosen:
            return []
        parents = self.library.fetch_parents(list(chosen), admin)
        # collapse 还会核对父子 ID、范围，命中的子串从主库正文重新截取。
        rows = collapse(list(chosen.values()), list(parents.values()), limit)
        for row in rows:
            hit = chosen[row["id"]]
            if "rerank_score" in hit:
                row["rerank_score"] = hit["rerank_score"]
        return rows
