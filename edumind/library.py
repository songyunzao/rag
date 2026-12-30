"""单进程小型知识库。内置资料只读，个人上传和启停状态单独存放。"""
import json
import os
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
from uuid import uuid4

from .parsing import MAX_CHUNKS, parse, TYPES


def save_json(path: Path, value):
    """先写完整临时文件，再原子替换。解析或保存失败时继续读取原版本。"""
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def public_fields(doc):
    return {k: v for k, v in doc.items() if k not in {"parts", "digest"}}


def _parent_refs(ids):
    """只接收 _prepare 产生的父块 ID。末位从 1 开始，parts 数组从 0 开始。"""
    refs = {}
    for value in ids:
        if not isinstance(value, str) or value in refs:
            continue
        match = re.fullmatch(r"([0-9a-f]{24})-([1-9][0-9]{0,17})-([1-9][0-9]{0,8})", value)
        if match and int(match[3]) <= MAX_CHUNKS:
            refs[value] = (match[1], int(match[2]), int(match[3]) - 1)
    return refs


def _matches_parent(part, parent_id, key, version):
    # 位置只用于定位。旧快照的顺序或字段不一致时，不能把另一段文字当作当前引用。
    return (isinstance(part, dict) and part.get("id") == parent_id
            and part.get("document_id") == key and part.get("version") == version)


class Library:
    def __init__(self, root: Path):
        self.lock = RLock()
        self.path = root / "storage" / "library.json"
        self.docs = {}
        # 首次导入示范文档，后续重启不覆盖管理员更新或停用的版本。
        if self.path.exists():
            self.docs = json.loads(self.path.read_text("utf-8"))
        else:
            for path in sorted((root / "knowledge").glob("*")):
                if path.is_file() and path.suffix.lower() in TYPES:
                    doc = self._prepare(path.name, path.read_bytes(), "public")
                    self.docs[doc["id"]] = doc
            save_json(self.path, self.docs)

    def _prepare(self, name, raw, access):
        name = name.strip()
        if not name or len(name) > 140 or any(c in name for c in '/\\:') or not name.isprintable():
            raise ValueError("请使用简短的文件名，不含路径。")
        key = sha256(name.casefold().encode()).hexdigest()[:24]
        old = self.docs.get(key, {})
        digest = sha256(raw).hexdigest()
        if digest == old.get("digest") and access == old.get("access"):
            return old
        pieces = parse(name, raw)
        version = old.get("version", 0) + 1
        # 片段标识携带版本。老回答点击引用时可判断资料是否更新。
        parts = [dict(part, id=f"{key}-{version}-{i}", document_id=key, name=name, version=version)
                 for i, part in enumerate(pieces, 1)]
        return dict(id=key, name=name, version=version, chunks=len(parts), parts=parts,
                    access=access, digest=digest, active=old.get("active", True),
                    updated_at=datetime.now(timezone.utc).isoformat())

    def _publish(self, doc):
        if self.docs.get(doc["id"]) is not doc:
            new = {**self.docs, doc["id"]: doc}
            save_json(self.path, new)
            self.docs = new
        return public_fields(doc)

    def upload(self, name, raw, access="public"):
        with self.lock:
            return self._publish(self._prepare(name, raw, access))

    def toggle(self, key, active):
        with self.lock:
            doc = self.docs[key]
            return self._publish(dict(doc, active=active, updated_at=datetime.now(timezone.utc).isoformat()))

    def visible(self, admin):
        # 不可见文档不能先召回再隐藏，否则片段仍可能被传给模型。
        return [d for d in self.docs.values() if admin or (d["active"] and d["access"] == "public")]

    def chunks(self, admin):
        return [p for d in self.visible(admin) if d["active"] for p in d["parts"]]

    def manifest(self, admin):
        """只列当前可以参与检索的文档和版本，保留导入顺序。"""
        return [(d["id"], d["version"]) for d in self.docs.values()
                if d["active"] and (admin or d["access"] == "public")]

    def fetch_parents(self, ids, admin):
        # 文件版写入会整体替换 docs，保留局部引用即可在同一版本视图中批量读取。
        docs, result = self.docs, {}
        for parent_id, (key, version, index) in _parent_refs(ids).items():
            doc = docs.get(key)
            if (not doc or not doc["active"] or (not admin and doc["access"] != "public")
                    or doc["version"] != version or index >= len(doc["parts"])):
                continue
            part = doc["parts"][index]
            if _matches_parent(part, parent_id, key, version):
                result[parent_id] = part.copy()
        return result
