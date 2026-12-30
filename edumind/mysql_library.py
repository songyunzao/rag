"""MySQL 是容器版的文档主库。首次空库读取旧资料，之后不向旧 JSON 双写。"""
import json
from hashlib import sha256
from pathlib import Path
from threading import RLock

from .library import Library, _matches_parent, _parent_refs, public_fields
from .parsing import TYPES


class StoreUnavailable(Exception):
    """只允许将通用的服务不可用提示传到接口层。"""


def _write(cursor, doc, *, new):
    # 权限列与完整原文在同一条 SQL 里更新，避免版本切换时出现半份新数据。
    values = (doc["active"], doc["access"], json.dumps(doc, ensure_ascii=False, allow_nan=False), doc["id"])
    if new:
        cursor.execute("INSERT INTO documents (active, `access`, payload, id) VALUES (%s,%s,%s,%s)", values)
    else:
        cursor.execute("UPDATE documents SET active=%s, `access`=%s, payload=%s WHERE id=%s", values)


class _Revision(Library):
    """一笔事务只查看待编辑的文档，复用原上传、版本递增、停用及去重逻辑。"""

    def __init__(self, cursor, key):
        self.lock = RLock()
        self.cursor = cursor
        self.docs = {}
        cursor.execute("SELECT payload FROM documents WHERE id=%s FOR UPDATE", (key,))
        row = cursor.fetchone()
        if row:
            doc = json.loads(row[0])
            # MySQL 的默认排序规则忽略大小写，仍按文件版的完整 ID 检查。
            if doc["id"] != key:
                raise KeyError(key)
            self.docs[key] = doc

    def _publish(self, doc):
        old = self.docs.get(doc["id"])
        if old is not doc:
            _write(self.cursor, doc, new=old is None)
        return public_fields(doc)


class MysqlLibrary(Library):
    def __init__(self, root: Path, password: str):
        self._password = password
        self._run(lambda cursor: self._seed(cursor, root))

    def _run(self, operation):
        # 只在选用 MySQL 时加载驱动。连接地址固定为本 Compose 网络的 mysql。
        import pymysql

        for attempt in range(3):
            try:
                with pymysql.connect(
                    host="mysql", port=3306, user="edumind", password=self._password,
                    database="edumind", charset="utf8mb4", autocommit=False,
                    connect_timeout=3, read_timeout=10, write_timeout=10,
                ) as conn:
                    try:
                        with conn.cursor() as cursor:
                            result = operation(cursor)
                        conn.commit()
                        return result
                    except Exception:
                        conn.rollback()
                        raise
            except pymysql.MySQLError as exc:
                # 并发首次上传可能遇到唯一键竞争或死锁。仅限这两种可重新读取版本的错误。
                # 连接中断时无法判断 COMMIT 是否生效，绝不自动重放。
                if exc.args[0] in (1062, 1213) and attempt < 2:
                    continue
                raise StoreUnavailable("知识库暂时不可用") from None

    def _seed(self, cursor, root):
        # 初始化互斥锁由当前连接持有，事务完成且连接关闭时自动释放。
        cursor.execute("SELECT GET_LOCK('edumind:seed', 5)")
        if cursor.fetchone()[0] != 1:
            raise StoreUnavailable("知识库正在初始化")
        cursor.execute("SELECT 1 FROM documents LIMIT 1")
        if cursor.fetchone():
            return

        snapshot = root / "storage" / "library.json"
        if snapshot.is_file():
            docs = json.loads(snapshot.read_text("utf-8"))
        else:
            # 新部署只有只读的 knowledge 也能初始化，不创建第二份可写资料。
            self.docs = {}
            for path in sorted((root / "knowledge").glob("*")):
                if path.is_file() and path.suffix.lower() in TYPES:
                    doc = self._prepare(path.name, path.read_bytes(), "public")
                    self.docs[doc["id"]] = doc
            docs = self.docs
            del self.docs
        for key, doc in docs.items():
            if (doc["id"] != key or doc["access"] not in {"public", "admin"}
                    or type(doc["active"]) is not bool or len(doc["parts"]) != doc["chunks"]):
                raise StoreUnavailable("知识库快照不完整，导入已回滚")
            _write(cursor, doc, new=True)

    def upload(self, name, raw, access="public"):
        # 与 Library._prepare 使用同一主键，先锁住旧版本再判断是否重复上传。
        key = sha256(name.strip().casefold().encode()).hexdigest()[:24]
        return self._run(lambda cursor: _Revision(cursor, key).upload(name, raw, access))

    def toggle(self, key, active):
        return self._run(lambda cursor: _Revision(cursor, key).toggle(key, active))

    def visible(self, admin):
        def read(cursor):
            # 先在 SQL 中过滤。继承的 chunks() 还会排除管理员可见的停用资料。
            where = "" if admin else " WHERE active=1 AND `access`='public'"
            cursor.execute("SELECT payload FROM documents" + where + " ORDER BY ordinal")
            return [json.loads(row[0]) for row in cursor]

        return self._run(read)

    def manifest(self, admin):
        def read(cursor):
            cursor.execute(
                "SELECT id, CAST(JSON_EXTRACT(payload, '$.version') AS UNSIGNED) "
                "FROM documents WHERE active=1 AND (%s OR `access`='public') ORDER BY ordinal",
                (bool(admin),),
            )
            return list(cursor.fetchall())

        return self._run(read)

    def fetch_parents(self, ids, admin):
        refs = _parent_refs(ids)
        if not refs:
            return {}

        def read(cursor):
            # MySQL 8 将一批 (文档 ID, 版本, 下标) 展开成临时行，一次只返回命中的 JSON 元素。
            # 重新确认启停、权限和版本，防止检索期间更新的旧段落进入模型。
            cursor.execute(
                """
                SELECT d.id, r.rev, r.pos,
                       JSON_EXTRACT(d.payload, CONCAT('$.parts[', r.pos, ']'))
                FROM JSON_TABLE(%s, '$[*]' COLUMNS (
                    doc_key CHAR(24) PATH '$[0]',
                    rev BIGINT PATH '$[1]',
                    pos INT PATH '$[2]'
                )) AS r
                JOIN documents AS d ON d.id = r.doc_key COLLATE utf8mb4_unicode_ci
                WHERE d.active=1 AND (%s OR d.`access`='public')
                  AND CAST(JSON_EXTRACT(d.payload, '$.version') AS UNSIGNED) = r.rev
                """,
                (json.dumps(list(refs.values())), bool(admin)),
            )
            result = {}
            for key, version, index, raw in cursor:
                parent_id = f"{key}-{version}-{index + 1}"
                part = json.loads(raw) if raw else None
                if parent_id in refs and _matches_parent(part, parent_id, key, version):
                    result[parent_id] = part
            return result

        return self._run(read)
