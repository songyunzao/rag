"""仅在独立验收 Compose 项目中显式运行。每次创建独立的验收文档，不清表。"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest

from edumind import mysql_library
from edumind.config import ROOT
from edumind.library import Library
from edumind.mysql_library import MysqlLibrary, StoreUnavailable

pytestmark = pytest.mark.skipif(
    os.getenv("EDUMIND_TEST_STACK") != "1",
    reason="只在自带 mysql 和专用数据卷的独立验收容器启用",
)


def connect(root=ROOT):
    return MysqlLibrary(root, Path("/run/edumind/db_password").read_text().strip())


def name():
    return f"验收-{uuid4().hex}.md"


def test_mysql_versions_visibility_and_restart(tmp_path):
    # 从两条不同连接交替读写；和文件版对照分块、文件标识、版本、权限字段。
    writer, reader = connect(), connect()
    local = Library(tmp_path)
    filename = name()
    text = "# 星桥观测站\n开放日期为星期三。🌙".encode()
    first = writer.upload(filename, text)
    key = first["id"]
    local.upload(filename, text)
    snapshot = next(d for d in reader.visible(False) if d["id"] == key)
    expected = local.docs[key]
    assert snapshot == {**expected, "updated_at": first["updated_at"]}
    assert writer.upload(filename.swapcase(), text) == first
    with pytest.raises(ValueError):
        writer.upload(filename, b"")
    assert writer.upload(filename, text, "admin")["version"] == 2
    assert not any(d["id"] == key for d in reader.visible(False))
    assert writer.toggle(key, False)["version"] == 2
    # 重启时传入的旧快照仍然是公开 v1，不能覆盖管理员的新版本和停用状态。
    restarted = connect(tmp_path)
    actual = next(d for d in restarted.visible(True) if d["id"] == key)
    assert (actual["active"], actual["access"], actual["version"]) == (False, "admin", 2)
    assert not any(p["document_id"] == key for p in restarted.chunks(True))
    assert not writer.upload(filename, "新版".encode(), "public")["active"]
    assert reader.toggle(key, True)["version"] == 3
    assert [p["text"] for p in writer.chunks(False) if p["document_id"] == key] == ["新版"]
    with pytest.raises(KeyError):
        writer.toggle(key + " ", False)


def test_mysql_concurrent_creation_and_update():
    # 四个独立连接同时首次上传相同内容，接着各发一个不同修订。
    stores = [connect() for _ in range(4)]
    filename = name()
    barrier = Barrier(len(stores))

    def write(i, raw):
        barrier.wait(timeout=10)
        return stores[i].upload(filename, raw)

    with ThreadPoolExecutor(max_workers=len(stores)) as pool:
        first = list(pool.map(write, range(4), [b"initial"] * 4))
        assert first == [first[0]] * 4
        assert first[0]["version"] == 1
        updates = list(pool.map(write, range(4), [b"a", b"b", b"c", b"d"]))
    assert sorted(doc["version"] for doc in updates) == [2, 3, 4, 5]
    assert [doc["version"] for doc in stores[0].visible(True) if doc["id"] == first[0]["id"]] == [5]


def test_mysql_rollback_after_real_update(monkeypatch):
    # 唯一注入点在真实 UPDATE 成功之后、COMMIT 之前。后续用另一条连接验证回滚。
    import pymysql

    writer, reader = connect(), connect()
    filename = name()
    first = writer.upload(filename, b"original", "admin")
    write = mysql_library._write

    def fail_after_write(cursor, doc, *, new):
        write(cursor, doc, new=new)
        assert cursor.rowcount == 1
        raise pymysql.err.OperationalError(9999, "验收故障")

    with monkeypatch.context() as patch:
        patch.setattr(mysql_library, "_write", fail_after_write)
        with pytest.raises(StoreUnavailable):
            writer.upload(filename, b"changed", "public")
    old = next(d for d in reader.visible(True) if d["id"] == first["id"])
    assert (old["version"], old["access"], old["parts"][0]["text"]) == (1, "admin", "original")
    assert not any(d["id"] == old["id"] for d in reader.visible(False))
    assert writer.upload(filename, b"changed", "public")["version"] == 2
