"""通过原上传入口产生父块，验证目录与批量回查使用同一权限规则。"""
import os
from pathlib import Path
from uuid import uuid4

import pytest

from edumind.library import Library
from edumind.mysql_library import MysqlLibrary


@pytest.fixture(params=[
    "file",
    pytest.param("mysql", marks=pytest.mark.skipif(
        os.getenv("EDUMIND_TEST_STACK") != "1", reason="限隔离 MySQL 验收环境")),
])
def stores(request, tmp_path):
    if request.param == "file":
        library = Library(tmp_path)
        return library, library
    password = Path("/run/edumind/db_password").read_text().strip()
    return MysqlLibrary(tmp_path, password), MysqlLibrary(tmp_path, password)


def test_parent_lookup_obeys_current_version_access_and_position(stores, monkeypatch):
    writer, reader = stores
    prefix = uuid4().hex
    name = prefix + ".md"
    content = "# 课程 A\n第一段🌙\n# 课程 B\n第二段\n# 课程 C\n第三段".encode()
    public = writer.upload(name, content)["id"]
    private = writer.upload(prefix + ".txt", b"internal", "admin")["id"]
    parts = [p for p in reader.chunks(True) if p["document_id"] in {public, private}]
    assert [p["text"] for p in parts] == ["第一段🌙", "第二段", "第三段", "internal"]
    first, second, third, internal = [p["id"] for p in parts]

    def manifest(admin):
        return [(k, v) for k, v in reader.manifest(admin) if k in {public, private}]

    # 在原有入口读完预期值后，不允许用全量 chunks() 代替精确回查。
    monkeypatch.setattr(reader, "chunks", lambda *_: pytest.fail("不应读取全部父块"))
    assert manifest(False) == [(public, 1)]
    assert manifest(True) == [(public, 1), (private, 1)]
    invalid = [None, {}, "", "x" * 24 + "-1-1", first + ":child:0:2",
               first + " ", public + "-1-0", public + "-1-01", public + "-1-4",
               public + "-1-999999999999999999999", first + "' OR 1=1"]
    assert reader.fetch_parents([], True) == {}
    assert reader.fetch_parents(invalid, True) == {}
    mixed = [third, third, internal, first, *invalid]
    assert reader.fetch_parents(mixed, False) == {first: parts[0], third: parts[2]}
    assert reader.fetch_parents(mixed, True) == {first: parts[0], third: parts[2], internal: parts[3]}

    # 同名更新保留文档 ID；旧快照的命中不能读到新版相同位置的片段。
    assert writer.upload(name, content, "admin")["version"] == 2
    current = public + "-2-2"
    assert manifest(False) == []
    assert manifest(True) == [(public, 2), (private, 1)]
    assert reader.fetch_parents([first, second, current], False) == {}
    assert reader.fetch_parents([first, second, current], True) == {
        current: dict(parts[1], version=2, id=current)}
    writer.toggle(public, False)
    assert manifest(True) == [(private, 1)]
    assert reader.fetch_parents([current], True) == {}
    writer.toggle(public, True)
    assert reader.fetch_parents([current], False) == {}
    assert reader.fetch_parents([current], True)[current]["text"] == "第二段"
