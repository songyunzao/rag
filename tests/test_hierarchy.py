"""通过原有上传入口与旧快照测试检索时切分，不加载配置文件或调用模型。"""
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.hierarchy import child_chunks, collapse
from edumind.library import Library
from edumind.retrieval import rank


def test_uploaded_document_preserves_parent_citations_and_storage(tmp_path):
    client = TestClient(create_app(Settings(root=tmp_path)))
    first = "前面讲解试验的步骤，记录每次的变化。" * 8
    body = first + "课程编号 SQ-M06，观察种子需要 0.75 升水。" + "接下来由老师讲解试验数据。" * 7
    response = client.post("/api/documents", files={"file": ("教案.md", "# 教室\n" + body)})
    assert response.status_code == 200 and response.json()["chunks"] == 1
    doc = client.get("/api/documents/" + response.json()["id"]).json()
    parents = doc["chunks"]
    assert parents[0]["text"] == body
    snapshot = deepcopy(parents)
    children = child_chunks(parents)
    assert len(children) >= 2 and children[0]["text"].endswith("。")
    hits = rank("SQ-M06 观察种子", children)
    result = collapse(hits, parents, limit=1)
    assert result == [dict(parents[0], score=hits[0]["score"], matched_text=hits[0]["text"])]
    assert "SQ-M06" in result[0]["matched_text"]
    assert parents == snapshot == Library(tmp_path).chunks(False)
    assert child_chunks(Library(tmp_path).chunks(False)) == children


def test_short_chunks_and_distinct_parents(tmp_path):
    library = Library(tmp_path)
    library.upload("讲义.md", ("# 短说明\n简短原文。\n# 长说明\n" + "正文。" * 145).encode())
    library.upload("另一份.md", "另一份原文".encode())
    parents = library.chunks(False)
    short, *long, other = child_chunks(parents)
    assert len(long) >= 2
    assert short == parents[0] and other == parents[-1]
    # 不连续的候选、重复父块、未知 ID 都不能改变原本的父块序号或挤掉下一条可见证据。
    rows = [dict(long[1], score=0.9), dict(id="missing", score=0.85),
            dict(long[0], score=0.8), dict(other, score=0.7), dict(short, score=0.6)]
    hits = collapse(rows, parents, 2)
    assert [x["id"] for x in hits] == [parents[1]["id"], parents[2]["id"]]
    assert hits[0]["score"] == 0.9 and hits[1] == dict(other, score=0.7)
    assert collapse(rows, [], 2) == collapse(rows, parents, 0) == child_chunks([]) == []


def test_stale_private_or_forged_hit_not_forwarded(tmp_path):
    library = Library(tmp_path)
    hidden = "内部文档内容。" * 60
    key = library.upload("资料.md", hidden.encode(), "admin")["id"]
    private = dict(child_chunks(library.chunks(True))[0], score=1.0)
    assert collapse([private], library.chunks(False), 5) == []
    library.upload("资料.md", ("新版。" * 120).encode(), "public")
    parents = library.chunks(False)
    assert parents[0]["version"] == 2
    assert collapse([private, dict(private, parent_id=parents[0]["id"])], parents, 5) == []
    current = dict(child_chunks(parents)[0], score=0.8)
    forged = dict(current, text=hidden, title="内部", role="管理员")
    assert collapse([forged], parents, 5) == collapse([current], parents, 5)
    library.toggle(key, False)
    assert not collapse([current], library.chunks(True), 5)


@pytest.mark.parametrize("ending", ["结束。", "End. ", "结束！”", "换行\n"])
def test_sentence_and_paragraph_cut(ending):
    paragraph = "节" * 123 + ending
    parent = dict(id="p", text=paragraph + "续" * 149)
    first, second = child_chunks([parent])
    assert first["text"].rstrip() == paragraph.rstrip()
    assert first["text"][-24:] == second["text"][:24]


@pytest.mark.parametrize("token", ["SQ-M06", "0.75", "3.1415926", "AB_21-02", "３．１４"])
@pytest.mark.parametrize("offset", [154, 178])
def test_no_partial_identifier_or_decimal(token, offset):
    # 分别让重叠窗口左边界或第一个窗口右边界落在词元内部。
    text = "甲" * offset + token + "乙" * 173
    children = child_chunks([dict(id="p", text=text)])
    assert any(token in c["text"] for c in children)
    for child in children:
        for pos in (child["start"], child["end"]):
            assert not offset < pos < offset + len(token)


@pytest.mark.parametrize("text", ["甲" * 10000, "B" * 9000, "字" * 17 + "A" * 180 + "乙" * 170,
                                  "字" * 150 + "A" * 178 + "乙" * 100])
def test_unbroken_input_has_stable_bounded_windows(text):
    parent = dict(id="p", text=text)
    children = child_chunks([parent])
    assert children == child_chunks([parent])
    assert len({c["id"] for c in children}) == len(children)
    assert children[0]["start"] == 0 and children[-1]["end"] == len(text)
    for a, b in zip(children, children[1:]):
        assert a["start"] < b["start"] <= a["end"] < b["end"]
    for child in children:
        assert 0 < len(child["text"]) <= 180
        assert child["text"] == text[child["start"]:child["end"]]
