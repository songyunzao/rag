"""倒排检索与原整库打分对照。只在内存解析随项目提供的资料。"""
from pathlib import Path
import unittest
from unittest.mock import patch

from edumind.hierarchy import child_chunks
from edumind.parsing import parse
from edumind.retrieval import IndexedChunks, rank, _terms


ROOT = Path(__file__).resolve().parents[1]


def fixture():
    rows = []
    for name in ("knowledge/数学课程卡.md", "knowledge/科学第二课 水的变化.srt",
                 "knowledge/数学第四课 小数.srt", "evaluation/phase2_long.md"):
        path = ROOT / name
        for item in parse(path.name, path.read_bytes()):
            rows.append(dict(item, id=str(len(rows)), name=path.name))
    return rows


class IndexedRankTests(unittest.TestCase):
    def test_scores_and_sources_match_on_original_and_subdivided_passages(self):
        parents = fixture()
        for rows in (parents, child_chunks(parents)):
            index = IndexedChunks(rows)
            self.assertEqual(list(index), rows)
            # 故意倒序并加入一个不可见 ID，覆盖云端分数的权限与同分顺序。
            remote = {r["id"]: 0.85 for r in reversed(rows[::3])}
            remote["hidden"] = 1.0
            for query in ("数学半年卡多少钱？", "图书角里两本同名书怎么登记？",
                          "SQ-M06 价格", "冰块融化", "0.75", "物理讲义", "未知编号 SQ-Z999"):
                for method in ("bm25", "vector", "hybrid"):
                    for semantic in (None, {}, remote):
                        args = dict(method=method, semantic=semantic, top_k=3, take=8)
                        self.assertEqual(rank(query, index, **args), rank(query, rows, **args),
                                         (query, method, semantic is not None))

    def test_query_does_not_tokenize_documents_or_rebuild_scores(self):
        rows = child_chunks(fixture())
        question = "水的变化"
        index = IndexedChunks(rows)
        subtitles = [r for r in rows if r["name"].endswith(".srt")]
        selected = [r for r in subtitles if question in r["name"]]
        expected = rank(question, selected, "bm25")
        self.assertTrue(expected)
        expected_subtitles = rank(question, subtitles, "bm25")
        # 索引建成后，只允许处理提问本身及学科关键词。
        with patch("edumind.retrieval._scores", side_effect=AssertionError("重复打分")), \
             patch("edumind.retrieval._passage", side_effect=AssertionError("重复解析原文")), \
             patch("edumind.retrieval._terms", wraps=_terms) as terms:
            self.assertTrue(rank(question, index))
            self.assertEqual(rank(question, index.subtitles, "bm25"), expected_subtitles)
            self.assertEqual(rank(question, index.subtitles.subset(selected), "bm25"), expected)
            self.assertTrue(all(len(call.args[0]) <= len(question) for call in terms.call_args_list))

    def test_ties_come_from_document_order_even_when_one_channel_is_empty(self):
        rows = [dict(id=str(i), text="测试内容") for i in range(35)]
        index = IndexedChunks(rows)
        for semantic in ({}, {c["id"]: 0.8 for c in reversed(rows)}):
            hits = rank("测试内容", index, semantic=semantic, take=40)
            self.assertEqual([h["id"] for h in hits], [str(i) for i in range(20)])
            self.assertEqual(hits, rank("测试内容", rows, semantic=semantic, take=40))
            self.assertEqual(hits[0]["score"], 1.6 if semantic else 1.1)
        self.assertEqual(rank("测试", index.subtitles, "bm25"), [])
        with self.assertRaises(KeyError):
            index.subset([{"id": "hidden"}])
        with self.assertRaises(ValueError):
            IndexedChunks([rows[0], rows[0]])
