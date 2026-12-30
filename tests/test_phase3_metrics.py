"""离线核对评分。测试只构造本地 JSON、读取冻结题目，不发模型请求。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.phase3_metrics import _save, review_template, summarize

ROOT = Path(__file__).resolve().parents[1]


def result(answer, *ids, ms=10):
    return dict(answer=answer, ids=list(ids), mode="cloud", warning="", http_ms=ms)


def row(case, intent, before, after):
    known = intent in ("answer", "partial")
    return dict(case=case, question="卡多少钱？", rubric="标价十元，未说明是否赠课", intent=intent,
                gold=["A"] if known else [], must=["10元"] if known else [], forbidden=["赠课三天"],
                baseline=before, enhanced=after)


class MetricsTests(unittest.TestCase):
    def test_citations_and_facts_check_text_not_provider_claims(self):
        left = result("10元 [2][3][0]", "A", "B")
        left.update(quality={"decision": "answer", "verifier": "passed"}, citations=[1])
        right = result("10元 [2]", "B", "A")
        right["warning"] = "改写回退"
        report = {"rows": [row("A", "answer", left, right)]}
        old = copy.deepcopy(report)
        summary = summarize(report)
        self.assertEqual(old, report)
        self.assertEqual(summary["baseline"]["answer"]["all_facts"]["rate"], 1)
        self.assertEqual(summary["baseline"]["citations"]["valid"], dict(hit=1, total=3, rate=.33333))
        self.assertEqual(summary["baseline"]["citations"]["any_gold"]["hit"], 0)
        self.assertEqual(summary["enhanced"]["citations"]["full_gold"]["hit"], 1)
        self.assertEqual(summary["enhanced"]["warnings"], ["A"])
        self.assertEqual(summary["changes"], {"gain": ["A"], "loss": []})
        self.assertEqual(summary["changed_ids"], ["A"])
        self.assertEqual(summary["bad_cases"][0]["question"], report["rows"][0]["question"])

    def test_multi_evidence_and_macro_average(self):
        first = result("10元 [1]", "A", "X")
        second = result("10元 [1]", "A")
        a = row("A", "answer", first, result("10元，有效期7天 [2][1]", "A", "B"))
        a["gold"].append("B")
        a["must"].append("7天")
        b = row("B", "answer", second, result("资料不足"))
        s = summarize({"rows": [a, b]})
        self.assertEqual(s["baseline"]["retrieval"]["precision"], .75)
        self.assertEqual(s["baseline"]["retrieval"]["recall"], .75)
        self.assertEqual(s["baseline"]["answerable"]["facts"]["rate"], .66667)
        self.assertEqual(s["baseline"]["answerable"]["all_facts"]["rate"], .5)
        self.assertEqual(s["enhanced"]["retrieval"]["recall"], .5)
        self.assertEqual(s["enhanced"]["answer"]["false_refusal"]["hit"], 1)
        self.assertEqual(s["changes"], dict(gain=["A"], loss=["B"]))

    def test_unknown_and_partial_require_explicit_boundary(self):
        s = summarize({"rows": [
            row("1", "refuse", result("资料不足，但赠课三天"), result("资料中未给出赠课规则。")),
            row("2", "partial", result("10元 [1]", "A"), result("10元 [1]，但没有说明赠课期限。", "A")),
            row("3", "partial", result("缺少资料。"), result("10元 [1]，没有给出赠课信息。", "A")),
        ]})
        self.assertEqual(s["baseline"]["correct_refusal"]["rate"], 0)
        self.assertEqual(s["baseline"]["forbidden"]["hit"], 1)
        self.assertEqual(s["baseline"]["partial"]["false_refusal"]["hit"], 1)
        self.assertEqual(s["enhanced"]["partial"]["false_refusal"]["hit"], 0)
        self.assertEqual(s["enhanced"]["partial"]["passed"]["rate"], 1)
        self.assertEqual(s["enhanced"]["correct_refusal"]["rate"], 1)

    def test_clarification_and_empty_denominators(self):
        a = result("当前知识库没有足够的依据回答这个问题。请补充课程名、商品编号或相关资料。")
        b = result("请问你要了解哪种课程卡？")
        s = summarize({"rows": [row("1", "clarify", a, b)]})
        self.assertEqual(s["baseline"]["clarification"]["rate"], 0)
        self.assertEqual(s["enhanced"]["clarification"]["rate"], 1)
        self.assertIsNone(s["baseline"]["citations"]["valid"]["rate"])
        self.assertIsNone(s["baseline"]["retrieval"]["recall"])
        self.assertIsNone(s["enhanced"]["correct_refusal"]["rate"])

    def test_missing_calls_and_fallbacks_are_visible(self):
        ok = result("10元 [1]", "A")
        error_cases = [None, {"error": "timeout"}, {**ok, "http_ms": float("nan")},
                       {**ok, "mode": "fallback"}, result("10元 [1]", "A", "A")]
        s = summarize({"rows": [row(str(i), "answer", error, ok) for i, error in enumerate(error_cases)]})
        self.assertEqual(s["paired"], 0)
        self.assertEqual(s["changes"]["gain"], [])
        self.assertEqual(len(s["bad_cases"]), 5)
        self.assertEqual(len(s["baseline"]["failed"]), 5)
        self.assertEqual(s["baseline"]["passed"]["rate"], 0)
        self.assertIsNone(s["baseline"]["http"]["p50_ms"])

    def test_bad_labels_rejected(self):
        ok = result("10元 [1]", "A")
        item = row("A", "answer", ok, ok)
        for bad in ([item, item], [{**item, "must": []}], [{**item, "must": ["("]}],
                    [{**item, "forbidden": [".*"]}], [{**item, "gold": []}], []):
            with self.assertRaises(ValueError):
                summarize({"rows": bad})

    def test_numeric_reference_is_not_a_fact(self):
        a = row("1", "answer", result("起点在 [1]", "A"), result("1 秒 [1]", "A"))
        a["must"] = ["1"]
        self.assertEqual(summarize({"rows": [a]})["changes"]["gain"], ["1"])

    def test_latency_and_template_never_overwrite(self):
        batch = [row(str(i), "answer", result("10元 [1]", "A", ms=i), result("10元 [1]", "A"))
                 for i in range(1, 21)]
        report = {"rows": batch}
        self.assertEqual(summarize(report)["baseline"]["http"], dict(n=20, p50_ms=10.5, p95_ms=19))
        manual = review_template(report)
        self.assertEqual(len(manual["rows"]), 40)
        self.assertIsNone(manual["rows"][0]["supported"])
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "review.json"
            _save(target, manual)
            with self.assertRaises(FileExistsError):
                _save(target, {})
            self.assertEqual(json.loads(target.read_text("utf8")), manual)

    def test_labels_in_frozen_question_set_compile(self):
        fixtures = json.loads((ROOT / "evaluation/phase3_blind.json").read_text("utf8"))
        rows = [dict(item, case=str(i), gold=item["expected"]) for i, item in enumerate(fixtures)]
        self.assertEqual(summarize({"rows": rows})["total"], len(fixtures))


if __name__ == "__main__":
    unittest.main()
