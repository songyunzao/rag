"""在 PyCharm 单独运行，评估内置资料检索。此脚本不会读取密钥或调用模型。"""
import json
import time
from pathlib import Path
from statistics import mean

from edumind.parsing import parse, TYPES
from edumind.retrieval import rank, rewrite

ROOT = Path(__file__).resolve().parent


def corpus():
    rows = []
    for path in sorted((ROOT / "knowledge").iterdir()):
        if path.suffix.lower() not in TYPES:
            continue
        for i, part in enumerate(parse(path.name, path.read_bytes()), 1):
            rows.append(dict(part, id=f"{path.name}#{i}", name=path.name))
    return rows


def benchmark(cases, rows, method):
    details = []
    for case in cases:
        query = rewrite(case["question"], case.get("previous_question", ""))
        # 评测通过原文标注映射到片段 ID，避免因排序不同改变标准答案。
        expected = set()
        for phrase in case["expected"]:
            matches = [r["id"] for r in rows if phrase in r["text"]]
            if len(matches) != 1:
                raise ValueError(f"标注需唯一对应片段：{phrase}")
            expected.update(matches)
        start = time.perf_counter()
        hits = [x["id"] for x in rank(query, rows, method=method, top_k=5)]
        ms = round((time.perf_counter() - start) * 1000, 3)
        details.append({"question": case["question"], "query": query, "category": case["category"],
                        "expected_ids": sorted(expected), "result_ids": hits, "ms": ms,
                        "recall_at_5": len(expected.intersection(hits)) / len(expected) if expected else None,
                        "hit_at_1": bool(hits and hits[0] in expected) if expected else None,
                        "refused": not hits})
    yes = [r for r in details if r["expected_ids"]]
    no = [r for r in details if not r["expected_ids"]]
    return {"hit_at_1": mean(r["hit_at_1"] for r in yes),
            "recall_at_5": mean(r["recall_at_5"] for r in yes),
            "correct_refusals": sum(r["refused"] for r in no), "unanswerable": len(no),
            "mean_ms": round(mean(r["ms"] for r in details), 2), "details": details}


if __name__ == "__main__":
    rows = corpus()
    report = {}
    print("仅评估离线检索。原留出集首次测量后已用于分析错误，此后仅作回归，不代表泛化成绩。")
    for dataset, title in (("cases", "练习集"), ("holdout", "挑战回归集")):
        cases = json.loads((ROOT / f"evaluation/{dataset}.json").read_text("utf-8"))
        print(f"{title} {len(cases)} 道题，{len(rows)} 个片段")
        report[dataset] = {}
        for method in ("bm25", "vector", "hybrid"):
            r = report[dataset][method] = benchmark(cases, rows, method)
            print(f"{method:8}  Hit@1 {r['hit_at_1']:.1%}  Recall@5 {r['recall_at_5']:.1%}  "
                  f"正确拒答 {r['correct_refusals']}/{r['unanswerable']}  平均 {r['mean_ms']} ms")
    output = ROOT / "storage" / "evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("逐题详情已保存至", output)
