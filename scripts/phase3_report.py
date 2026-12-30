"""离线汇总多份相互独立的配对数据，保留各轮指标和 Bad Case 对应的输入及输出。"""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from statistics import median

from scripts.phase3_metrics import summarize, review_template, STAGES, _save


def combine(paths):
    combined = dict(rows=[], runs=[], meta={})
    for path in paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        meta = {k:v for k,v in data["meta"].items() if k != "blind"}
        if combined["meta"] and combined["meta"] != meta:
            raise ValueError("模型、资料或检索配置不一致")
        combined["meta"] = meta
        combined["runs"].append(dict(name=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                                     fixture=data["meta"]["blind"], count=len(data["rows"])))
        combined["rows"].extend(data["rows"])
    result = summarize(combined)
    by_id = {row["case"]: row for row in combined["rows"]}
    for item in result["bad_cases"]:
        row = by_id[item["case"]]
        item.update(previous_question=row.get("previous_question", ""), gold=row["gold"],
                    observed=row.get(item["stage"]), must=row["must"])
    # 短拒答和多次模型请求混在一起会掩盖可答题耗时，按问题类型再看一次中位数。
    for name in STAGES:
        section = result[name]
        section["latency_by_intent"] = {}
        for intent in ("answer", "partial", "clarify", "refuse"):
            records = [row[name] for row in combined["rows"] if row["intent"] == intent
                       and row["case"] not in section["failed"]]
            if records:
                section["latency_by_intent"][intent] = dict(n=len(records), p50_ms=round(median(
                    record["http_ms"] for record in records), 2))
        section["modes"] = Counter((row.get(name) or {}).get("mode", "error") for row in combined["rows"])
    return combined, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--dir", type=Path, required=True, help="全新结果目录")
    args = parser.parse_args()
    report, result = combine(args.inputs)
    args.dir.mkdir(parents=True, exist_ok=False)
    _save(args.dir / "pairs.json", report)
    _save(args.dir / "metrics.json", result)
    _save(args.dir / "review.json", review_template(report))
    print("pairs", result["paired"], "total", result["total"])
    for stage in STAGES:
        print(stage, result[stage]["passed"], result[stage]["http"])
    return int(result["paired"] != result["total"])


if __name__ == "__main__":
    raise SystemExit(main())
