"""离线复核首轮对照。只读 JSON，按照原始 ID 重新计算指标，不依赖 .env 和模型。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

DEFAULT = Path(__file__).resolve().parents[1] / "docs/evidence/phase2-first.json"
STAGES = ("baseline", "split", "rules", "rewrite", "rerank")


def full(row, stage, k):
    return bool(row["gold"]) and set(row["gold"]).issubset(row[stage][:k])


def stats(rows, stage):
    valid = [r for r in rows if r["gold"]]
    invalid = [r for r in rows if not r["gold"]]
    overlaps = [len(set(r[stage][:3]) & set(r["gold"])) / len(r["gold"]) for r in valid]
    return {
        "hit1": sum(bool(set(r[stage][:1]) & set(r["gold"])) for r in valid),
        **{f"full{k}": sum(full(r, stage, k) for r in valid) for k in (2, 3, 5)},
        "recall3": round(mean(overlaps), 5) if valid else None,
        "empty": sum(not r[stage] for r in invalid),
    }


def review(record):
    rows = record["rows"]
    if len(set(r["case"] for r in rows)) != record["all"]["count"] or len(rows) != record["all"]["count"]:
        raise ValueError("题目重复或丢失")
    if any("error" in r for r in rows):
        raise ValueError("存在失败样本，请先检查原始记录")
    for row in rows:
        for stage in STAGES:
            if len(set(row[stage])) != len(row[stage]) or len(row[stage]) > 5:
                raise ValueError(f"候选数量或去重异常 {row['case']} {stage}")
    groups = {"all": rows, "new": [r for r in rows if r["case"].startswith("phase2_")]}
    for name in record["groups"]:
        groups[name] = [r for r in rows if r["case"].startswith(name + "-")]
    result = {}
    for name, group in groups.items():
        stages = {s: stats(group, s) for s in STAGES}
        if name != "new":
            original = record["all"] if name == "all" else record["groups"][name]
            for stage, values in stages.items():
                top = original["top3"][stage]
                if (top["full"], top["hit1"], top["empty"], top["recall"],
                    original["top5"][stage]["full"]) != (values["full3"], values["hit1"],
                    values["empty"], values["recall3"], values["full5"]):
                    raise ValueError(f"逐题复算与报告不符 {name} {stage}")
        result[name] = dict(total=len(group), answerable=sum(bool(r["gold"]) for r in group),
                            multi=sum(len(r["gold"]) > 1 for r in group), stages=stages)
    # 相邻两步对比。首位只需命中任一证据，多证据齐全是另一个指标。
    changes = {}
    for before, after in zip(STAGES, STAGES[1:]):
        diff = {}
        for k in (1, 2, 3):
            def success(row, stage):
                if k == 1:
                    return bool(set(row[stage][:1]) & set(row["gold"]))
                return full(row, stage, k)
            for direction, src, dst in (("gain", before, after), ("loss", after, before)):
                diff[f"{direction}{k}"] = [x["case"] for x in rows if not success(x, src) and success(x, dst)]
        changes[after] = diff
    latency = {}
    for stage, tag in (("rewrite", "deepseek"), ("rerank", "qwen3-rerank")):
        times = sorted(x[f"{stage}_ms"] for x in rows if x[f"{stage}_status"] == tag)
        if times:
            latency[stage] = dict(n=len(times), median_ms=round(median(times), 2),
                                  p95_ms=times[math.ceil(.95*len(times))-1])
    return dict(groups=result, changes=changes, latency=latency,
                degraded=[x["case"] for x in rows if x.get("degraded")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(review(json.loads(args.file.read_text("utf-8-sig"))), indent=2))
