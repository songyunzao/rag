"""用同一批冻结问题分别走旧问答和核验模式。仅在本机内置演示库使用。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import httpx

from scripts.benchmark_stack import ROOT, verify, source_ids, require, FIXTURE_HASH
from scripts.phase2_eval import FROZEN

BLIND = "a5523a21a547f618458cbb05e14d49fbe73e5a774ed77bd11820284d489fbb6a"
HOLDOUT = "6fe7f2c1d29e1420bde18aa732e25d4ddd65a60213f18427507a30b6bbe82248"
# 第一阶段及第二阶段曾命中相关资料但缺少具体事实的 7 道题。
PREVIOUS = {
    "fresh": {17: "无续费赠送天数", 18: "无回形针数量差", 19: "无客服下班时间", 20: "无器材配送方式"},
    "phase2_blind": {16: "无升卡折算规则", 17: "无第一次伸出长度", 18: "无安卓最低版本"},
}
OPTIONS = dict(top_k=3, method="hybrid", hierarchy=True, rewrite_llm=True, rerank=True, generate=True)


def questions(parts, holdout):
    groups = ("phase3_holdout",) if holdout else ("phase3_blind", *PREVIOUS)
    for group in groups:
        filename = group + ".json"
        raw = (ROOT / "evaluation" / filename).read_text("utf8")
        digest = FROZEN[filename] if group in PREVIOUS else (HOLDOUT if holdout else BLIND)
        require(hashlib.sha256(raw.encode()).hexdigest() == digest, "fixture_changed")
        for n, case in enumerate(json.loads(raw), 1):
            if group in PREVIOUS:
                if n not in PREVIOUS[group]:
                    continue
                require(case["expected"] == [], "label_changed")
                case.update(intent="refuse", rubric=PREVIOUS[group][n], must=[], forbidden=[])
            gold = []
            for label in case["expected"]:
                found = [pid for pid, part in parts.items() if label in part["text"]]
                require(len(found) == 1, "bad_gold_label")
                gold.extend(found)
            yield dict(case=f"{group}-{n}", question=case["question"],
                       previous_question=case.get("previous_question", ""), gold=sorted(set(gold)),
                       **{k:case[k] for k in ("intent", "rubric", "must", "forbidden")})


def request(client, docs, parts, row, guarded):
    # 白名单构造请求，避免把评分标准、目标证据或任何凭据传入问答。
    body = dict(OPTIONS, question=row["question"], previous_question=row["previous_question"])
    if guarded:
        body["guard"] = True
    current = client.get("documents").raise_for_status().json()
    require(sorted(current, key=lambda d:d["id"]) == sorted(docs, key=lambda d:d["id"]), "library_changed")
    start = perf_counter()
    response = client.post("ask", json=body).raise_for_status()
    elapsed = round((perf_counter()-start)*1000, 2)
    events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
    first, last = events[0], events[-1]
    require(first["type"] == "retrieval" and last["type"] == "done", "stream_error")
    require(first["trace"]["vector_store"] == "qdrant", "vector_fallback")
    answer = "".join(e["text"] for e in events[1:-1])
    require(answer.strip() and not re.search(r"sk-[a-zA-Z0-9]{12,}", answer), "invalid_output")
    ids = source_ids(first, parts)
    require(len(ids) <= 3, "bad_topk")
    quality = last.get("quality", {})
    require(bool(quality) == guarded, "guard_contract")
    # 不导出提示词和内部草稿。复查时按 sources 的 ID 读取示例原文。
    return dict(answer=answer, ids=ids, mode=last["mode"], warning=last["warning"], http_ms=elapsed,
                citations=[int(n) for n in re.findall(r"\[(\d+)\]", answer)],
                trace={key:first["trace"][key] for key in ("rewrite_status","rerank_status","query_cache",
                        "recovery_probes","recovery_hits") if key in first["trace"]},
                quality={k:v for k,v in quality.items() if k != "generation_prompt"})


def run(out, port, baseline=None, holdout=False):
    require(not out.exists(), "use_new_output_filename")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/", timeout=110, trust_env=False) as client:
        docs, parts = verify(client)
        status = client.get("status").raise_for_status().json()
        rows = list(questions(parts, holdout))
        guarded = baseline is not None
        stage = "enhanced" if guarded else "baseline"
        meta = dict(fixture=FIXTURE_HASH, blind=HOLDOUT if holdout else BLIND, model=status["model"],
                    options=OPTIONS, embedding=status["embedding"])
        report = dict(meta=meta, rows=rows)
        if guarded:
            require(status.get("guard_available"), "guard_unavailable")
            old = json.loads(baseline.read_text("utf-8-sig"))
            require(old["meta"] == meta and len(old["rows"]) == len(rows), "different_environment")
            for current, saved in zip(rows, old["rows"]):
                require(current == {k:v for k,v in saved.items() if k != "baseline"}, "baseline_changed")
                current["baseline"] = saved["baseline"]
            report["baseline_utc"] = old["baseline_utc"]
        report[stage+"_utc"] = datetime.now(timezone.utc).isoformat()

        def one(row):
            try:
                row[stage] = request(client, docs, parts, row, guarded)
            except Exception as exc:
                row[stage] = {"error": type(exc).__name__}
            return row

        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, row in enumerate(pool.map(one, rows), 1):
                print(i, row["case"], row[stage].get("mode", "error"), file=sys.stderr, flush=True)
        report["errors"] = [r["case"] for r in rows if r[stage].get("error")]
        report["warnings"] = [r["case"] for r in rows if r[stage].get("warning")]
        if guarded:
            report["changed_ids"] = [r["case"] for r in rows if r["baseline"].get("ids") != r[stage].get("ids")]
        with out.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        print({k:report[k] for k in ("errors","warnings","changed_ids") if k in report})
        return int(bool(report["errors"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", required=True, action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--baseline", type=Path, help="指定第一轮输出后测试增强版")
    parser.add_argument("--holdout", action="store_true", help="单独复测独立 12 题")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(run(args.out, args.port, args.baseline, args.holdout))
