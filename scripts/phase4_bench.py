"""本机 Docker 的精排对照实验。仅使用已审核的公开练习题，--live 会消耗百炼额度。"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier

import httpx

from scripts.benchmark_stack import FIXTURE_HASH, ROOT, require, source_ids, trace, verify

OPTIONS = dict(top_k=3, method="hybrid", hierarchy=True, generate=False, rewrite_llm=False)
CASES = ("cases-6", "cases-40", "holdout-3", "holdout-8")


def questions():
    for key in CASES:
        name, n = key.split("-")
        yield key, json.loads((ROOT / f"evaluation/{name}.json").read_text("utf8"))[int(n) - 1]["question"]


def measure(client, parts, bank, case, cached, gate=None):
    # 预热只查向量，避免提前填充精排缓存。HTTP 时间包含读取完整 SSE 流。
    body = dict(OPTIONS, question=bank[case], rerank=gate is not None)
    if cached and gate:
        body["cache_rerank"] = True
    if gate:
        gate.wait(timeout=10)
    start = time.perf_counter()
    response = client.post("ask", json=body).raise_for_status()
    total = round(1000 * (time.perf_counter() - start), 2)
    events = [json.loads(s[5:]) for s in response.iter_lines() if s.startswith("data:")]
    item, last = events[0], events[-1]
    require(item["type"] == "retrieval" and last["type"] == "done"
            and last["mode"] == "offline" and not last.get("warning"), "stream_failed")
    ids = source_ids(item, parts)
    meta, info = trace(item), item["trace"]
    require(len(ids) >= 2, "too_few_candidates")
    if not gate:
        return
    require(meta["query_cache"] == "hit" and info["rerank_status"] == "qwen3-rerank", "unexpected_path")
    cache = info.get("rerank_cache", "bypass")
    # 旧版精排成功必有一次外呼。启用缓存的版本必须读到服务端计数，不能靠耗时猜命中。
    require(cache in (("miss", "hit") if cached else ("bypass",)), "cache_unavailable")
    calls = info["rerank_calls"] if cached else info.get("rerank_calls", 1)
    require(calls == int(cache != "hit"), "call_mismatch")
    return dict(case=case, ids=ids, scores=[h["rerank_score"] for h in item["sources"]],
                http_ms=total, rerank_ms=info["rerank_ms"], candidates=info["candidates"],
                cache=cache, calls=calls, **meta)


def summarize(rows):
    # nearest rank，便于直接从原始样本复核。
    out = dict(requests=len(rows), calls=sum(r["calls"] for r in rows),
               hits=sum(r["cache"] == "hit" for r in rows))
    for name in ("http_ms", "rerank_ms"):
        times = sorted(row[name] for row in rows)
        for p in (50, 95):
            out[f"{name}_p{p}"] = times[math.ceil(p * len(times) / 100) - 1]
    return out


def run(client, baseline):
    docs, parts = verify(client)
    bank = dict(questions())
    report = dict(utc=datetime.now(timezone.utc).isoformat(), questions=bank, options=OPTIONS,
                  fixture=FIXTURE_HASH, concurrency=4, cache_rerank=bool(baseline))
    if baseline:
        require(not baseline["cache_rerank"] and all(report[k] == baseline[k] for k in
                ("fixture", "options", "questions", "concurrency")), "different_baseline")
    for case in CASES:
        measure(client, parts, bank, case, False)
    rows = []
    # 前四轮各用一个新题并发请求，后四轮每轮四道不同的旧题。两组完全同序。
    waves = [(q,) * 4 for q in CASES] + [CASES] * 4
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, group in enumerate(waves, 1):
            require(client.get("documents").raise_for_status().json() == docs, "library_changed")
            gate = Barrier(4)
            jobs = [pool.submit(measure, client, parts, bank, case, bool(baseline), gate) for case in group]
            rows.extend(dict(wave=i, **job.result()) for job in jobs)
    verify(client)
    report.update(rows=rows, overall=summarize(rows), burst=summarize(rows[:16]), repeat=summarize(rows[16:]))
    if baseline:
        pairs = list(zip(rows, baseline["rows"], strict=True))
        require(all((a["wave"], a["case"]) == (b["wave"], b["case"]) for a, b in pairs), "different_order")
        report["same_top3"] = sum(a["ids"] == b["ids"] for a, b in pairs)
        report["same_scores"] = sum(a["scores"] == b["scores"] for a, b in pairs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--baseline", type=Path, help="指定未开缓存的报告，本次就会启用缓存")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output_exists")
    before = json.loads(args.baseline.read_text("utf8")) if args.baseline else None
    with httpx.Client(base_url="http://127.0.0.1:8765/api/", timeout=60, trust_env=False) as http:
        result = run(http, before)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print({k: v for k, v in result.items() if k not in ("rows", "questions")})
