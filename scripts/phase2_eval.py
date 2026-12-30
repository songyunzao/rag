"""本机完整栈的付费对照实验。只使用指纹校验通过的教学案例，不修改日常文档。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory

import httpx

from edumind.api import Query, create_app
from edumind.config import Settings
from edumind.query_cache import QueryCache
from scripts.benchmark_stack import ROOT, FIXTURE_HASH, verify, require
from scripts.ranking_trial import FRESH_HASH

FROZEN = {
    "fresh.json": FRESH_HASH,
    "phase2_blind.json": "f6cd49340939d6357321e8fee433098fbf4cef5416613e85cc0987ec54bae7a8",
    "phase2_long.json": "be3bdb98a5a67a08af84a43dea0f0e2bcf8c04e77b6e99a299e585cbb265af32",
    "phase2_long.md": "58b821f13b460b349f5e3e2250ddc71e53977338515a9d1322e3102156fc3cee",
}
STAGES = ("baseline", "split", "rules", "rewrite", "rerank")


def summarize(rows, stage, k):
    valid = [r for r in rows if r["gold"]]
    invalid = [r for r in rows if not r["gold"]]
    coverage = []
    reciprocal = []
    for row in valid:
        rank = row[stage][:k]
        coverage.append(len(set(rank).intersection(row["gold"])) / len(row["gold"]))
        reciprocal.append(next((1/i for i, key in enumerate(rank, 1) if key in row["gold"]), 0))
    return dict(answerable=len(valid), unanswerable=len(invalid),
                hit1=reciprocal.count(1), full=coverage.count(1),
                recall=round(mean(coverage), 5) if coverage else None,
                mrr=round(mean(reciprocal), 5) if reciprocal else None,
                empty=sum(not row[stage] for row in invalid))


def annotate(group, chunks):
    # 只用人工标注短语定位父块，模型、排序函数和 Prompt 都不会收到标准答案。
    cases = json.loads((ROOT / "evaluation" / (group+".json")).read_text("utf8"))
    for number, row in enumerate(cases, 1):
        gold = []
        for label in row["expected"]:
            matches = [c["id"] for c in chunks if label in c["text"]]
            require(len(matches) == 1, "label_changed")
            gold.extend(matches)
        yield f"{group}-{number}", Query(question=row["question"],
                previous_question=row.get("previous_question", ""), top_k=5, generate=False), sorted(set(gold))


def measure(service, chunks, item):
    name, query, gold = item
    row = dict(case=name, gold=gold)
    try:
        baseline = service.search(query, True, chunks=chunks)
        require(not baseline["warning"] and baseline["embedding"] == service.settings.embedding_model,
                "baseline_fallback")
        row["baseline"] = [s["id"] for s in baseline["sources"]]
        enhanced = query.model_copy(update=dict(hierarchy=True, rewrite_llm=True, rerank=True))
        result = service.search(enhanced, True, chunks=chunks, audit=row)
        info = result["trace"]
        require(result["embedding"] == service.settings.embedding_model, "embedding_fallback")
        require(info["query_cache"] == "hit", "paired_query_cache_miss")
        require([s["id"] for s in result["sources"]] == row["rerank"], "order_mismatch")
        for key in ("parents", "segments", "vector_store", "candidates", "rewrite_ms",
                    "rerank_ms", "rewrite_status", "rerank_status"):
            row[key] = info[key]
        if result["warning"]:
            row["degraded"] = True
            for key in ("rewrite_reason", "rerank_reason"):
                if key in info:
                    row[key] = info[key]
    except Exception as exc:
        # 错误输出禁止包含请求头、原始供应商响应或未核验的文档内容。
        row["error"] = type(exc).__name__
    return row


def metrics(rows):
    clean = [r for r in rows if "error" not in r]
    return dict(count=len(rows), failed=len(rows)-len(clean), degraded=sum(bool(r.get("degraded")) for r in clean),
                top2={k:summarize(clean, k, 2) for k in STAGES},
                top3={k:summarize(clean, k, 3) for k in STAGES},
                top5={k:summarize(clean, k, 5) for k in STAGES})


def run(groups, cfg, client, tmp):
    from fastapi.testclient import TestClient

    docs, parts = verify(client)
    short = [parts[f"{doc['id']}-1-{i}"] for doc in docs for i in range(1, doc["chunks"] + 1)]
    for filename, expected in FROZEN.items():
        raw = (ROOT / "evaluation" / filename).read_text("utf8")
        require(hashlib.sha256(raw.encode()).hexdigest() == expected, "fixture_changed")

    # 长文通过真实上传路由进入隔离文件库，绝不向日常 MySQL 添加测试资料。
    app = create_app(replace(cfg, root=tmp, docker_stack=False, password=""))
    long_service = app.state.service
    long_service.cloud.queries = QueryCache()
    with TestClient(app) as isolated:
        name = "phase2_long.md"
        upload = isolated.post("/api/documents", files={"file": (name, (ROOT/"evaluation"/name).read_bytes())})
        require(upload.status_code == 200, "upload_failed")
    long = long_service.library.chunks(True)
    # 建好两组检索索引后计时。核对题库签名与片段顺序，回查仍走正式的父块查询方法。
    short_service = create_app(cfg).state.service
    tasks = []
    for group in groups:
        service, corpus = (long_service, long) if group == "phase2_long" else (short_service, short)
        view = service.catalog.snapshot(True)
        require([p["id"] for p in view.parents] == [p["id"] for p in corpus], "fixture_order_changed")
        tasks.extend((group, service, view, item) for item in annotate(group, corpus))

    buckets = {name:[] for name in groups}
    def work(args):
        key, service, corpus, item = args
        return key, measure(service, corpus, item)
    with ThreadPoolExecutor(max_workers=2) as workers:
        for i, (group, row) in enumerate(workers.map(work, tasks), 1):
            buckets[group].append(row)
            if i % 20 == 0 or i == len(tasks):
                print(f"completed {i}/{len(tasks)}", file=sys.stderr, flush=True)
    return buckets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--groups", nargs="+", choices=["cases","holdout","fresh","phase2_blind","phase2_long"],
                        default=["cases","holdout","fresh","phase2_blind","phase2_long"])
    args = parser.parse_args()
    config = Settings.read()
    require(config.docker_stack and config.embedding_enabled and config.chat_key, "missing_stack")
    report = dict(time=datetime.now(timezone.utc).isoformat(), fixtures={"base":FIXTURE_HASH, **FROZEN},
                  embedding=config.embedding_model, rewrite=config.model, rerank="qwen3-rerank")
    with TemporaryDirectory() as tmp, httpx.Client(base_url="http://127.0.0.1:8765/api/",
                                                   trust_env=False, timeout=15) as client:
        buckets = run(list(dict.fromkeys(args.groups)), config, client, Path(tmp))
    rows = [row for batch in buckets.values() for row in batch]
    report["groups"] = {key:metrics(batch) for key,batch in buckets.items()}
    report["all"] = metrics(rows)
    for stage, used in (("rewrite", "deepseek"), ("rerank", "qwen3-rerank")):
        times = [r[stage+"_ms"] for r in rows if r.get(stage+"_status") == used]
        report[stage+"_stats"] = dict(status=Counter(r.get(stage+"_status","error") for r in rows),
                                      median_ms=round(median(times), 2) if times else None)
    report["rows"] = rows
    print(json.dumps(report, allow_nan=False, ensure_ascii=True))
    return int(report["all"]["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
