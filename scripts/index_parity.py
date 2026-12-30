"""并排验证文件余弦与 Qdrant 的检索结果。只发送固定题库中的问题，不调用 DeepSeek。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from statistics import mean, median
import time

import httpx

from edumind.config import Settings
from edumind.retrieval import rank, rewrite
from edumind.service import Cloud
from scripts.benchmark_stack import ROOT, FIXTURE_HASH, verify, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="确认批量编码随附的回归题")
    parser.parse_args()
    with httpx.Client(base_url="http://127.0.0.1:8765/api/", trust_env=False, timeout=10) as api:
        docs, parts = verify(api)
    # 按文档主库的顺序计算，保留同分时的原始排序规则。
    chunks = [parts[f"{doc['id']}-1-{i}"] for doc in docs for i in range(1, doc["chunks"]+1)]
    cfg = Settings.read()
    cloud = Cloud(cfg)
    require(cfg.docker_stack and cloud.index and cfg.embedding_enabled, "no_stack")
    keys = [hashlib.sha256((cfg.embedding_model+"\0"+c["title"]+"\n"+c["text"]).encode()).hexdigest()
            for c in chunks]

    def read_snapshot():
        return json.loads(cloud.cache.read_text("utf8"))

    def missing(keys):
        raise RuntimeError("请先从页面执行一次向量检索，确认 Qdrant 已完整索引。")

    cases = []
    for group in ("cases", "holdout"):
        for n, row in enumerate(json.loads((ROOT / f"evaluation/{group}.json").read_text("utf8")), 1):
            expected = set()
            for phrase in row["expected"]:
                ids = [c["id"] for c in chunks if phrase in c["text"]]
                require(len(ids) == 1, "label_changed")
                expected.update(ids)
            cases.append((f"{group}-{n}", rewrite(row["question"], row.get("previous_question", "")), expected))
    cache = read_snapshot()
    require(all(key in cache for key in keys), "incomplete_cache")
    cloud.index.sync_and_search(chunks, keys, cache[keys[0]], missing, 20)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "model": cfg.embedding_model,
              "count": len(cases), "fixture_sha256": FIXTURE_HASH, "rows": []}

    # 所有方法复用同一批真实问题向量。计时只测取分数，不含模型和规则排序。
    with cloud.client(cfg.embedding_key) as client:
        vectors = []
        for i in range(0, len(cases), 10):
            vectors.extend(cloud._embed(client, [q for _,q,_ in cases[i:i+10]]))

    for (label, q, expected), vector in zip(cases, vectors, strict=True):
        scores, times = {}, {}

        def local():
            snapshot = read_snapshot()
            return {c["id"]:math.fsum(a*b for a,b in zip(vector,snapshot[key],strict=True))
                    for c,key in zip(chunks,keys,strict=True)}

        def indexed():
            return cloud.index.sync_and_search(chunks, keys, vector, missing, 20)[0]

        paths = [("local", local), ("qdrant", indexed)]
        for method, fn in (paths if len(report["rows"]) % 2 == 0 else reversed(paths)):
            begin = time.perf_counter()
            scores[method] = fn()
            times[method] = round((time.perf_counter()-begin)*1000, 3)

        def select(method, values):
            return [c["id"] for c in rank(q, chunks, method, 5, values)]

        outcome = {"bm25":select("bm25", None), "tfidf":select("vector", None),
                   "vector":select("vector", scores["qdrant"]),
                   "hybrid":select("hybrid", scores["qdrant"])}
        changed = {mode: ids for mode in ("vector","hybrid")
                   if (ids := select(mode, scores["local"])) != outcome[mode]}
        report["rows"].append(dict(case=label, expected=sorted(expected), ms=times,
                                   ranked=outcome, local_differences=changed))

    rows = report["rows"]
    yes = [row for row in rows if row["expected"]]
    no = [row for row in rows if not row["expected"]]
    metrics = {}
    for mode in ("bm25","tfidf","vector","hybrid"):
        metrics[mode] = dict(hit1=sum(bool(r["ranked"][mode] and r["ranked"][mode][0] in r["expected"]) for r in yes),
                             recall5=mean(len(set(r["expected"]).intersection(r["ranked"][mode]))/len(r["expected"])
                                          for r in yes),
                             refused=sum(not r["ranked"][mode] for r in no))
    report.update(answerable=len(yes), unanswerable=len(no), metrics=metrics,
                  changed_cases=[r["case"] for r in rows if r["local_differences"]],
                  median_ms={m:round(median(r["ms"][m] for r in rows),3) for m in ("local","qdrant")})
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
