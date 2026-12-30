"""宿主机实测本机 Docker 的 SSE 回答。只测已冻结的内置样本，标准答案不进入请求。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
from time import perf_counter

import httpx

from scripts.benchmark_stack import ROOT, verify, require, source_ids
from scripts.phase2_eval import FROZEN

# 5 道原来前三未找齐的题、3 道首位退步的题、7 道返回了干扰片段的无依据题。
SAMPLE = {"fresh": [6, 7, 10, 17, 18, 19, 20], "cases": [6, 40],
          "phase2_blind": [2, 7, 9, 16, 17, 18]}


def ask(client, docs, parts, question, enabled, *, diagnostic=False):
    current = client.get("documents").raise_for_status().json()
    require(sorted(current, key=lambda d: d["id"]) == sorted(docs, key=lambda d: d["id"]), "library_changed")
    # 对照组保持原客户端请求结构，两个版本都走页面使用的问答路由。
    body = dict(question=question["question"], previous_question=question.get("previous_question", ""),
                top_k=3, method="hybrid", generate=True)
    if enabled:
        body.update(hierarchy=True, rewrite_llm=True, rerank=True)
    if diagnostic:
        # 只复查曾触发回退的改写，避免再次调用精排和答案模型。
        body.update(generate=False, rerank=False)
    start = perf_counter()
    response = client.post("ask", json=body).raise_for_status()
    events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
    first, last = events[0], events[-1]
    require(first["type"] == "retrieval" and last["type"] == "done", "stream_failed")
    # 保留回退样本供排查。末尾单独判失败，避免因一条告警丢掉前面的实测记录。
    require(first["trace"]["vector_store"] == "qdrant", "vector_fallback")
    if diagnostic:
        ids = source_ids(first, parts)
        require(last["mode"] in ("refused","offline") and first["trace"]["rerank_status"] == "off",
                "unexpected_generation")
        return dict(ids=ids, warning=last["warning"], trace=first["trace"])
    answer = "".join(event["text"] for event in events[1:-1])
    require(answer.strip() and not re.search(r"sk-[a-zA-Z0-9]{12,}", answer), "check_output")
    ids = source_ids(first, parts)
    require(len(ids) <= 3, "too_many_sources")
    references = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    require(all(1 <= n <= len(ids) for n in references), "citation_out_of_range")
    return dict(answer=answer, mode=last["mode"], ids=ids, citations=references, warning=last["warning"],
                trace=first["trace"], http_ms=round((perf_counter()-start)*1000, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", required=True, action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--review-fallbacks", action="store_true", help="只重测五道曾经回退的改写")
    args = parser.parse_args()
    rows = []
    report = dict(utc=datetime.now(timezone.utc).isoformat(), rows=rows)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api/", timeout=90, trust_env=False) as client:
        docs, parts = verify(client)
        sample = {"holdout": [9, 15], "fresh": [4, 16, 20]} if args.review_fallbacks else SAMPLE
        for group, numbers in sample.items():
            name = group + ".json"
            raw = (ROOT / "evaluation" / name).read_text("utf8")
            # cases 和 holdout 已由 verify 连同知识库一起校验。
            require(group in ("cases", "holdout") or hashlib.sha256(raw.encode()).hexdigest() == FROZEN[name],
                    "fixture_changed")
            cases = json.loads(raw)
            for n in numbers:
                question = cases[n-1]
                row = dict(case=f"{group}-{n}", question=question["question"],
                           previous_question=question.get("previous_question", ""))
                print(row["case"], file=sys.stderr, flush=True)
                if args.review_fallbacks:
                    row.update(ask(client, docs, parts, question, True, diagnostic=True))
                    rows.append(row)
                    continue
                row["baseline"] = ask(client, docs, parts, question, False)
                row["enhanced"] = ask(client, docs, parts, question, True)
                rows.append(row)
    if args.review_fallbacks:
        report["purpose"] = "rewrite-only"
        print(json.dumps(report, allow_nan=False, ensure_ascii=True))
        return
    report["degraded"] = [r["case"] + "/" + stage for r in rows for stage in ("baseline","enhanced")
                          if r[stage]["warning"] or r[stage]["mode"] not in ("refused", "cloud")]
    print(json.dumps(report, allow_nan=False, ensure_ascii=True))
    if report["degraded"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
