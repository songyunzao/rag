"""用同一套设置比较重构前后的问答。只读本机固定教学库，--live 会产生云模型调用。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from threading import local

import httpx

from scripts.benchmark_stack import FIXTURE_HASH, require, verify
from scripts.phase3_live import OPTIONS, questions, request
from scripts.phase3_metrics import summarize

# 普通流式回答额外抽取 8 题，与 43 题核验结果分开统计。
PLAIN = (1, 2, 17, 18, 10, 12, 22, 24)


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def write(path, report):
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


def run():
    # 在原评分脚本读取响应前只提取事件数和 Prompt 摘要，避免另发一次问答。
    observed = local()

    def capture(response):
        if response.request.url.path == "/api/ask" and response.is_success:
            response.read()
            events = [json.loads(s[5:]) for s in response.iter_lines() if s.startswith("data:")]
            require(len(events) >= 3 and all(e["type"] == "delta" for e in events[1:-1]), "bad_stream")
            observed.summary = dict(deltas=len(events)-2,
                                    prompt_sha256=sha256(events[0]["prompt"].encode()).hexdigest())

    with httpx.Client(base_url="http://127.0.0.1:8765/api/", timeout=110, trust_env=False,
                      event_hooks={"response": [capture]}) as client:
        docs, parts = verify(client)
        status = client.get("status").raise_for_status().json()
        require(status["guard_available"] and status["rerank_available"], "wrong_config")
        rows = [*questions(parts, False), *questions(parts, True)]
        require(len(rows) == 43, "incomplete_suite")

        def ask(spec):
            row, guard = spec
            try:
                # 两轮都在计时前预热问题向量，精排仍逐次外呼。预热只送问题，不送评分标签。
                warm = {k: row[k] for k in ("question", "previous_question")}
                client.post("compare", json=dict(warm, top_k=3, generate=False)).raise_for_status()
                observed.summary = None
                result = request(client, docs, parts, row, guard)
                require(observed.summary and (not guard or observed.summary["deltas"] == 1), "event_contract")
                result.update(observed.summary)
            except Exception as exc:
                # 失败保留在分母中。不要将供应商异常响应和请求信息输出到报告。
                result = {"error": type(exc).__name__}
            return dict(row, result=result)

        report = dict(utc=datetime.now(timezone.utc).isoformat(),
                      meta=dict(fixture=FIXTURE_HASH, model=status["model"], embedding=status["embedding"],
                                options=OPTIONS, cache_rerank=False, workers=2))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for key, items in (("guarded", rows), ("plain", [rows[n-1] for n in PLAIN])):
                batch = report[key] = []
                for sample in pool.map(ask, [(row, key == "guarded") for row in items]):
                    batch.append(sample)
                    if len(batch) % 10 == 0 or len(batch) == len(items):
                        print(key, len(batch), "/", len(items), flush=True)
                print(key, "errors", [r["case"] for r in batch if "error" in r["result"]])
        verify(client)
        return report


def compare(before, after):
    require(before["meta"] == after["meta"], "different_config")
    report = {}
    for key in ("guarded", "plain"):
        rows = []
        for a, b in zip(before[key], after[key], strict=True):
            labels = {k: v for k, v in a.items() if k != "result"}
            require(labels == {k: v for k, v in b.items() if k != "result"}, "changed_labels")
            rows.append(dict(labels, baseline=a["result"], enhanced=b["result"]))
        stats = report[key] = summarize({"rows": rows})
        stats["changed_prompts"] = [r["case"] for r in rows if not any("error" in r[k] for k in
            ("baseline", "enhanced")) and r["baseline"]["prompt_sha256"] != r["enhanced"]["prompt_sha256"]]
        for version in ("baseline", "enhanced"):
            stats[version]["warm"] = sum(r[version].get("trace", {}).get("query_cache") == "hit" for r in rows)
            stats[version]["multi_delta"] = sum(r[version].get("deltas", 0) > 1 for r in rows)
    return report


def retrieval(before, after):
    for field in ("fixtures", "embedding", "rewrite", "rerank"):
        require(before[field] == after[field], "retrieval_config_changed")
    pairs = list(zip(before["rows"], after["rows"], strict=True))
    require(len(pairs) == 121 and all((a["case"], a["gold"]) == (b["case"], b["gold"])
                                     for a, b in pairs), "retrieval_cases_changed")
    return {stage: [a["case"] for a, b in pairs if a.get(stage) != b.get(stage)
                    or "error" in a or "error" in b]
            for stage in ("baseline", "split", "rules", "rewrite", "rerank")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--live", action="store_true")
    command.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--retrieval", nargs=2, type=Path, metavar=("OLD_RANK", "NEW_RANK"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "output_exists")
    require(not args.live or not args.retrieval, "retrieval_needs_compare")
    data = run() if args.live else compare(*map(read, args.compare))
    if args.retrieval:
        data["different_top5"] = retrieval(*map(read, args.retrieval))
    write(args.out, data)
    if args.live and any("error" in r["result"] for key in ("guarded", "plain") for r in data[key]):
        raise SystemExit(1)
