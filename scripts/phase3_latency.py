"""同一服务、同一问题串行交替顺序，分别计时。只用已核验的自编数据。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

import httpx

from scripts.benchmark_stack import require, verify
from scripts.phase3_live import questions, request


def run(port):
    rows = []
    with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/", timeout=100, trust_env=False) as client:
        docs, parts = verify(client)
        require(client.get("status").json().get("guard_available"), "guard_not_available")
        frozen = list(questions(parts, False))
        # 每类选两道，第二道反转先后次序。关键结果取完整响应耗时，不是首字时间。
        for i, number in enumerate((1, 2, 17, 18, 10, 12, 22, 24)):
            case = frozen[number-1]
            # 仅预热问题向量。关闭改写、精排和生成，预热耗时不参与计分。
            body = {k: case[k] for k in ("question","previous_question")}
            client.post("compare", json=dict(body, top_k=3, generate=False)).raise_for_status()
            order = ("baseline", "enhanced") if i % 2 == 0 else ("enhanced", "baseline")
            row = dict(case=case["case"], intent=case["intent"], order=order)
            for stage in order:
                response = request(client, docs, parts, case, stage == "enhanced")
                row[stage] = {k:response[k] for k in ("mode","warning","http_ms","trace")}
                row[stage]["answer_calls"] = response["quality"].get("calls", int(response["mode"] == "cloud"))
            rows.append(row)
            print(row["case"], row["baseline"]["http_ms"], row["enhanced"]["http_ms"], flush=True)
    valid = all(x[s]["trace"]["query_cache"] == "hit" and not x[s]["warning"]
                and x[s]["mode"] in ("partial", "cloud", "refused", "clarify")
                for x in rows for s in ("baseline","enhanced"))
    groups = {"answerable": ("partial", "answer"), "other": ("refuse", "clarify")}
    stats = {g:{s:median(x[s]["http_ms"] for x in rows if x["intent"] in intents)
                for s in ("baseline", "enhanced")} for g,intents in groups.items()}
    return dict(utc=datetime.now(timezone.utc).isoformat(), warm_without_warning=valid,
                median_ms=stats, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", required=True, action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "use_new_output_filename")
    result = run(args.port)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
    print(result["median_ms"])
    raise SystemExit(int(not result["warm_without_warning"]))
