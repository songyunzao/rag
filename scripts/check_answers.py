"""查看追加题中的证据缺口是否导致错误回答。仅允许已校验的随项目发布的样例。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re

import httpx

from scripts.benchmark_stack import ROOT, verify, require, post, source_ids, trace
from scripts.ranking_trial import FRESH_HASH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    raw = (ROOT / "evaluation/fresh.json").read_text("utf8")
    require(hashlib.sha256(raw.encode()).hexdigest() == FRESH_HASH, "fixture_changed")
    cases = json.loads(raw)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "sha256": FRESH_HASH, "rows":[]}
    with httpx.Client(base_url="http://127.0.0.1:8765/api/", timeout=90, trust_env=False) as client:
        docs, parts = verify(client)
        for n in (6, 7, 10, 17, 18, 19, 20):
            response, ms = post(client, docs, "ask", {"previous_question":"", **cases[n-1]})
            stream = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
            first, last = stream[0], stream[-1]
            require(first["type"] == "retrieval" and last["type"] == "done" and
                    last["mode"] in ("refused","cloud") and not last["warning"], "stream_failed")
            ids = source_ids(first, parts)
            text = "".join(event["text"] for event in stream[1:-1])
            require(not re.search(r"sk-[a-zA-Z0-9]{12,}", text), "check_output")
            refs = [int(num) for num in re.findall(r"\[(\d+)\]", text)]
            report["rows"].append(dict(number=n, http_ms=ms, mode=last["mode"], evidence=ids,
                                       valid_numbering=all(1<=i<=len(ids) for i in refs) if refs else None,
                                       answer=text, **trace(first)))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
