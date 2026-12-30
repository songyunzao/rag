"""实验专用重排。冻结规则后再测新问题，不参与产品问答。"""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from statistics import mean

import httpx

from scripts.benchmark_stack import ROOT, post, require, source_ids, trace, verify

FRESH_HASH = "aa3791e7e5c70faeff3626d3875b33601d7e2d2812aa0e8288456ab7e1a6b2e8"


def candidate(q, vector, hybrid):
    # 输入就是原混合前五。显式数字和商品码保留词面信息，普通口语尝试优先采用语义首位。
    if re.search(r"[0-9]", q) or not vector or vector[0] not in hybrid:
        return hybrid
    return [vector[0], *(key for key in hybrid if key != vector[0])]


def score(rows, name):
    yes = [r for r in rows if r["expected"]]
    no = [r for r in rows if not r["expected"]]
    return dict(hit1=sum(bool(r[name] and r[name][0] in r["expected"]) for r in yes),
                recall5=mean(len(set(r["expected"]).intersection(r[name])) / len(r["expected"]) for r in yes),
                full5=sum(set(r["expected"]) <= set(r[name]) for r in yes),
                refused=sum(not r[name] for r in no))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    raw = (ROOT / "evaluation/fresh.json").read_text(encoding="utf8")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    require(digest == FRESH_HASH, "trial_changed")
    cases = json.loads(raw)
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:8765/api/", trust_env=False, timeout=90) as api:
        docs, parts = verify(api)
        for number, case in enumerate(cases, 1):
            gold = set()
            for phrase in case["expected"]:
                ids = [i for i,p in parts.items() if phrase in p["text"]]
                require(len(ids) == 1, "bad_label")
                gold.update(ids)
            response, _ = post(api, docs, "compare", {"previous_question": "", **case})
            methods = response.json()
            trace(methods["hybrid"])
            results = {method: source_ids(methods[method], parts) for method in ("vector", "hybrid", "bm25")}
            q = methods["hybrid"]["query"]
            new = candidate(q, results["vector"], results["hybrid"])
            rows.append(dict(number=number, expected=sorted(gold), **results, candidate=new))
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), sha256=digest,
                          answerable=sum(bool(r["expected"]) for r in rows), total=len(rows),
                          scores={m:score(rows,m) for m in ("bm25","vector","hybrid","candidate")},
                          rows=rows)))


if __name__ == "__main__":
    main()
