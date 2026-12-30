"""回放冻结的 Top-5，试验补充证据。只改变试验输出，不改变用户端默认检索。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re

import httpx

from edumind.config import Settings
from edumind.retrieval import rank, rewrite
from edumind.service import Cloud, messages_for
from scripts.benchmark_stack import ROOT, FIXTURE_HASH, require, verify
from scripts.ranking_trial import FRESH_HASH, score


def supplement(question, previous, parts, original):
    # 同一轮有多个完整问题时，各找一条证据，避免第一句的“手机”限制第二句客服规则。
    segments = [s.strip() for s in re.split(r"[?？]", question) if len(s.strip()) >= 6]
    probes = segments[:3] if len(segments) > 1 else []
    if previous and rewrite(question, previous) != question and len(question) >= 12:
        # 比较独立的长追问保留原问法作为补充，短句如“那半年呢”仍以改写为准。
        probes.append(question)
    stamp = re.search(r"几分几秒|第几秒|哪个时间点|从第几分钟", question)
    if stamp:
        # 字幕开始时间在 location，不能要求正文必须出现“秒”字。
        probes.append(question[:stamp.start()])
    if not original and not stamp:
        return original
    chunks = list(parts.values())
    if stamp:
        chunks = [c for c in chunks if c["name"].lower().endswith(".srt")]
    extra = []
    for q in probes:
        for hit in rank(q, chunks, "bm25", 1):
            if hit["id"] not in original:
                extra.append(hit["id"])
    return list(dict.fromkeys(original[:1] + extra + original[1:]))[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="额外生成并记录三道漏召题的云端回答")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    folder = ROOT / "docs" / "evidence"

    def load(name):
        return json.loads((folder / name).read_text("utf8"))

    old, trial = load("index-parity.json"), load("ranking-trial.json")
    raw = (ROOT / "evaluation/fresh.json").read_text("utf8")
    require(hashlib.sha256(raw.encode()).hexdigest() == trial["sha256"] == FRESH_HASH, "sample_changed")
    require(old["fixture_sha256"] == FIXTURE_HASH, "fixture_changed")
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api/", trust_env=False) as api:
        docs, parts = verify(api)
    parts = {p:parts[p] for doc in docs for p in parts if parts[p]["document_id"] == doc["id"]}
    cloud = Cloud(Settings.read()) if args.live else None
    result = dict(utc=datetime.now(timezone.utc).isoformat(), live=args.live)
    for group in ("cases", "holdout", "fresh"):
        cases = json.loads((ROOT / "evaluation" / f"{group}.json").read_text("utf8"))
        records = []
        for number, case in enumerate(cases, 1):
            if group == "fresh":
                baseline = next(d for d in trial["rows"] if d["number"] == number)["hybrid"]
            else:
                baseline = next(d for d in old["rows"] if d["case"] == f"{group}-{number}")["ranked"]["hybrid"]
            expected = {key for key,part in parts.items() if any(s in part["text"] for s in case["expected"])}
            q, prev = case["question"], case.get("previous_question", "")
            probe = supplement(q, prev, parts, baseline)
            record = dict(number=number, expected=sorted(expected), baseline=baseline, probe=probe)
            if cloud and group == "fresh" and number in (6, 7, 10):
                # 使用当前项目相同的系统提示词。只提供验证过的原文，不把测试标注发给模型。
                messages = messages_for(rewrite(q, prev), [parts[key] for key in probe])
                record["answer"] = "".join(cloud.generate(messages))
                require(bool(record["answer"]), "empty_reply")
            records.append(record)
        result[group] = dict(baseline=score(records, "baseline"), probe=score(records, "probe"),
                             changed=[r for r in records if r["baseline"] != r["probe"]])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
