"""在独立的 EduMind Docker 实例内用 python -m scripts.benchmark_stack --live 实测。

只测随项目发布的练习资料。会产生真实云服务调用，运行时不要并发编辑知识库。
不清空缓存，不改文档。每轮对比只测一次完整 HTTP 耗时，三种方法共享同一请求。
"""
import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import httpx

from edumind.parsing import parse

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bm25", "vector", "hybrid")
# 使用从 1 开始的题号。挑战集已用于调试，这些分数只能用来检查回归。
SAMPLE = {"cases": (1, 9, 11, 21, 23, 44), "holdout": (2, 7, 10, 17)}
FIXTURE_HASH = "c827de7c3dd2e062ce5d794a36aa24a4f52f16acccbfccc8d2723d6ad31c6e5f"


def require(condition, reason):
    # 不用 assert，避免 Python 优化模式跳过资料和凭据边界检查。
    if not condition:
        raise ValueError(reason)


def verify(client):
    files = [*ROOT.glob("knowledge/*.md"), *ROOT.glob("knowledge/*.srt")]
    fixtures = files + [ROOT / f"evaluation/{name}.json" for name in SAMPLE]
    # 固定原始资料和题库，统一 CRLF/LF。修改测试样本时需要重新人工审核。
    digest = hashlib.sha256()
    for path in sorted(fixtures, key=lambda p: p.name):
        digest.update(path.name.encode() + b"\0" + path.read_text("utf8").encode() + b"\0")
    require(digest.hexdigest() == FIXTURE_HASH, "fixture_changed")
    status = client.get("status").raise_for_status().json()
    require(status["admin"] and status["documents"] == 15 and status["chunks"] == 56, "library_scope")
    require(status["document_store"] == "mysql", "not_stack")
    require(status["mode"] == "cloud" and status["cloud_embedding"]
            and status["model"].startswith("deepseek-"), "providers_not_enabled")
    docs = client.get("documents").raise_for_status().json()
    require(len(docs) == len(files) == 15, "extra_or_missing_files")
    by_name = {d["name"]: d for d in docs}
    parts = {}
    for path in files:
        doc = by_name[path.name]
        key = hashlib.sha256(path.name.casefold().encode()).hexdigest()[:24]
        require(doc["id"] == key and doc["access"] == "public" and doc["active"]
                and doc["version"] == 1, "unexpected_metadata")
        actual = client.get(f"documents/{key}").raise_for_status().json()
        expected = parse(path.name, path.read_bytes())
        require(actual["document"] == doc and len(actual["chunks"]) == len(expected), "document_changed")
        for i, part in enumerate(expected, 1):
            pid = f"{key}-1-{i}"
            parts[pid] = dict(part, id=pid, document_id=key, name=path.name, version=1)
            require(actual["chunks"][i-1] == parts[pid], "source_changed")
    require(len(parts) == 56, "chunk_count")
    return docs, parts


def sample(parts):
    for group, numbers in SAMPLE.items():
        cases = json.loads((ROOT / f"evaluation/{group}.json").read_text("utf8"))
        for number in numbers:
            case = cases[number - 1]
            expected = set()
            for phrase in case["expected"]:
                matches = [key for key, part in parts.items() if phrase in part["text"]]
                require(len(matches) == 1, "ambiguous_label")
                expected.update(matches)
            yield f"{group}-{number}", dict(question=case["question"],
                previous_question=case.get("previous_question", ""), expected_ids=sorted(expected))


def post(client, docs, route, case):
    # 管理端在运行期间增加或更新资料就停止下一次调用。检查耗时不算入问答延迟。
    current = client.get("documents").raise_for_status().json()
    require(sorted(current, key=lambda d: d["id"]) == sorted(docs, key=lambda d: d["id"]), "library_changed")
    payload = {k: case[k] for k in ("question", "previous_question")}
    start = time.perf_counter()
    response = client.post(route, json={**payload, "top_k": 5, "method": "hybrid"}).raise_for_status()
    return response, round((time.perf_counter() - start) * 1000, 2)


def trace(item):
    # 只输出白名单字段，不把模型原始响应、凭据或 Prompt 写入报告。
    info = item["trace"]
    require(not item["warning"] and info["vector_store"] == "qdrant", "vector_fallback")
    require(info["query_cache"] in {"hit", "miss"}, "cache_unavailable")
    return {k: info[k] for k in ("query_cache", "vector_store", "indexed_points")}


def source_ids(item, parts):
    ids = []
    for row in item["sources"]:
        key = row["id"]
        require(key in parts and key not in ids and all(row[k] == v for k, v in parts[key].items()),
                "unexpected_source")
        ids.append(key)
    require(len(ids) <= 5, "top_k_overflow")
    return ids


def compare(client, docs, parts, cases, order):
    rows = []
    for key in order:
        response, ms = post(client, docs, "compare", cases[key])
        data = response.json()
        info = trace(data["hybrid"])
        require(trace(data["vector"]) == info, "inconsistent_trace")
        expected = set(cases[key]["expected_ids"])
        row = dict(case=key, http_ms=ms, **info)
        for method in METHODS:
            ids = source_ids(data[method], parts)
            row[method] = dict(ids=ids, refused=not ids,
                               hit_at_1=bool(ids and ids[0] in expected) if expected else None,
                               recall_at_5=len(expected.intersection(ids))/len(expected) if expected else None)
        rows.append(row)
    scores = {}
    for method in METHODS:
        yes = [r[method] for r in rows if r[method]["hit_at_1"] is not None]
        no = [r[method] for r in rows if r[method]["hit_at_1"] is None]
        scores[method] = dict(answerable=len(yes), unanswerable=len(no),
                             hit_at_1=mean(x["hit_at_1"] for x in yes),
                             recall_at_5=mean(x["recall_at_5"] for x in yes),
                             correct_refusals=sum(x["refused"] for x in no))
    return dict(median_http_ms=round(median(r["http_ms"] for r in rows), 2),
                query_cache=Counter(r["query_cache"] for r in rows), scores=scores, rows=rows)


def ask(client, docs, parts, cases, key):
    response, ms = post(client, docs, "ask", cases[key])
    events = [json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")]
    first, done = events[0], events[-1]
    require(first["type"] == "retrieval" and done["type"] == "done" and not done["warning"]
            and all(e["type"] == "delta" for e in events[1:-1]), "stream_failed")
    ids = source_ids(first, parts)
    text = "".join(e["text"] for e in events[1:-1])
    refs = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    require(all(1 <= n <= len(ids) for n in refs), "citation_out_of_range")
    cited = {ids[n-1] for n in refs}
    expected = set(cases[key]["expected_ids"])
    if expected:
        # 只校验合计金额和两门课的证据覆盖，不能由此推断全文回答正确率。
        require(done["mode"] == "cloud" and expected <= cited
                and re.search(r"(?<!\d)680(?!\d)|六百八十", text), "annual_total_or_citations")
    else:
        require(done["mode"] == "refused" and not ids and "没有足够的依据" in text, "refusal_failed")
    return dict(case=key, mode=done["mode"], http_ms=ms, cited_ids=sorted(cited),
                total_680_verified=True if expected else None, **trace(first))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="确认使用内置题发起真实云服务调用")
    parser.parse_args()
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), fixture_sha256=FIXTURE_HASH, ok=False)
    try:
        with httpx.Client(base_url="http://127.0.0.1:8765/api/", timeout=120, trust_env=False) as client:
            docs, parts = verify(client)
            cases = report["cases"] = dict(sample(parts))
            report["first"] = compare(client, docs, parts, cases, cases)
            report["repeat"] = compare(client, docs, parts, cases, reversed(cases))
            report["ask"] = [ask(client, docs, parts, cases, key) for key in ("holdout-2", "cases-44")]
            report["ok"] = True
    except Exception as exc:
        # 保留已完成轮次的真实测量，但中断时明确返回失败。禁止透出异常原文。
        report["error"] = type(exc).__name__
        if type(exc) is ValueError and re.fullmatch("[a-z0-9_]{1,50}", str(exc)):
            report["check"] = str(exc)
    sys.stdout.buffer.write((json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n").encode())
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
