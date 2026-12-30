"""只在自编样例的隔离实例执行。真实调用会消耗模型额度，生成的报告不含浏览器凭据。"""
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
import json
import re
from uuid import uuid4

LIGHT = dict(method="bm25", generate=False, rerank=False)
SID = "/api/memory/sessions/"
ITEMS = "/api/memory/items"
PREFERENCE = "我喜欢通过生活中的例子学习数学"
STYLE = "我希望回答先给结论"
ROOT = Path(__file__).resolve().parents[1]


def check_examples(client):
    # 真实模型会收到原文。核对本地样例和远端实际片段，不能只凭文档数量判断。
    from edumind.parsing import parse

    files = list((ROOT / "knowledge").glob("*"))
    digest = sha256()
    paths = files + [ROOT / "evaluation" / name for name in ("cases.json", "holdout.json")]
    for f in sorted(paths, key=lambda p: p.name):
        digest.update((f.name + "\0" + f.read_text("utf-8") + "\0").encode())
    if digest.hexdigest() != "c827de7c3dd2e062ce5d794a36aa24a4f52f16acccbfccc8d2723d6ad31c6e5f":
        raise ValueError("样例已变化，请先人工核对评测题和课程资料。")
    docs = client.get("/api/documents").raise_for_status().json()
    by_name = {d["name"]: d for d in docs}
    if len(docs) != len(files) or set(by_name) != {p.name for p in files}:
        raise ValueError("仅允许使用独立样例库。")
    for f in files:
        doc = by_name[f.name]
        parts = client.get("/api/documents/" + doc["id"]).raise_for_status().json()["chunks"]
        fields = ("title", "text", "location")
        expected = parse(f.name, f.read_bytes())
        if (doc["access"] != "public" or not doc["active"] or len(parts) != len(expected)
                or any(a[k] != b[k] for a, b in zip(parts, expected) for k in fields)):
            raise ValueError("测试库片段与自编样例不符，已停止。")


def uid():
    return str(uuid4())


def ask(client, sid, question, **options):
    payload = dict(question=question, method="hybrid", hierarchy=True, rerank=True,
                   top_k=3, cache_rerank=True)
    if sid:
        payload.update(session_id=sid, request_id=uid())
    response = client.post("/api/ask", json={**payload, **options})
    response.raise_for_status()
    events = [json.loads(x[6:]) for x in response.text.splitlines() if x.startswith("data: ")]
    first, done = events[0], events[-1]
    assert done["type"] == "done", done.get("message")
    trace = first["trace"]
    answer = "".join(e["text"] for e in events if e["type"] == "delta")
    return dict(question=question, query=first["query"], answer=answer, mode=done["mode"],
                ms=done["elapsed_ms"], memory=done.get("memory"), warning=done.get("warning"),
                sources=[r["title"] for r in first["sources"]],
                trace={k: trace[k] for k in ("vector_store", "rerank_status", "rerank_calls",
                                              "query_cache") if k in trace}), first["prompt"]


def compare(a):
    # 前两轮使用原文模式，第三轮两个版本都开同样的模型和混合检索。
    rows = []
    for subject, prices in [("数学", (360, 210)), ("科学", (320, 190))]:
        for reverse in (False, True):
            sid = uid()
            plans = ["年卡", "半年卡"][::(-1 if reverse else 1)]
            first, second = [subject + plan + "多少钱？" for plan in plans]
            last = "这两张卡的价格有什么区别？"
            for question in (first, second):
                turn, _ = ask(a, sid, question, **LIGHT)
                assert turn["mode"] == "offline"
            before, _ = ask(a, None, last, previous_question=second)
            after, prompt = ask(a, sid, last, previous_question=second)
            for result in (before, after):
                result["both_prices"] = all(re.search(rf"(?<!\d){p}(?!\d)", result["answer"])
                                            is not None for p in prices)
            rows.append(dict(history=[first, second], prices=prices, before=before, after=after,
                             both_turns_in_prompt=first in prompt and second in prompt))
            print(first, second, before["both_prices"], after["both_prices"], flush=True)
    return rows


def rollup(a):
    # 不改阈值，不直接写 Redis。反复用项目评测题走问答接口，将真实摘录累积到默认阈值附近。
    cases = json.loads((ROOT / "evaluation/cases.json").read_text("utf-8"))
    questions = [c["question"] for c in cases if "previous_question" not in c]
    sid = uid()
    initial, _ = ask(a, sid, PREFERENCE + "。数学年卡多少钱？", **LIGHT)
    assert initial["memory"]["recent_turns"] == 1
    count, current, rounds = 1, initial, []
    for stage in range(2):
        for i in range(300):
            if current["memory"]["tokens"] >= 12000:
                break
            candidate, _ = ask(a, sid, questions[i % len(questions)], **LIGHT)
            if candidate["mode"] == "offline":
                current = candidate
                count += 1
        pre = a.get(SID + sid).raise_for_status().json()
        assert pre["tokens"] >= 12000
        print("before", stage, pre["tokens"], len(pre["turns"]), flush=True)
        # 摘录模式不付费。恢复模型回答后，第一轮完整回答结束触发压缩。
        current, _ = ask(a, sid, "数学年卡多少钱？")
        count += 1
        post = a.get(SID + sid).raise_for_status().json()
        turns = post["turns"]
        next_turn, prompt = ask(a, sid, "那半年呢？", **LIGHT)
        print("after", stage, current["memory"], next_turn["query"], flush=True)
        rounds.append(dict(total_saved=count, tokens_before=pre["tokens"], tokens_after=post["tokens"],
                           turns_before=len(pre["turns"]), turns_after=len(turns),
                           summary=post["summary"], trigger=current,
                           full_turns_preserved=(len(turns) > 1 and
                               pre["turns"][-(len(turns)-1):] == turns[:-1]),
                           summary_in_prompt=bool(post["summary"]) and post["summary"] in prompt,
                           followup=next_turn["query"]))
        if not current["memory"]["summarized"]:
            break
        current = next_turn
        count += 1
    return sid, rounds


def run(a, b, environment, file):
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), environment=environment)
    check_examples(a)
    for client in [a, b]:
        status = client.get("/api/status").raise_for_status().json()
        assert status["memory_available"] and status["long_memory_available"] and status["mode"] == "cloud"
        assert status["documents"] == 15 and status["chunks"] == 56
        assert not client.get(ITEMS).raise_for_status().json()
    report["status"] = status
    file.parent.mkdir(parents=True, exist_ok=True)

    def save():
        file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report["comparison"] = compare(a)
    save()
    sid, report["compression"] = rollup(a)
    save()
    rows = a.get(ITEMS).raise_for_status().json()
    report["auto_extracted"] = [r["content"] for r in rows]
    style, _ = ask(a, uid(), "请记住，" + STYLE + "。")
    print("explicit", style["answer"], flush=True)
    data = a.get(ITEMS).raise_for_status().json()
    report["saved"] = [r["content"] for r in data]
    save()
    result, prompt = ask(a, uid(), "数学半年卡多少钱？")
    report["new_session"] = dict(result=result, preference=PREFERENCE in prompt, style=STYLE in prompt)
    foreign, other = ask(b, sid, "数学半年卡多少钱？")
    report["separate_browser"] = dict(result=foreign, preference=PREFERENCE in other,
                                      style=STYLE in other, items=len(b.get(ITEMS).json()))
    report["separate_browser"]["turns_same_sid"] = len(b.get(SID+sid).raise_for_status().json()["turns"])
    assert data
    report["separate_browser"]["delete_foreign"] = b.delete(ITEMS + "/" + data[0]["id"]).status_code
    report["still_present"] = len(a.get(ITEMS).raise_for_status().json())
    save()
    for item in data:
        a.delete(ITEMS + "/" + item["id"]).raise_for_status()
    check, prompt = ask(a, uid(), "数学半年卡多少钱？")
    report["after_delete"] = dict(result=check, preference=PREFERENCE in prompt, style=STYLE in prompt,
                                 items=len(a.get(ITEMS).raise_for_status().json()))
    save()
    print("report", file.name, flush=True)


if __name__ == "__main__":
    import argparse
    import sys
    import httpx

    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description="仅用于独立的 EduMind 测试服务，会实际调用模型。")
    parser.add_argument("--isolated-port", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists() or args.report.suffix != ".json":
        parser.error("请指定新的 .json 文件。")
    base = f"http://127.0.0.1:{args.isolated_port}"
    with httpx.Client(base_url=base, timeout=120, trust_env=False) as a, \
            httpx.Client(base_url=base, timeout=120, trust_env=False) as b:
        run(a, b, "独立本地 HTTP 测试服务", args.report)
