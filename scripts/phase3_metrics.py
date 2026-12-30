"""离线比较两份问答。只读本地受信评测集，正则结果供定位问题，不能等同于事实忠实度。"""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

STAGES = ("baseline", "enhanced")
ANSWERABLE = ("answer", "partial")
# 只根据用户看到的正文识别拒答和追问，两版共用同一规则。缺少具体属性也算承认资料不足。
_GAP = re.compile(
    r"(?:无法|不能|难以|无从|不足以|不便)(?:从[^。！？]{0,15})?(?:回答|确定|确认|判断|查询|查到|推断|得出|计算|提供|核实|给出|说明|推算|获知|直接)"
    r"|(?:没有|未|不曾|并无|没)(?:直接|具体|明确|提及或|给出过)?(?:给出|提到|提及|提供|说明|包含相关|写明|标注|列出|公布|记录|找到|查到|涉及|明确|标明|约定|规定|交代)"
    r"|(?:缺少|缺乏|暂无|没有足够|没有相关|证据不足|依据不足|资料不足|信息不足|无相关|无依据|不详|不清楚|不知道|未涵盖)"
)
_CLARIFY = re.compile(
    r"请(?:问|先|再|您|你|进一步)?(?:补充|提供|明确|说明|告诉|确认|指定|选择|问|指出)"
    r"|(?:能否|可以|需要)(?:先|再)?(?:补充|提供|明确|说明|告诉|确认|指定|选择)"
    r"|(?:哪一?|什么)(?:个|种|门|张|一|类)?(?:卡|课|科目|学科|商品|编号|设备|年级|版本|套餐|资料|问题|内容|方面)"
    r"|(?:你|您|想问|指的是|请问)[^。！？]{0,35}还是"
)
_CITE = re.compile(r"\[([0-9]+)\]")


def _ratio(hit, total):
    return dict(hit=hit, total=total, rate=round(hit / total, 5) if total else None)


def _strings(values):
    return isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)


def _check_labels(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("没有评测样本")
    seen = set()
    for row in rows:
        key = row.get("case")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"题号缺失或重复 {key}")
        seen.add(key)
        if (row.get("intent") not in (*ANSWERABLE, "refuse", "clarify")
                or not row.get("question") or not row.get("rubric")
                or not all(_strings(row.get(k)) for k in ("gold", "must", "forbidden"))
                or (row["intent"] in ANSWERABLE and not (row["gold"] and row["must"]))):
            raise ValueError(f"题目标注不完整 {key}")
        for pattern in row["must"] + row["forbidden"]:
            try:
                expression = re.compile(pattern, re.I)
            except re.error as exc:
                raise ValueError(f"{key} 正则无效") from exc
            if expression.search(""):
                raise ValueError(f"{key} 的正则可匹配空串")


def _score(row, stage):
    item = row.get(stage)
    reasons = []
    result = dict(case=row["case"], intent=row["intent"], reasons=reasons, passed=False, failed=True)
    if not isinstance(item, dict) or item.get("error"):
        reasons.append("缺失响应或请求失败")
        return result
    answer, ids, ms = item.get("answer"), item.get("ids"), item.get("http_ms")
    if (not isinstance(answer, str) or not answer.strip() or not _strings(ids)
            or len(set(ids)) != len(ids) or type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0
            or item.get("mode") not in ("cloud", "partial", "clarify", "refused")
            or not isinstance(item.get("warning"), str)):
        reasons.append("未正常完成生成或记录不完整")
        return result

    # 编号解释与网页一致。先去掉引用再看数字事实，避免把 [1] 当作答案里的数量。
    refs = _CITE.findall(answer)
    numbers = [int(n) for n in refs if len(n) <= 12 and 1 <= int(n) <= len(ids)]
    cited = {ids[i - 1] for i in numbers}
    text = _CITE.sub("", answer).replace("**", "").strip()
    missing = [term for term in row["must"] if not re.search(term, text, re.I)]
    banned = [term for term in row["forbidden"] if re.search(term, text, re.I)]
    fact_count = len(row["must"])
    gap = bool(_GAP.search(text))
    # 旧版无命中时会附加泛化的补资料提示，不能将此视为准确的消歧追问。
    clarify = bool(_CLARIFY.search(text)) and "请补充课程名、商品编号或相关资料" not in text
    gold = set(row["gold"])
    if banned:
        reasons.append("命中禁止断言")
    if missing:
        reasons.append("缺少必答事实")
    if len(numbers) < len(refs):
        reasons.append("引用编号越界")
    if row["intent"] in ANSWERABLE:
        if not gold.issubset(ids):
            reasons.append("标准证据未找齐")
        if not gold.issubset(cited):
            reasons.append("引用未覆盖标准证据")
    if row["intent"] in ("refuse", "partial") and not gap:
        reasons.append("未识别到依据不足提示")
    if row["intent"] == "clarify" and not clarify:
        reasons.append("未识别到具体澄清问题")
    result.update(failed=False, passed=not reasons, warning=bool(item["warning"]), http_ms=ms,
                  expected=fact_count, hit=fact_count - len(missing), missing=missing, forbidden=banned,
                  gap=gap, clarification=clarify, false_refusal=gap and len(missing) == fact_count,
                  citations=len(refs), valid=len(numbers), cited=len(cited & gold),
                  relevant=len(gold & set(ids)), returned=len(ids), gold=len(gold))
    return result


def _facts(rows):
    n = len(rows)
    return dict(count=n,
                facts=_ratio(sum(x["hit"] for x in rows), sum(x["expected"] for x in rows)),
                all_facts=_ratio(sum(not x["missing"] for x in rows), n),
                false_refusal=_ratio(sum(x["false_refusal"] for x in rows), n),
                passed=_ratio(sum(x["passed"] for x in rows), n))


def _summary(scores):
    # 模型故障不进入语义指标。单列失败题号，最终通过率分母始终包含全部题目。
    ok = [x for x in scores if not x["failed"]]
    valid = [x for x in ok if x["intent"] in ANSWERABLE]
    refuse = [x for x in ok if x["intent"] == "refuse"]
    clarify = [x for x in ok if x["intent"] == "clarify"]
    times = sorted(x["http_ms"] for x in ok)
    n = len(valid)
    return {
        "passed": _ratio(sum(x["passed"] for x in scores), len(scores)),
        "failed": [x["case"] for x in scores if x["failed"]],
        "warnings": [x["case"] for x in ok if x["warning"]],
        "answer": _facts([x for x in valid if x["intent"] == "answer"]),
        "partial": _facts([x for x in valid if x["intent"] == "partial"]),
        "answerable": _facts(valid),
        "correct_refusal": _ratio(sum(x["passed"] for x in refuse), len(refuse)),
        "clarification": _ratio(sum(x["passed"] for x in clarify), len(clarify)),
        "forbidden": _ratio(sum(bool(x["forbidden"]) for x in ok), len(ok)),
        # 对每个可答问题取实际返回条数为分母，再做宏平均。空召回按 0 分，不能忽略。
        "retrieval": dict(count=n,
                          precision=round(mean(x["relevant"] / max(1, x["returned"]) for x in valid), 5) if n else None,
                          recall=round(mean(x["relevant"] / x["gold"] for x in valid), 5) if n else None,
                          full=_ratio(sum(x["relevant"] == x["gold"] for x in valid), n)),
        # 编号合法率统计所有出现的编号。完全未引用的可答题会降低 any_gold 和 full_gold。
        "citations": dict(valid=_ratio(sum(x["valid"] for x in ok), sum(x["citations"] for x in ok)),
                          any_gold=_ratio(sum(x["cited"] > 0 for x in valid), n),
                          full_gold=_ratio(sum(x["cited"] == x["gold"] for x in valid), n)),
        "http": dict(n=len(times), p50_ms=round(median(times), 2) if times else None,
                     p95_ms=times[math.ceil(.95 * len(times)) - 1] if times else None),
    }


def summarize(report):
    rows = report["rows"]
    _check_labels(rows)
    scores = {stage: [_score(row, stage) for row in rows] for stage in STAGES}
    paired = [(a, b) for a, b in zip(*scores.values()) if not a["failed"] and not b["failed"]]
    changes = dict(gain=[a["case"] for a, b in paired if not a["passed"] and b["passed"]],
                   loss=[a["case"] for a, b in paired if a["passed"] and not b["passed"]])
    # 答案改善可能来自上游候选变化。额外列出 ID 或次序有变的配对，方便复核归因。
    pair_ids = {a["case"] for a, _ in paired}
    changed = [r["case"] for r in rows if r["case"] in pair_ids
               and r["baseline"]["ids"] != r["enhanced"]["ids"]]
    issues = [dict(stage=stage, question=r["question"], rubric=r["rubric"], **x)
              for stage, batch in scores.items() for r, x in zip(rows, batch) if not x["passed"]]
    return dict(total=len(rows), paired=len(paired), changed_ids=changed, changes=changes, bad_cases=issues,
                **{stage: _summary(batch) for stage, batch in scores.items()})


def review_template(report):
    """只复制复核所需字段。未复核保持空值，不能把规则判定填成人工结论。"""
    records = []
    for row in report["rows"]:
        for stage in STAGES:
            item = row.get(stage) or {}
            records.append(dict(case=row["case"], stage=stage, question=row["question"],
                                previous_question=row.get("previous_question", ""), rubric=row["rubric"],
                                answer=item.get("answer"), ids=item.get("ids"), gold=row["gold"],
                                correct=None, supported=None, citation_support=None, comment=""))
    return dict(instructions="结合原始资料逐条检查正确性、依据和引用是否支持结论。未复核项保持 null。",
                rows=records)


def _save(path, data):
    # 新文件专用，防止误覆盖冻结的原始记录。
    with path.open("x", encoding="utf8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, help="保存指标和问题清单到新 JSON 文件")
    parser.add_argument("--template", type=Path, help="输出可供人工复核的空白模板")
    args = parser.parse_args()
    report = json.loads(args.input.read_bytes())
    result = summarize(report)
    if args.out:
        _save(args.out, result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.template:
        _save(args.template, review_template(report))
    return int(result["paired"] != result["total"])


if __name__ == "__main__":
    raise SystemExit(main())
