"""离线核对 Ragas 的 ID 精确率、召回率。仅在独立的 ragas==0.4.4 评测环境中运行。"""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys

from scripts.phase3_metrics import ANSWERABLE, STAGES, summarize


def _offline(event, args):
    # 只给命令行评测进程设置保护，允许 Windows asyncio 事件循环的本机回环套接字。
    if event == "open" and isinstance(args[0], (str, bytes)):
        if Path(os.fsdecode(args[0])).name.lower().startswith(".env"):
            raise PermissionError("ID 评测不读取 .env")
    if event in ("socket.getaddrinfo", "socket.connect", "socket.sendto"):
        host = args[0] if event == "socket.getaddrinfo" else args[1][0]
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise PermissionError("ID 评测禁止外部网络访问")


def _average(values):
    return round(mean(values), 5) if values else None


async def evaluate(report):
    import ragas
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    reference = summarize(report)
    precision, recall = IDBasedContextPrecision(), IDBasedContextRecall()
    result = dict(ragas_version=ragas.__version__, metrics=[precision.name, recall.name],
                  empty_precision="raw null; project macro counts empty retrieval as zero")
    for stage in STAGES:
        if not any(stage in row for row in report["rows"]):
            continue
        local = reference[stage]["retrieval"]
        failed = reference[stage]["failed"]
        scores = []
        for row in report["rows"]:
            if row["intent"] not in ANSWERABLE or not row["gold"] or row["case"] in failed:
                continue
            # 不传问题、原文和答案给 Ragas。仅按 gold 及实际返回父块 ID 计算。
            ids = row[stage]["ids"]
            sample = SingleTurnSample(reference_context_ids=row["gold"], retrieved_context_ids=ids)
            p = float(await precision.single_turn_ascore(sample))
            r = float(await recall.single_turn_ascore(sample))
            if (not math.isfinite(p) and (ids or not math.isnan(p))) or not math.isfinite(r):
                raise ValueError(f"Ragas 分数异常 {stage} {row['case']}")
            # 空结果无可定义的精确率，Ragas 0.4.4 会返回 NaN。保留原值对应的 null，
            # 再按项目规则计作 0，不能把空检索题目悄悄从项目宏平均的分母中剔除。
            scores.append(dict(case=row["case"], returned=len(ids), gold=len(row["gold"]),
                               raw_precision=p if ids else None, precision=p if ids else 0.0, recall=r))
        nonempty = [s["raw_precision"] for s in scores if s["raw_precision"] is not None]
        macro = dict(count=len(scores), precision=_average([s["precision"] for s in scores]),
                     recall=_average([s["recall"] for s in scores]))
        match = all(local[key] == value for key, value in macro.items())
        result[stage] = dict(macro=macro, local=local, matches=match, failed=failed,
                             raw_precision_nonempty=_average(nonempty), nonempty=len(nonempty),
                             empty=[s["case"] for s in scores if not s["returned"]], rows=scores)
    if "baseline" not in result:
        raise ValueError("缺少基线数据")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="导出到新的结果文件")
    args = parser.parse_args()
    # Ragas 首次导入时读取配置。关闭遥测和外部追踪后再导入第三方模块。
    os.environ.update(RAGAS_DO_NOT_TRACK="true", LANGCHAIN_TRACING_V2="false",
                      LANGSMITH_TRACING="false", HF_HUB_OFFLINE="1", PYTHON_DOTENV_DISABLED="1")
    sys.addaudithook(_offline)
    raw = args.input.read_bytes()
    result = asyncio.run(evaluate(json.loads(raw)))
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.out.open("x", encoding="utf8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    for stage in STAGES:
        if stage in result:
            print(stage, result[stage]["macro"], "matches", result[stage]["matches"])
    return int(any(not result[k]["matches"] or result[k]["failed"] for k in STAGES if k in result))


if __name__ == "__main__":
    raise SystemExit(main())
