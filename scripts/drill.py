"""宿主机运行。仅停止 edumind-qa 里的测试组件，无论测试是否通过都会尝试恢复。"""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-p", "edumind-qa", "-f", "compose.qa.yaml"]


def run(*args):
    subprocess.run([*COMPOSE, *args], cwd=ROOT, check=True, timeout=150, stdout=sys.stderr)


def main():
    # 先通过 Prisma 准备独立的测试库。测试容器只连接专属内网，不挂载任何真实密钥。
    run("up", "-d", "--wait", "mysql", "redis", "qdrant")
    run("run", "--rm", "--no-deps", "-T", "migrate")
    result = {"utc": datetime.now(timezone.utc).isoformat(), "project": "edumind-qa",
              "embedding": "fixture-2d", "probes": []}
    args = [*COMPOSE, "run", "--rm", "--no-deps", "-T", "--entrypoint", "python",
            "check", "-u", "-m", "tests.component_probe"]
    with subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def check(label):
            print(label, file=proc.stdin, flush=True)
            data = json.loads(proc.stdout.readline())
            if data["step"] != label:
                raise RuntimeError("Unexpected probe")
            result["probes"].append(data)

        try:
            if proc.stdout.readline().strip() != "ready":
                raise RuntimeError("Probe failed")
            check("ok")
            check("warm")
            for name in ("qdrant", "redis", "mysql"):
                run("stop", name)
                check(name + "_down")
                run("up", "--no-deps", "-d", "--wait", name)
                check("recovered" if name == "redis" else name + "_up")
        finally:
            proc.stdin.close()
            run("up", "--no-deps", "-d", "--wait", "mysql", "redis", "qdrant")
        if proc.wait(timeout=20):
            raise RuntimeError("Probe failed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
