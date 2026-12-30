"""隔离临时文件库，仅使用固定长讲义，测量上传与提问各自实际做了多少工作。"""
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from edumind.api import create_app
from edumind.config import Settings
from edumind.service import Cloud
from scripts.phase2_eval import FROZEN, ROOT


def main():
    if sys.argv[1:] != ["--live"]:
        raise SystemExit("explicit --live required")
    data = {name: (ROOT / "evaluation" / name).read_bytes()
            for name in ("phase2_long.md", "phase2_long.json")}
    for name, raw in data.items():
        assert sha256(raw.decode().replace("\r\n", "\n").encode()).hexdigest() == FROZEN[name]
    question = json.loads(data["phase2_long.json"])[0]["question"]
    report = {"utc": datetime.now(timezone.utc).isoformat(), "input": FROZEN["phase2_long.md"],
              "fixture": "phase2_long-1", "store": "temporary file", "operations": []}
    original = Cloud._embed

    def record(self, client, texts):
        for item in texts:
            current["documents" if item != question else "questions"] += 1
        try:
            return original(self, client, texts)
        except Exception as exc:
            # 不输出供应商响应、请求头和任何凭据。
            current["failure"] = type(exc).__name__
            current["status"] = getattr(getattr(exc, "response", None), "status_code", None)
            raise

    with TemporaryDirectory() as tmp, patch.object(Cloud, "_embed", record):
        cfg = replace(Settings.read(), root=Path(tmp), docker_stack=False, password="", chat_key="")
        assert cfg.embedding_enabled
        report["embedding"] = cfg.embedding_model
        with TestClient(create_app(cfg)) as client:
            for stage in ("upload", "first", "second", "same_upload"):
                current = dict(step=stage, documents=0, questions=0)
                t = perf_counter()
                if stage.endswith("upload"):
                    res = client.post("/api/documents", files={"file": ("phase2_long.md", data["phase2_long.md"])})
                    row = res.raise_for_status().json()
                    assert row["chunks"] == 8 and row["version"] == 1 and not row.get("index_warning"), current
                else:
                    res = client.post("/api/ask", json=dict(question=question, method="hybrid",
                                                           hierarchy=True, top_k=3, generate=False))
                    events = [json.loads(s[5:]) for s in res.raise_for_status().text.splitlines() if s.startswith("data:")]
                    first = events[0]
                    assert not first["warning"] and events[-1]["type"] == "done", current
                    current.update(ids=[hit["id"] for hit in first["sources"]],
                                   segments=first["trace"]["segments"], parents=first["trace"]["parents"])
                    assert current["segments"] == 26 and current["parents"] == 8
                current["ms"] = round(1000*(perf_counter()-t), 2)
                report["operations"].append(current)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
