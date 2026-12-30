"""只供 scripts/drill.py 在独立的 Docker QA 网络里运行。"""
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from fastapi.testclient import TestClient
from edumind.api import create_app
from edumind.config import Settings
from edumind.service import Cloud


def main():
    if os.environ.get("PROJECT") != "edumind-qa":
        raise RuntimeError("Only for edumind-qa")
    config = Settings(root=Path("/tmp"), docker_stack=True, cloud_embedding=True,
                      embedding_key="offline-test", embedding_model="qa-drill")
    # 该容器没有外网和 .env。启动时就预建索引，因此先替换云向量调用。
    Cloud._embed = lambda self, client, texts: [[1, 0] for _ in texts]
    app = create_app(config)
    client = TestClient(app)
    payload = {"question": "数学年卡多少钱？" + uuid4().hex[:5], "generate": False}
    print("ready", flush=True)
    for step in sys.stdin:
        step = step.strip()
        if step == "finish":
            break
        ask = client.post("/api/ask", json=payload)
        report = dict(step=step, ask=ask.status_code)
        if step == "mysql_down":
            report["compare"] = client.post("/api/compare", json=payload).status_code
            report["documents"] = client.get("/api/documents").status_code
            assert set([report[k] for k in ("ask", "compare", "documents")]) == {503}
            assert "360" not in ask.text
        else:
            events = [json.loads(line[5:]) for line in ask.text.splitlines() if line.startswith("data:")]
            assert ask.status_code == 200 and events[-1]["type"] == "done"
            assert any("360" in c["text"] for c in events[0]["sources"])
            trace = events[0]["trace"]
            report.update(trace)
            report["warning"] = bool(events[0]["warning"])
            assert trace["vector_store"] == ("local" if step == "qdrant_down" else "qdrant")
            assert report["warning"] == (step == "qdrant_down")
            assert trace["query_cache"] == {"redis_down":"error","ok":"miss","recovered":"miss"}.get(step,"hit")
            assert trace["indexed_points"] == 0
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
