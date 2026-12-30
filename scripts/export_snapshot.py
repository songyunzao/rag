"""将文档主库导出为旧文件模式能读取的 JSON。只执行一次有序 SELECT。"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

import pymysql

from edumind.config import ROOT


def main():
    password = Path("/run/edumind/db_password").read_text("ascii").strip()
    snapshot = {}
    with pymysql.connect(host="mysql", user="edumind", password=password, database="edumind",
                         charset="utf8mb4", connect_timeout=3, read_timeout=60) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, active, `access`, payload FROM documents ORDER BY ordinal")
            for key, active, access, raw in cur:
                doc = json.loads(raw)
                if (key != doc["id"] or bool(active) != doc["active"] or access != doc["access"]
                        or doc["chunks"] != len(doc["parts"])):
                    raise ValueError("文档字段不一致，已停止导出")
                snapshot[key] = doc

    # 目录位于挂载卷中，仅新建文件。异常时临时文件不会被当作正式备份。
    directory = ROOT / "storage" / "exports"
    directory.mkdir(exist_ok=True, mode=0o700)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    temp = directory / f".{uuid4().hex}.tmp"
    try:
        with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8") as f:
            json.dump(snapshot, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        if json.loads(temp.read_text("utf8")) != snapshot:
            raise ValueError("导出校验失败")
        # 利用目录的排他创建，避免同一秒并发导出时覆盖其他文件。
        target = directory / stamp
        target.mkdir(mode=0o700)
        temp.rename(target / "library.json")
    finally:
        temp.unlink(missing_ok=True)
    print(f"{len(snapshot)} 份资料，已保存至 storage/exports/{stamp}/library.json")


if __name__ == "__main__":
    main()
