"""配置只从本项目读取，避免误用机器上其他项目的真实密钥。"""
from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAT_MODEL = "deepseek-flash"


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    embedding_key: str = field(default="", repr=False)
    chat_key: str = field(default="", repr=False)
    model: str = DEFAULT_CHAT_MODEL
    cloud_embedding: bool = False
    embedding_model: str = "text-embedding-v3"
    password: str = field(default="", repr=False)
    open_browser: bool = True
    docker_stack: bool = False

    @property
    def embedding_enabled(self) -> bool:
        return self.cloud_embedding and bool(self.embedding_key)

    @classmethod
    def read(cls, root: Path = ROOT):
        cfg = dotenv_values(root / ".env", encoding="utf-8-sig", interpolate=False)

        def value(name, default=""):
            return (cfg.get(name) or default).strip()

        def flag(name, default="false"):
            return value(name, default).lower() in {"true", "yes", "on", "1"}

        # 两个服务独立启用。旧配置的千问对话模型名不能传给 DeepSeek。
        model = value("CHAT_MODEL")
        return cls(
            root=root,
            embedding_key=value("DASHSCOPE_API_KEY"),
            chat_key=value("DEEPSEEK_API_KEY"),
            model=model if model.startswith("deepseek-") else DEFAULT_CHAT_MODEL,
            cloud_embedding=flag("CLOUD_EMBEDDING", "true"),
            embedding_model=value("EMBEDDING_MODEL", "text-embedding-v3"),
            password=value("ADMIN_PASSWORD"),
            open_browser=flag("OPEN_BROWSER", "true"),
            # 仅由完整 Compose 环境开启。手动运行 main.py 仍使用原文件库。
            docker_stack=os.environ.get("EDUMIND_STACK") == "1",
        )
