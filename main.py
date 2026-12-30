"""在 PyCharm 中直接运行此文件，或双击同目录的「启动 EduMind.cmd」。"""
import os
import socket
import threading
import time
import webbrowser
from urllib.request import urlopen

from edumind.api import create_app
from edumind.config import Settings


def open_when_ready(url):
    # 等待服务真正就绪，避免浏览器先启动后出现“无法访问”。
    for _ in range(60):
        try:
            with urlopen(url + "/api/status", timeout=0.6) as result:
                if result.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.2)


def run():
    import uvicorn
    config = Settings.read()
    host, port = "127.0.0.1", 8765
    url = f"http://{host}:{port}"
    # 先绑定本机端口，再打开页面，避免重复启动指向其他应用。
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            print(f"端口 {port} 已占用。若已启动 EduMind，可直接访问 {url}。")
            return
        app = create_app(config)
        print("EduMind 已载入资料。", url)
        if config.open_browser and not os.environ.get("EDUMIND_NO_BROWSER"):
            threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, proxy_headers=False))
        server.run(sockets=[sock])


if __name__ == "__main__":
    run()
