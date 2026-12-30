# Node 只在构建阶段使用。运行镜像只保留已编译的网页。
FROM node:24-bookworm-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/tsconfig.json frontend/index.html frontend/vite.config.ts ./
COPY frontend/src/ ./src/
RUN npm run build && test -s dist/index.html

FROM python:3.13-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /app
COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.lock && python -m pip check
COPY edumind/ ./edumind/
COPY knowledge/ ./knowledge/
COPY evaluation/*.json evaluation/phase2_long.md ./evaluation/
COPY scripts/phase2_eval.py scripts/phase3_metrics.py ./scripts/
COPY scripts/benchmark_stack.py scripts/index_parity.py scripts/ranking_trial.py scripts/export_snapshot.py scripts/check_answers.py ./scripts/
COPY --from=web /web/dist/ ./frontend/dist/
RUN mkdir /app/storage && chown 1000:1000 /app/storage
USER 1000:1000
EXPOSE 8765
# 只读取本机网页和状态接口。探活不向任何云模型发请求。
HEALTHCHECK --interval=15s --timeout=5s --start-period=8s --retries=3 \
  CMD ["python", "-c", "from urllib.request import urlopen; import json; u='http://127.0.0.1:8765'; assert b'id=\"root\"' in urlopen(u+'/',timeout=2).read() and 'documents' in json.load(urlopen(u+'/api/status',timeout=2))"]
# 文档向量文件缓存和登录会话仍为单进程设计，保持一个 worker。
CMD ["python", "-m", "uvicorn", "edumind.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8765", "--workers", "1", "--no-proxy-headers"]
