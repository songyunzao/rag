# 迁移工具独立构建。与主程序共用含 OpenSSL 的基础镜像，避免在应用中安装 Node。
FROM node:24-bookworm-slim AS node
FROM python:3.13-slim
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm/ /usr/local/lib/node_modules/npm/
COPY --from=node /usr/lib/*/libstdc++.so.6.* /usr/local/lib/
RUN ldconfig
WORKDIR /migrate
ENV CHECKPOINT_DISABLE=1 PRISMA_HIDE_UPDATE_MESSAGE=1
COPY package*.json ./
RUN node /usr/local/lib/node_modules/npm/bin/npm-cli.js ci --no-audit --no-fund
COPY schema.prisma ./
COPY migrations/ ./migrations/
RUN DATABASE_URL=mysql://edumind@mysql:3306/edumind ./node_modules/.bin/prisma validate
USER 1000:1000
CMD ["sh", "-ec", "export DATABASE_URL=mysql://edumind:$(cat /run/edumind/db_password)@mysql:3306/edumind; exec ./node_modules/.bin/prisma migrate deploy"]
