# EduMind 教育知识库

**初次复习先读 [EduMind 面试对答（Markdown）](docs/EduMind面试.md)**。从“数学年卡多少钱？那半年呢？”开始，逐步讲解资料切分、向量检索、回答核验和组件选型。

当前使用 LangChain Core 适配向量、检索、提示词和普通流式问答。阅读 [LangChain 接入与对照](docs/EduMind面试.md#langchain-接入与对照) 可以看到具体边界、逐题数据和复核方法。原有 Docker 服务与模型密钥配置不变。

**三层记忆**　[问答表第 41～54 题](docs/EduMind面试问答表.md#三层记忆) · [摘要与长期记忆截图](docs/evidence/memory-summary.png) · [多轮对照数据](docs/evidence/memory-live.json)

[四阶段原文与实测截图（HTML）](docs/00-EduMind面试复习手册.html) 收录了各阶段报告、42 道自测题和 13 张实测截图。

这个项目可以直接在本机演示。先查「数学年卡多少钱？」，再问「那半年呢？」，点开引用看两次答案分别对应哪一个商品。然后到「检索实验」页比较三种检索方法。示范课程、品牌和价格均为虚构，字幕时间用于演示，没有配套视频。

## 用 Docker 运行

首次启动前，复制 [.env.example](.env.example) 为 `.env`，按需填写阿里云和 DeepSeek 的 API 密钥。`.env` 仅保留在本机。

在 Windows 上双击 **启动 Docker 版.cmd**，等待 Docker Desktop 完成构建并打开 [EduMind](http://127.0.0.1:8765)。服务在后台运行。双击 **停止 Docker 版.cmd** 只停止日常版。请勿同时运行 PyCharm 版，两者共用端口和文档向量缓存。

**先看 [组件选型、面试追问与实测](docs/组件选型与实测.md)**。里面有数据流、冷查询和重复查询对比、停机演练、检索失误案例及复现命令。只想看效果时，连续两次提问「数学年卡多少钱？」，点开「检索详情与 Prompt」，查看问题向量是否命中 Redis。

**第二阶段 · [从漏答到找齐证据，121 题实测与面试问答](docs/第二阶段检索优化与面试问答.md)**。在「混合检索 → 检索设置」里按需开启改写和精排，返回片段数选 3。新建对话问「学习机买的数学半年卡，换到手机后我用哪个账号登录？账号没错，刷新过课程列表还空着，该找谁？」。展开检索详情，分别核对登录账号和联系客服两条来源。[实测回答](docs/evidence/phase2-web-answer.png) · [检索过程](docs/evidence/phase2-web-trace.png)

**第三阶段 · [什么时候该答、该追问、该拒答？实测与面试问答](docs/第三阶段回答核验与面试问答.md)**。打开「模型回答 → 检索设置 → 回答核验」，试问「科学半年卡标价多少元？如果我一次买三张，团购优惠能减多少元？」。页面能核对 190 元的来源，并说明缺少团购规则。[核验详情](docs/evidence/phase3-web-trace.png) · [43 组回答](docs/evidence/phase3/pairs.json) · [分项指标](docs/evidence/phase3/metrics.json)

**第四阶段 · [四个人同时问一道题，需要付四次精排费用吗？](docs/第四阶段并发缓存与面试问答.md)** 打开「混合检索 → 检索设置 → Qwen3 Rerank 精排」，在两个新对话中分别问「纸飞机试飞了 4 米、5 米和 9 米，平均飞了多少米？」。检索详情会显示精排调用次数和 Redis 状态。[首次精排](docs/evidence/phase4-web-cold.png) · [复用分数](docs/evidence/phase4-web-hit.png) · [4 并发实测](docs/evidence/phase4-after.json)

也可以在项目根目录执行以下 Compose 命令。

```sh
docker compose up -d --build --wait
docker compose ps
docker compose logs --tail 50 app
```

修改 .env 后用 `docker compose up -d --no-deps --force-recreate --wait app` 重新挂载配置。代码变动后重新构建。暂停用 `docker compose stop`，恢复用 `docker compose up -d --wait`。首次启动的 credentials 和 migrate 会执行完毕后正常退出。旧版 Docker 若在中文目录并行构建报 gRPC 错误，可以分别运行 `docker compose build migrate`、`docker compose build app`、`docker compose up -d --no-build --wait`。

| 位置 | 作用 |
|---|---|
| Dockerfile | Node 24 编译 React 页面，Python 3.13 运行 FastAPI 和 Uvicorn，提供同源网页、API 和 SSE。 |
| MySQL 8.4 | 日常 Docker 版的文档主库。一个业务表 documents，Prisma 管迁移，Python 读写。 |
| Redis 7.4 | 问题向量缓存 15 分钟，可选的精排分数缓存 5 分钟。近期问答和摘要最后写入 24 小时后过期。内存上限 64 MB，淘汰或重启会提前丢失会话。 |
| Qdrant 1.15.5 | 按权限过滤文档向量。另用独立集合保存个人偏好向量、偏好原话及所属身份等元数据。 |
| .env | 只读挂载到 /app/.env。新机器从 .env.example 创建。不要提交真实密钥。 |
| storage/ | 旧 library.json 仅用于 MySQL 首次空库导入。vectors.json 继续用于片段复用和索引服务异常时的本地计算。 |
| knowledge/ | 镜像自带的示范资料。只有首次创建知识库时才导入。 |

### 以后迁移到 Linux 服务器

使用普通用户准备同一份源码和锁文件，在服务器单独创建 .env 和 storage 目录。**已有 Docker 数据时，单拷 storage 无法迁走后来上传的文档。** 迁移前暂停旧实例写入，保留 MySQL 数据卷 db_data 及配套的 db_root、db_app 口令卷备份，同时备份 storage。逻辑迁移可用下方导出命令，生成的快照含内部资料，只放在受控位置。

```sh
# 在源机器的项目目录运行。只读 MySQL，生成带时间戳的新文件，不覆盖旧 library.json。
docker compose exec -T app python -m scripts.export_snapshot
```

在目标新机器的**空库首次启动前**把导出的快照复制为 storage/library.json。已有库不会根据文件自动覆盖。文档向量索引可以重建，复用原 storage/vectors.json 能减少重新向量化的调用。**向量卷 vector_data 还包含长期记忆**，需要保留时应单独备份和迁移该集合。MySQL 文档快照不含个人记忆，变更浏览器身份后也无法自动关联旧偏好。不要跨库混用旧密码卷，日常停止服务时保留所有卷。目标机验证文档版本、权限和问答后再切流量。

```sh
mkdir -p storage
chmod 600 .env
export EDUMIND_UID=$(id -u) EDUMIND_GID=$(id -g)
docker compose up -d --build --wait
```

容器默认使用 UID/GID 1000。若服务器账号不同，可将 EDUMIND_UID 和 EDUMIND_GID 的数值写入该服务器的 .env，保证每次重建的身份一致。确保该用户能读 .env 并写入 storage。

当前默认只发布到宿主机 127.0.0.1:8765，适合本机或服务器 SSH 隧道访问。端口冲突可在 .env 单独设置 EDUMIND_PORT。管理员密码为空时能访问页面的人都有管理权限。**请勿直接暴露公网**。上线前还需要完成域名和 HTTPS 来源校验、访问控制、模型调用限流及反向代理流式转发验证。

## 不用 Docker 时的本机运行方式

这是兼容旧版的独立文件模式。PyCharm 和 `docker compose -f compose.file.yaml up -d --build --wait` 都读取 storage/library.json。切换前先停止完整栈，确认文件库的版本和权限。两个模式没有双向同步，旧文件可能仍含已停用或曾经公开的内容。

1. 这台 Windows 电脑已装好独立虚拟环境和前端构建产物。双击 **启动 EduMind.cmd**，保持启动窗口打开。也可以在 PyCharm 选择「添加解释器 → 添加本地解释器 → 现有环境」，选项目下的 `.venv\Scripts\python.exe`，运行 `main.py`。两种方式选一种即可。
2. 访问 [本机首页](http://127.0.0.1:8765) 或 [接口文档](http://127.0.0.1:8765/docs)。如果浏览器没有自动弹出，手动打开链接。服务只监听本机地址。
3. 停止时在 PyCharm 点停止，或在启动窗口按 Ctrl+C。修改 .env 后需要重新启动。

## 不填密钥可以做什么？

- 搜索 15 份资料的 56 个片段，点击引用看原文、课节和字幕时间。点击「检索详情与 Prompt」看改写后的问题、候选分数和模型输入预览。离线模式展示前 3 个命中片段的摘录，全部 Top-K 可在原文页查看。
- 上传 UTF-8 的 Markdown、TXT、SRT、JSON 或 DOCX、文字版 PDF。JSON 可用字符串数组或 `[{"id":"A1","title":"讲义","text":"一段正文"}]`。文档上限 5 MB，最多 600 个片段。扫描版 PDF 需要先做文字识别。
- 首次空库导入旧快照，没有快照时读取 knowledge 的内置资料。之后用网页更新。相同文件名视为同一份文档，内容或访问范围变化会发布新版本。保留最新内容和版本号，暂不提供历史版本恢复。停用资料后不再参与新问题检索。需要留档时自行保留原文件。
- 管理密码留空时，本机用户直接拥有管理权限。设置 ADMIN_PASSWORD 后，访客只能检索启用中的公开文档。点击左下角身份按钮登录。演示项目不对外网开放，不替代生产账号和权限系统。

## 从一条回答看 RAG 执行过程

问「请用表格对比数学年卡和半年卡的价格、有效期和月度答疑权益。」在回答下点 **执行链路**，看 BM25 和 Qdrant 各召回多少条，经过 RRF 融合与筛选后剩下多少候选，Qwen3 有没有执行精排。再点 **检索原文** 或表格里的引用编号核对价格。问题改写和回答核验仍需在「检索设置」里手动开启。

链路按本轮服务端记录展示。两路候选可能重复，不能把两个数字直接相加。缓存命中、跳过和失败回退分开标记。顶部耗时条的留白包括保存会话等未单列的时间。检索实验只做检索，没有回答生成或记忆步骤。

侧栏可搜索对话标题，点「…」改名或删除。编辑问题、重新生成都会追加一轮，原回答仍留在当前页。赞踩只记录在该轮对话里，不会触发训练。刷新后从侧栏选回原会话，可回看留存的原文、Prompt 和执行记录，不重新调用模型。

详情和 Prompt 在 Redis 分开保存，单会话最多保留最近 128 轮详情，编码后每部分上限 16 KiB，总计上限 256 KiB，优先保留引用。详情独立保留最多 24 小时，缓存被淘汰、超限或旧记录缺少信息时，页面会提示。删除长期偏好不会改写已保存的问答和历史 Prompt。

[桌面问答](docs/evidence/ux-table.png) · [执行链路](docs/evidence/ux-trace.png) · [窄屏预览](docs/evidence/ux-mobile.png) · [真实问答与刷新对照](docs/evidence/ux-live.json)

## 试用三层记忆

完整 Docker 版启用会话功能，沿用已有 Redis 和 Qdrant。单独运行 `main.py` 的文件版、没有传 `session_id` 的旧客户端继续沿用旧问答流程。检索实验不读取或写入会话记忆。

1. 先问“数学年卡多少钱？”，再问“数学半年卡多少钱？”，最后问“这两张卡的价格有什么区别？”点开检索详情，可以看到补全的检索词、引用和 Prompt。刷新后从「最近对话」选中原会话。
2. 打开模型回答，说“请记住，我希望回答分点说明。”新建对话，问“科学半年卡多少钱？”在 Prompt 中找这句原话。点「记忆管理」查看或删除。删除当前对话和删除长期记忆是两个独立操作。
3. 近期完整问答预算为 15,000 个估算 Token。开启模型回答时，达到 12,000 后尝试把旧摘要和较早的问答压成新摘要，保留近期完整问答。只看原文时不调用摘要模型，下次启用模型回答才尝试压缩。刷新后只能恢复尚未压缩的轮次和摘要。

点输入框上方的进度条或右上角「记忆管理」，可展开近期问答、阅读滚动摘要、查看和删除长期偏好。进度条估算的是近期问答原文占用，模型实际输入还可能包含提示词、摘要和检索片段。压缩在回答生成后、保存本轮时触发。

[压缩前](docs/evidence/ux-threshold.png) · [三层记忆面板](docs/evidence/ux-memory.png) · [摘要与跨会话召回实测](docs/evidence/ux-compression.json)

服务端用本浏览器的随机 Cookie 和当前角色区分身份。同一浏览器同一角色会共用长期记忆，清除 Cookie 后无法再通过原身份访问，服务端长期记录不会因此删除。建议在共用电脑上先删除相关记录再离开。知识库可见版本清单变化后不会继续加载旧会话。

生成时可能将近期问答、摘要和相关偏好发给 DeepSeek。压缩时还会从用户原话中筛选长期偏好，新增或更新的偏好发给百炼生成向量。请勿输入敏感信息。长期记忆依赖百炼向量服务，知识库和记忆使用独立集合，长期记录无法从课程文件恢复。

复现实测可在**只有自编课程资料的隔离测试实例**执行 `python scripts/memory_eval.py --isolated-port 18765 --report memory-run.json`，端口换成测试实例的实际端口。脚本用新浏览器身份创建测试对话，真实调用模型并消耗额度。报告会包含样例答案和摘要，请勿对私人资料库运行。

## 启用大模型

在项目根目录的 **.env** 中编辑，等号右侧直接填写，不要在对话、截图或 Git 中公开密钥。

```dotenv
DASHSCOPE_API_KEY=
CLOUD_EMBEDDING=true
EMBEDDING_MODEL=text-embedding-v3
DEEPSEEK_API_KEY=
CHAT_MODEL=deepseek-flash
ADMIN_PASSWORD=
OPEN_BROWSER=true
```

两项配置相互独立，填写后重启。两把密钥都留空即可离线使用。

| 配置 | 启用后的行为 | 留空时 |
|---|---|---|
| DASHSCOPE_API_KEY | 使用阿里云百炼北京地域的 text-embedding-v3 为问题和可见的未缓存片段生成向量 | 本地 TF-IDF 检索 |
| DEEPSEEK_API_KEY | 使用 DeepSeek 官方 API，根据问题和命中片段流式回答，默认用 deepseek-flash 的非思考模式 | 显示原文摘录 |

网页的知识问答和检索实验在混合检索下默认开启父子分块和 Qwen3 Rerank 精排。DeepSeek 问题改写与回答核验仍需手动开启。即使关闭「模型回答」，精排也可能把问题和候选片段发给阿里云并产生费用。可以在「检索设置」取消勾选精排。开启问题改写后，当前问题和必要的上轮问题可能发给 DeepSeek。请只使用允许外发的资料。

Docker 网页勾选精排后，对相同角色、问题、模型和有序候选版本复用精排分数。每次仍重新读取授权资料并检索。直接调用 `/api/ask` 或 `/api/compare` 时，需同时传 `rerank: true` 和 `cache_rerank: true` 才会启用。旧客户端仍逐次精排。检索记录中的 `rerank_calls` 仅统计当次精排请求，不含向量、改写或回答。

回答核验默认关闭。在 `/api/ask` 传布尔值 `guard: true` 并开启模型回答后生效。核验使用同一 DeepSeek 密钥，依次判断证据、生成草稿、核对引文，可能发送本轮及必要的上轮问题、候选原文与草稿。回答阶段最多 3 次模型请求，问题改写和向量检索等另计。SSE 先返回检索记录，再发核验后的正文及 `done.quality`，发生异常时不展示未验证的草稿。实验页不运行核验，未传开关仍保留原来的逐段生成和失败回退行为。

设置 CLOUD_EMBEDDING=false 同时停用阿里云向量和精排。仅用 BM25 并关闭「模型回答」可进行本地关键词问答。原 API 调用方不传 `hierarchy`、`rewrite_llm` 和 `rerank` 时均按关闭处理。检索实验只给混合检索应用新增开关，关键词和向量两栏保留为对照。

模型请求失败时，观察页面的降级提示。服务端只返回错误摘要，不透出凭据。向量按模型名和片段内容缓存于 storage/vectors.json。资料停用后旧缓存不会被新检索引用，但磁盘里可能仍有旧向量。

接口参考 [阿里云百炼文本向量化](https://help.aliyun.com/zh/model-studio/embedding) 和 [DeepSeek 对话补全](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion)。

## 三个值得动手试的例子

| 在网页提问 | 可以观察什么 |
|---|---|
| 数学年卡多少钱？ → 那半年呢？ | 360 元和 210 元分别对应哪条证据。后端用上一轮问题补全省略的课程和价格条件。 |
| 哪一节讲了四分之一？ | 找到数学第三课的 02:10，展开字幕。 |
| 数学年卡买了五天可以退款吗？ | 资料没有退款政策，应该提示依据不足。 |

## 代码阅读路线

| 位置 | 关注点 |
|---|---|
| main.py、edumind/config.py | 启动端口、读取配置，打开浏览器 |
| edumind/chains.py、edumind/service.py | LangChain 适配器，问答和检索实验的共用入口，流式输出与核验分支 |
| scripts/langchain_eval.py | 对照两版的检索排序、问答评分、检索提示词摘要和输出事件 |
| edumind/parsing.py | PDF 按页、字幕按时间、Markdown 按标题切分。长段优先在句末截断，目标 480 字、重叠 60 字 |
| edumind/library.py | 先解析，再临时写入并原子替换，避免失败时丢掉上个版本。检索前过滤权限 |
| edumind/mysql_library.py、prisma/ | 首次导入、文档读写、同名并发更新、数据库迁移 |
| edumind/query_cache.py、edumind/qdrant.py | 问题向量与精排分数缓存、文档向量增量同步、按权限取候选 |
| edumind/conversation.py、edumind/memory_api.py | 问答接入、会话隔离与记忆管理接口 |
| edumind/chat_store.py、edumind/memory_summary.py、edumind/long_memory.py | 近期问答、摘要压缩和个人偏好 |
| scripts/phase4_bench.py | 四并发测量精排调用次数、检索耗时、前三条引用顺序 |
| edumind/retrieval.py | 追问改写、中文词元、BM25、本地 TF-IDF 余弦或云端语义余弦、RRF 排名融合与规则重排 |
| edumind/hierarchy.py、edumind/refinement.py | 父子切分和回查、规则及模型子问题检索、云端精排、异常回退 |
| scripts/phase2_eval.py、phase2_review.py、phase2_answers.py | 分阶段检索对照、离线复算、真实问答与回退复测 |
| edumind/service.py | 构建引用与 Prompt、复用云向量、处理模型返回和中断 |
| edumind/quality.py | 区分可答、部分可答、待澄清与资料不足，逐项核对来源和结论 |
| scripts/phase3_live.py、phase3_latency.py | 真实问答对照和相同 Redis 条件下的延迟采样 |
| scripts/phase3_metrics.py、phase3_report.py、phase3_ragas.py | 本地规则评分、失败清单、独立的 Ragas 检索复算 |
| edumind/api.py | FastAPI 路由、身份检查、SSE 响应 |
| frontend/src | React + TypeScript 的聊天界面、知识库管理与实验页 |

当前仍是单进程。离线向量使用词频统计，规则重排使用问题和资料的显式特征。可在初排后使用阿里云 qwen3-rerank。管理员会话保存在服务进程内，重启需重新登录。BM25 统计和授权集合构造仍需扫描可见资料，适合小规模练习。

## 如何做一次可信的对比

直接运行 `evaluate.py`。只使用 knowledge 目录的原始资料，和网页上传的个人内容相互隔离，不读取密钥。结果保存在 `storage/evaluation.json`，可逐题比较目标片段、实际排名和耗时。

- 练习集 48 题用于开发。另 20 道挑战题首测后用于修复，之后仅作回归。首轮原始记录保存在 `storage/initial-evaluation.json`。
- 有依据的问题分别计算 Hit@1 和 Recall@5。前者看首位是否命中任一标准片段，后者先算每道题前五名覆盖的标准证据比例，再对题目取平均。无依据题单独统计返回空列表的数量。
- 例题「数学年卡的月度答疑固定在每个月第几个星期六？」最早会找到课程卡，实际原文只提到每月有答疑。现在检索会检查日程等具体属性。该规则只能覆盖部分问法，不能保证模型绝不出错。
- 不要直接把检索结果写成模型回答准确率。想证明效果，另外收集未参与调试的真实授权资料及问题，冻结版本，再比较。遇到没有提升的结果也保留。

## 开发环境重建

本机已完成安装。迁移到新机器时，用 Python 3.13 建立新的虚拟环境，在该环境运行 `python -m pip install -r requirements.lock`。复制 .env.example 为 .env。前端在 frontend 目录用 Node.js 运行 `npm ci` 和 `npm run build`。之后运行 main.py。

只改前端时可以在后台服务运行期间，在 frontend 下执行 `npm run dev`，通过本机 5173 端口预览。开发完成后重新构建，8765 端口才会读取新页面。后端测试在项目根目录运行 `python -m pytest -q`。云端接口测试用本地替身，不会产生模型费用。
