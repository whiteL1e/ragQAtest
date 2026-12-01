# RAG 知识库问答（中文）

一个可本地或容器一键启动的中文 RAG 知识库问答演示：上传 PDF / Markdown / TXT 后自动清洗、切分、去重并入库；对话时先改写问题，再用**语义 + BM25 + 精确匹配**三路召回，经 **RRF 融合 + BGE 重排**后交给大模型，回答带文件名与页码/行号引用；检索不到可靠依据时直接拒答。

> 评测目标：Recall@5 ≥ 0.80、MRR ≥ 0.60、引用准确率 ≥ 0.85、拒答准确率 ≥ 0.80。

## 功能

- **文档处理**：PDF/TXT/Markdown 解析、清洗、标题感知分块（250–700 字、80 字重叠）、文件级与块级去重、更新与删除、入库报告。
- **混合索引**：BGE-M3 稠密向量 + BM25 稀疏向量写入 Qdrant，另加精确短语通道；payload 支持按文档过滤。
- **检索**：多轮 Query 改写、问题类型路由（factoid/comparison/exact/chitchat）、三路召回、加权 RRF、BGE Reranker 重排、Top-5 上下文。
- **生成**：严格上下文约束、流式输出、引用编号硬校验、低分/证据不足拒答、多轮追问、无 Key 时 extractive 回退。
- **服务**：FastAPI 会话 CRUD、消息历史、SSE 流式聊天、文档管理 API、健康检查、统一异常与 JSON 结构化日志。
- **前端**：Streamlit 对话页（流式、引用折叠卡片、拒答提示）+ 文档管理侧栏。
- **评测**：50 条标注 QA、Recall@5 / MRR / 引用准确率 / 拒答准确率、JSON + Markdown 报告。

## 架构

```mermaid
flowchart LR
    U[用户] -->|上传| API[FastAPI]
    API --> P[Ingest Pipeline<br/>解析/清洗/分块/去重]
    P --> DB[(SQLite<br/>文档与 Chunk)]
    P --> IDX[Index Pipeline]
    IDX --> Q[(Qdrant<br/>dense + sparse)]
    U -->|提问| FE[Streamlit]
    FE -->|SSE| API
    API --> R[Retriever]
    R --> RW[Query 改写/路由]
    RW --> Q
    RW --> E[精确匹配缓存]
    Q --> F[RRF 融合]
    E --> F
    F --> RR[BGE Rerank]
    RR --> C[上下文构建]
    C --> G[Grounded Generator]
    G --> FE
    DB -. 历史 .-> R
```

详细模块说明见 [docs/architecture.md](docs/architecture.md)，评测口径见 [docs/evaluation.md](docs/evaluation.md)。

## 技术栈

FastAPI · SQLAlchemy 2 + SQLite · Qdrant 1.15 · BGE-M3（sentence-transformers）· bge-reranker-v2-m3 · jieba + fastembed BM25 · OpenAI 兼容 LLM API · Streamlit · Docker Compose。

## 目录结构

```text
backend/app
├─ api/routes         # health / sessions / chat / documents
├─ core               # 配置、日志、异常、中间件
├─ db                 # SQLAlchemy 模型、仓储、引擎
├─ ingest             # 解析、清洗、分块、去重、入库
├─ rag                # embedding、Qdrant、BM25、RRF、rerank、生成
├─ llm                # OpenAI 兼容客户端与提示词
└─ services           # 会话、文档、聊天编排与依赖容器
frontend/             # Streamlit UI
eval/                 # 数据集、指标、判定器、评测脚本
scripts/              # dev.ps1 / check.ps1
docs/                 # 架构与评测文档
```

## 快速开始

### 方式一：Docker Compose（推荐）

前置条件：Docker Desktop 已启动。

```powershell
Copy-Item .env.example .env
# 编辑 .env，至少填写 LLM_API_KEY；不填则自动进入 extractive 模式
docker compose up -d --build
```

- 前端：<http://localhost:8501>
- API 文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/api/health>
- Qdrant：<http://localhost:6333/dashboard>

首次启动会下载 BGE-M3 与 reranker 模型（合计约 4–5 GB），已通过 `HF_ENDPOINT=https://hf-mirror.com` 配置镜像；模型缓存在 `hf_cache` 卷中，后续启动无需重复下载。

把仓库根目录的 10 个章节入库（`/corpus` 是只读挂载的仓库根目录）：

```powershell
docker compose exec backend python -m scripts.ingest_corpus --path /corpus --json
docker compose restart backend
```

也可以先把章节复制到 `data/uploads`，再执行：

```powershell
docker compose exec backend python -m scripts.ingest_corpus --path /app/data/uploads --json
docker compose restart backend
```

> 批量入库由独立进程完成，重启后端后才会把新块加载进内存精确匹配索引；通过上传 API 入库时无需重启。

### 方式二：本地运行

前置条件：Python 3.11+、可访问的 Qdrant（`docker compose up -d qdrant`）。以下命令都在仓库根执行，确保根目录 `.env` 被读取。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e backend
Copy-Item .env.example .env

# 终端 1：Qdrant（若未运行）
docker compose up -d qdrant

# 终端 2：API
uvicorn app.main:app --app-dir backend --reload-dir backend --host 0.0.0.0 --port 8000 --reload

# 终端 3：前端（可选）
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

入库书稿：

```powershell
$env:PYTHONPATH = "backend"
python backend/scripts/ingest_corpus.py --path . --json
# 批量入库后重启 uvicorn，让精确匹配索引加载新块
```

## 配置

所有配置来自 `.env`，完整列表见 [.env.example](.env.example)。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_ENV` | `dev` | 运行环境标识 |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | 监听地址 |
| `CORS_ORIGINS` | `http://localhost:8501` | 逗号分隔的允许来源 |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant 地址 |
| `QDRANT_API_KEY` | 空 | Qdrant Cloud 密钥 |
| `QDRANT_COLLECTION` | `rag_chunks` | Collection 名 |
| `QDRANT_VERSION` | `1.15.4` | Compose 使用的 Qdrant 版本 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 稠密向量模型 |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` / `cuda` |
| `EMBEDDING_DIM` | `1024` | 必须为 1024 |
| `EMBEDDING_BATCH_SIZE` | `16` | 编码批大小 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型 |
| `RERANKER_DEVICE` | `cpu` | 重排设备 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | Hugging Face 镜像 |
| `LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容地址 |
| `LLM_API_KEY` | 空 | 留空则 extractive |
| `LLM_MODEL` | `deepseek-chat` | 模型名 |
| `LLM_TEMPERATURE` | `0.1` | 采样温度 |
| `LLM_MAX_TOKENS` | `1024` | 最大输出 |
| `LLM_MODE` | `api` | `api` / `extractive` |
| `SQLITE_PATH` | `data/app.db` | SQLite 路径 |
| `UPLOAD_DIR` | `data/uploads` | 上传目录 |
| `CHUNK_SIZE` | `500` | 目标块大小 |
| `CHUNK_OVERLAP` | `80` | 块重叠 |
| `CHUNK_MIN_SIZE` | `80` | 最小块大小 |
| `RETRIEVAL_DENSE_TOP_K` | `20` | 稠密召回数 |
| `RETRIEVAL_SPARSE_TOP_K` | `20` | 稀疏召回数 |
| `RETRIEVAL_EXACT_TOP_K` | `10` | 精确召回数 |
| `FUSION_TOP_K` | `20` | 融合候选数 |
| `FINAL_TOP_K` | `5` | 进入上下文的块数 |
| `RERANK_SCORE_THRESHOLD` | `0.25` | 低于阈值直接拒答 |
| `CONTEXT_MAX_CHARS` | `4000` | 上下文预算 |
| `HISTORY_MAX_TURNS` | `6` | 多轮历史轮数 |
| `MODEL_WARMUP` | `true` | 启动后后台预热模型 |

## API 示例

```powershell
# 新建会话
curl -s -X POST http://localhost:8000/api/sessions -H "Content-Type: application/json" -d "{}"

# 上传文档
curl -s -X POST http://localhost:8000/api/documents/upload -F "file=@chapter3.md"

# 流式聊天（SSE）
curl -N -X POST http://localhost:8000/api/chat/stream `
  -H "Content-Type: application/json" `
  -d "{\"session_id\":\"<id>\",\"message\":\"RAG 的文档分块是什么？\"}"
```

SSE 事件顺序：`meta → retrieval → delta* → done`，异常时发送 `error`。错误响应统一为
`{"error": {"code", "message", "details", "request_id"}}`。

## 评测

```powershell
# 全量（需要 Qdrant 已启动、模型可用）
python eval/run_eval.py

# 只跑前 5 条并跳过 LLM judge（使用词重叠回退）
python eval/run_eval.py --limit 5 --no-judge

# 不调用 LLM，使用 extractive 生成
python eval/run_eval.py --mode extractive

# 在 Docker 栈内运行，报告写入宿主机 data/eval-reports/
docker compose run --rm --no-deps backend python /corpus/eval/run_eval.py --mode extractive --no-judge --output-dir /app/data/eval-reports
```

报告写入 `eval/reports/report-<UTC时间戳>.json|md`，包含总体指标、分题型指标与失败样例。指标定义与数据集构建方法见 [docs/evaluation.md](docs/evaluation.md)。

## 开发与测试

```powershell
# 离线测试（默认跳过 slow，不下载模型）
Set-Location backend
pytest -m "not slow" -q

# 静态检查
ruff check backend eval
ruff format --check backend eval

# 一键检查
.\scripts\check.ps1
```

真实模型测试标记为 `slow`：

```powershell
pytest -m slow -q
```

## 日志与错误

- 日志为单行 JSON，包含 `ts/level/logger/event/request_id/duration_ms` 与业务字段；API Key 与完整用户问题不会写入日志。
- 所有请求带 `X-Request-ID` 响应头；异常响应包含同一个 `request_id`。
- 健康检查 `GET /api/health` 返回 `{status, checks}`；任一组件不可用时为 `degraded`，HTTP 仍为 200。

## 常见问题

**首次启动很慢？** 需要下载 BGE-M3 与 reranker；CPU 推理首次加载约数十秒。可提前运行一次 `MODEL_WARMUP=true` 的启动，或使用 GPU（`EMBEDDING_DEVICE=cuda`）。

**没有 LLM API Key 能用吗？** 可以。`LLM_MODE=extractive` 或 `LLM_API_KEY` 为空时，系统从检索到的片段里挑选与问题最相关的句子并附引用，不做自由生成。

**上传后检索不到？** 检查 `/api/health` 中 `qdrant` 是否为 `true`，以及入库报告中 `status` 是否为 `indexed`；可调用 `POST /api/documents/{id}/reindex` 重建。

**报告指标不达标？** 50 条数据集的 `gold_evidence` 使用 `{source_file, snippet}` 定位，切片策略调整后仍可复用；可按失败样例调整查询改写或重排阈值。

## 限制

- 仅演示：无登录、多租户、RBAC、API 鉴权。
- 仅解析 PDF 文本层，不做 OCR 或图片/音视频/表格结构化。
- 不训练/微调模型；不做 K8s、消息队列、Redis、分布式 BM25 或生产级监控。
- Markdown/TXT 没有物理页码，引用使用“章节路径 + 行号区间”。

## 许可证

仅用于教学与演示。
