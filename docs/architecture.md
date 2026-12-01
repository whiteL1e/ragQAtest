# 架构说明

## 数据流

### 文档入库

1. `DocumentService.upload` 校验扩展名与 20MB 大小上限，把文件保存到 `UPLOAD_DIR/{uuid}{ext}`。
2. `IngestionPipeline` 计算文件 SHA-256：重复文件直接返回 `duplicate`；`replace_doc_id` 用于先删后入。
3. 解析器按类型提取文本与元数据：
   - TXT：`charset-normalizer` 检测编码，回退 UTF-8/GB18030。
   - Markdown：ATX/Setext 标题构建 `heading_path`，代码块整体保护。
   - PDF：PyMuPDF 逐页提取，移除重复页眉与纯页码行。
4. 清洗：NFC、统一换行、去控制字符、压缩空行、合并硬换行（代码块与标题除外）。
5. 分块：目标 500 字、250–700 弹性、80 字重叠且落在句末标点；PDF 不跨页；过短块并入前块，整篇短文保留为单块。
6. 去重：文件级 SHA-256；文档内 `content_hash` 去重；跨文档重复块保留并计数。
7. 单个 SQLite 事务写 `documents` 与 `chunks`；SQLite 是唯一事实源。
8. `IndexPipeline` 批量编码 dense（BGE-M3）与 sparse（jieba + BM25），写入 Qdrant（批量 64、`wait=True`）。
9. 精确匹配通道是进程内索引；通过上传 API 入库会即时刷新，使用 `scripts/ingest_corpus.py` 批量入库后需重启后端才能加载新块。

### 检索

1. `QueryRewriter` 结合最近 6 轮历史改写问题并分类；LLM 不可用时使用启发式规则。
2. `QueryRouter` 按类型给出通道权重；chitchat 跳过检索。
3. 对改写查询与 `sub_queries` 分别执行 dense / sparse / exact 三路召回。
4. `rrf_fuse` 用 `w = Σ weight/(60+rank)` 融合并保留 top-20。
5. `Reranker` 用 `bge-reranker-v2-m3` 打分，取 top-5。
6. `ContextBuilder` 在 4000 字预算内编号 `[1..n]`，必要时补充同文档相邻块。

### 生成与引用

1. 检索为空或最高重排分低于 `RERANK_SCORE_THRESHOLD` → 直接拒答，不调用 LLM。
2. 无 LLM Key / `LLM_MODE=extractive` → 从 top-3 块中选出与问题词重叠最高的句子并逐句附引用，`mode=extractive`。
3. LLM 流式回答；系统提示硬约束“只可使用 `<context>`、每句标注 `[n]`、证据不足输出 `INSUFFICIENT_EVIDENCE`”。
4. `citations.validate` 删除越界编号；非拒答但无有效引用时替换为拒答文案并置 `refused=true`。

## 分层

| 层 | 模块 | 职责 |
| --- | --- | --- |
| API | `app/api` | 路由、SSE、依赖注入、错误映射 |
| Service | `app/services` | 会话/文档/聊天编排、依赖容器 |
| RAG | `app/rag` | 检索、融合、重排、生成、索引 |
| Ingest | `app/ingest` | 解析、清洗、分块、去重、入库 |
| LLM | `app/llm` | OpenAI 兼容客户端与提示词 |
| Core | `app/core` | 配置、日志、异常、中间件 |
| DB | `app/db` | SQLAlchemy 模型、仓储、引擎 |

## 数据模型

- `documents`：文件元数据、SHA-256、状态（indexed/failed/deleted）。
- `chunks`：正文、内容哈希、来源文件、页码/行号、章节路径、字符区间；`doc_id` 外键级联删除。
- `sessions` / `messages`：会话与消息，消息保存引用 JSON 与检索摘要。

Qdrant 中的 point id 为 `uuid5(NAMESPACE_URL, "{doc_sha256}:{chunk_index}:{content_hash}")`，payload 包含 `doc_id/chunk_id/source_file/file_type/page_no/line_start/line_end/heading_path/text/content_hash`。

## 降级策略

- Qdrant 不可用：启动成功但健康检查为 `degraded`；文档仍写入 SQLite，索引失败会标记 `failed`，恢复后可 reindex。
- LLM 不可用：自动切换到 extractive 模式，仍保证引用来自本次上下文。
- 重排模型不可用：由 fake/测试注入；生产环境缺少模型时启动日志会记录错误，健康检查保持 degraded。
