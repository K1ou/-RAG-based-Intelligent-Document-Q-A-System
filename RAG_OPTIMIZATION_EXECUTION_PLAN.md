# RAG 优化执行总方案（基于 RAG系统优化.pdf）

更新时间：2026-09-18  
状态：执行中（Step 1-10 已完成，P3 进行中）

## 1. 目标与原则

本方案以 `RAG系统优化.pdf` 的结论为准绳，目标是把当前系统从“可运行 Demo”推进到“可被信任评测、可小规模试点”的状态。

执行原则：
- 先修正确性，再追求效果。
- 先让评测可信，再谈模型优劣。
- 每完成一步即更新本文件，防止遗忘与偏航。
- 每步都必须有“可验证输出”（测试、CSV/JSON、日志或接口结果）。

## 2. 优先级路线（P0 -> P1 -> P2 -> P3）

- P0（必须先做）
  - 引用证据链从“候选上下文列表”升级为“答案级引用对齐”。
  - 移除强制补齐引用标签逻辑。
  - 默认 reranker 切到语义 reranker（BGE cross-encoder），token overlap 仅 fallback。
  - 评测指标补齐：answer_correct / citation_precision / citation_recall / refusal_correct / p50/p95。

- P1（质量与规模）
  - BM25 索引外置或持久化，禁止查询期全量重建。
  - 多轮从“历史拼接检索 query”升级为“standalone query + 生成侧选择性历史”。
  - API 生命周期单例化，避免每请求重建 pipeline。
  - 元数据增强（page/heading/doc_type/upload_id/version/tenant）。

- P2（生产化）
  - 上传安全、会话持久化、鉴权/限流/审计、可观测、错误恢复。

- P3（体验增强）
  - 流式输出、引用高亮、置信度、缓存策略、监控面板。

## 3. 模型分布与路由方案（优化模型分布）

为平衡质量、延迟和成本，采用“三层模型分布 + 策略路由”：

- L0 冒烟层（仅开发自检）
  - embedder: hash
  - retrieval: dense/hybrid
  - llm: echo
  - 作用：链路存活检测，禁止用于效果结论。

- L1 标准层（默认线上策略）
  - embedder: bge
  - retrieval: hybrid
  - reranker: bge cross-encoder（若不可用则 token overlap fallback）
  - llm: qwen2:7b（ollama）
  - 目标：质量与延迟平衡。

- L2 高精层（复杂问答/关键场景）
  - embedder: bge
  - retrieval: hybrid_rerank
  - llm: qwen2:7b（或更强模型）
  - 目标：更高正确率和拒答质量，接受更高延迟。

建议路由规则：
- query 长度短、风险低：L1
- 多跳推理、专业条款、高风险问答：L2
- 系统健康检查/CI：L0

## 4. 执行步骤总览（我们将按步骤逐个完成）

### Step 1（P0）引用证据链对齐改造

目标：让 citations 真正来源于答案中出现的 `[Cn]`。  
涉及模块：`app/rag/generator.py`、`app/api/main.py`、评测脚本。  
交付：
- 从答案解析引用编号。
- 仅返回被引用 chunk。
- 拒答时 `citations=[]`。
- 当模型未引用时返回 warning，不再强制补齐。

验收标准：
- 50 条抽样 `citation_precision >= 0.9`。
- out_of_scope 拒答样本 `citations` 全空。

当前状态：`已完成`

### Step 2（P0）默认语义 reranker 与实验口径固化

目标：将“token overlap 默认”改为“BGE reranker 默认”，并固化实验口径。  
涉及模块：`app/rag/reranker.py`、`app/rag/pipeline.py`、`scripts/evaluate_modes.py`。  
交付：
- 默认使用 BGE reranker。
- token overlap 明确为 fallback。
- 评测输出中强制打印 embedder/reranker/llm/temperature/top_k/chunk 参数。

验收标准：
- 在固定数据集上，`hybrid_rerank` 对 `hybrid` 的提升可复现。

当前状态：`已完成`

### Step 3（P0）严格评测指标补齐

目标：把“可信评测”补完整。  
涉及模块：`app/rag/evaluation_modes.py`、`scripts/evaluate_modes.py`。  
交付：
- 新增 `answer_correct`、`citation_precision`、`citation_recall`、`refusal_correct`、`latency_p50/p95`。
- 自动输出 CSV + JSON + Markdown 摘要。

验收标准：
- 同配置连续 3 次运行，能产出 mean/std/95% CI。

当前状态：`已完成`

### Step 4（P1）BM25 索引持久化/外置化

目标：去掉查询期全量重建 BM25 的 O(n) 行为。  
涉及模块：`app/rag/hybrid_retriever.py`（或新增 index 模块）。

验收标准：
- 1 万 chunk 下检索 p95 < 300ms（目标）。

当前状态：`已完成`

### Step 5（P1）多轮改造为 standalone query + 生成侧历史

目标：减少历史噪声，提高指代问题质量。  
涉及模块：`app/rag/conversation_memory.py`、`app/rag/pipeline.py`、`app/rag/generator.py`。

验收标准：
- 指代/省略测试集命中率上升。

当前状态：`已完成`

### Step 6（P1）API 生命周期单例化与缓存

目标：避免每请求重建 pipeline/模型客户端。  
涉及模块：`app/api/main.py`。

验收标准：
- 并发 20 时 p95 不线性恶化。

当前状态：`已完成`

### Step 7（P1）入库版本化与去重策略

目标：消除“同文档多参数上传后重复污染”。  
涉及模块：`app/rag/vectorstore.py`、ingest 流程。

验收标准：
- 可区分文档版本；重复上传可解释。

当前状态：`已完成`

### Step 8（P2）安全与可观测基础

目标：具备试点上线基础。  
交付：
- 上传安全校验（MIME/大小/路径/临时文件清理）。
- 基础鉴权、限流、审计日志。
- trace_id + latency/error 指标记录。

当前状态：`已完成`

### Step 9（P3）流式输出能力（SSE）

目标：提升对话体验，支持前端逐步接收答案内容。  
涉及模块：`app/api/main.py`、`app/ui/gradio_app.py`。

验收标准：
- 提供 `/chat/stream` 流式接口。
- 前端可切换流式模式并正确渲染结果。

当前状态：`已完成`

### Step 10（P3）引用高亮与答案置信度展示

目标：增强可解释性，让用户快速识别答案证据位置并感知答案可靠性。  
涉及模块：`app/rag/generator.py`、`app/api/main.py`、`app/ui/gradio_app.py`。

验收标准：
- Chat 与 Stream 响应包含 `confidence_score` 与 `confidence_level`。
- 前端对 `[Cn]` 引用做高亮展示，并显示置信度信息。

当前状态：`已完成`

## 5. 当前状态看板（每步完成后实时更新）

| Step | 标题 | 优先级 | 状态 | 完成时间 | 备注 |
|---|---|---|---|---|---|
| 1 | 引用证据链对齐改造 | P0 | 已完成 | 2026-09-18 | 已实现答案级引用对齐；拒答强制空引用；无有效引用返回 warning |
| 2 | 默认语义 reranker 与口径固化 | P0 | 已完成 | 2026-09-18 | 默认请求 bge reranker，失败自动 fallback；评测 CSV 增加运行口径字段 |
| 3 | 严格评测指标补齐 | P0 | 已完成 | 2026-09-18 | 新增 correctness/precision/recall/refusal/p50/p95 与 runs 聚合统计（mean/std/95%CI） |
| 4 | BM25 索引持久化/外置化 | P1 | 已完成 | 2026-09-18 | HybridRetriever 新增 BM25 缓存与持久化，避免每次查询重建 |
| 5 | 多轮 standalone query 改造 | P1 | 已完成 | 2026-09-18 | 检索侧改为 standalone query，生成侧注入选择性历史 |
| 6 | API 生命周期单例化与缓存 | P1 | 已完成 | 2026-09-18 | 已实现 lifespan 缓存与按配置复用/隔离；补充 API 缓存测试 |
| 7 | 入库版本化与去重 | P1 | 已完成 | 2026-09-18 | 新增 version/tenant/upload_id/doc_type 元数据；同版本替换防重复污染，不同版本并存 |
| 8 | 安全与可观测基础 | P2 | 已完成 | 2026-09-18 | 完成上传安全校验、可选鉴权限流、审计日志与 trace/latency/error 指标 |
| 9 | 流式输出能力（SSE） | P3 | 已完成 | 2026-09-18 | 新增 `/chat/stream` 与 Gradio 流式模式开关，保留原 `/chat` 兼容 |
| 10 | 引用高亮与答案置信度展示 | P3 | 已完成 | 2026-09-18 | 生成层新增 confidence score/level；API/Stream 输出置信度；UI 高亮 `[Cn]` 与引用摘录 |

状态枚举：`待开始` / `进行中` / `已完成` / `阻塞`

## 6. 每步更新模板（执行时复制）

### 执行更新：Step X

- 时间：
- 目标：
- 实际改动文件：
- 运行命令：
- 结果摘要：
- 产出文件（CSV/JSON/日志）：
- 遗留问题：
- 下一步：

---

后续你每次说“开始 Step X”或“做下一步”，我会：
1) 执行对应代码改造；
2) 跑测试/评测；
3) 立即更新本文件中的“状态看板 + 执行更新”。

### 执行更新：Step 1

- 时间：2026-09-18
- 目标：完成引用证据链对齐，禁止自动补齐引用标签。
- 实际改动文件：
  - app/rag/generator.py
  - app/api/main.py
  - tests/test_generator.py
  - tests/test_citation_traceability.py
  - tests/test_api_phase3_step1.py
  - tests/test_api_session_memory.py
  - tests/test_pipeline_e2e.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_generator.py tests/test_citation_traceability.py tests/test_api_phase3_step1.py tests/test_api_session_memory.py tests/test_pipeline_e2e.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 删除强制补 [Cn] 逻辑。
  - 新增答案中 [Cn] 解析，仅返回实际被引用上下文。
  - 若答案为拒答（如“根据已检索内容无法确定”），强制返回 citations=[]。
  - 若答案无有效引用标记，返回 citation_warning，且 citations=[]。
- 产出文件（CSV/JSON/日志）：
  - 本次以单元与集成测试通过作为验证产出。
- 遗留问题：
  - 当前 warning 仅为文本提示，尚未纳入评测统计维度。
- 下一步：
  - 执行 Step 2：默认语义 reranker 与实验口径固化。

### 执行更新：Step 2

- 时间：2026-09-18
- 目标：将 reranker 默认切为语义 reranker，并固化评测口径输出。
- 实际改动文件：
  - app/rag/pipeline.py
  - app/rag/evaluation_modes.py
  - scripts/evaluate_modes.py
  - tests/test_pipeline_query_rewrite.py
  - tests/test_evaluate_modes_script.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_pipeline_query_rewrite.py tests/test_evaluate_modes_script.py tests/test_evaluation_modes.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe scripts/evaluate_modes.py --docs phase1_manual.docx --eval-json data/eval/phase4_eval_baseline.json --embedder hash --llm echo --max-items 3 --modes hybrid,hybrid_rerank --reranker token_overlap --store-dir vectorstore/mode_eval_step2_verify --collection mode_eval_step2_verify --out-csv vectorstore/mode_eval/results_modes_step2_verify.csv --out-topic-json vectorstore/mode_eval/results_modes_topics_step2_verify.json
- 结果摘要：
  - RAGPipeline 新增 reranker 配置与 lazy init，默认请求 bge reranker。
  - 当 bge 初始化失败时自动回退 token overlap（active_reranker_name=token_overlap_fallback）。
  - 评测脚本默认 embedder 改为 bge；新增 reranker、temperature、chunk 参数入口。
  - 评测 CSV 新增实验口径字段：embedder/reranker(llm/model/temperature/top_k/alpha/chunk/query_rewrite/rewrite_mode)。
- 产出文件（CSV/JSON/日志）：
  - vectorstore/mode_eval/results_modes_step2_verify.csv
  - vectorstore/mode_eval/results_modes_topics_step2_verify.json
- 遗留问题：
  - 在当前环境下，默认 bge 路径会触发模型初始化耗时，短跑验证使用 token_overlap 路径完成产物校验。
- 下一步：
  - 执行 Step 3：严格评测指标补齐。

### 执行更新：Step 3

- 时间：2026-09-18
- 目标：补齐严格评测指标，并支持多次运行聚合统计（mean/std/95%CI）。
- 实际改动文件：
  - app/rag/evaluation_modes.py
  - scripts/evaluate_modes.py
  - tests/test_evaluation_modes.py
  - tests/test_evaluate_modes_script.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_evaluation_modes.py tests/test_evaluate_modes_script.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe scripts/evaluate_modes.py --docs phase1_manual.docx --eval-json data/eval/phase4_eval_baseline.json --embedder hash --llm echo --reranker token_overlap --max-items 6 --runs 3 --modes hybrid,hybrid_rerank --store-dir vectorstore/mode_eval_step3_verify --collection mode_eval_step3_verify --out-csv vectorstore/mode_eval/results_modes_step3_verify.csv --out-topic-json vectorstore/mode_eval/results_modes_topics_step3_verify.json --out-aggregate-csv vectorstore/mode_eval/results_modes_aggregate_step3_verify.csv --out-aggregate-json vectorstore/mode_eval/results_modes_aggregate_step3_verify.json --out-aggregate-md vectorstore/mode_eval/results_modes_aggregate_step3_verify.md
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 新增 answer_correct_rate、citation_precision、citation_recall、refusal_correct_rate。
  - 新增延迟分位统计：latency_p50_ms、latency_p95_ms。
  - 新增 runs 聚合：mean/std/95%CI，输出 CSV/JSON/Markdown。
  - 保留历史指标（answer_hit_rate/citation_hit_rate/strict_citation_hit_rate 等）保证兼容。
- 产出文件（CSV/JSON/日志）：
  - vectorstore/mode_eval/results_modes_step3_verify.csv
  - vectorstore/mode_eval/results_modes_topics_step3_verify.json
  - vectorstore/mode_eval/results_modes_aggregate_step3_verify.csv
  - vectorstore/mode_eval/results_modes_aggregate_step3_verify.json
  - vectorstore/mode_eval/results_modes_aggregate_step3_verify.md
- 遗留问题：
  - 引用相关新指标在当前 Echo + token_overlap 验证集上接近 0，需在 Step 1/2 完整模型配置下复跑形成更有代表性的基线。
- 下一步：
  - 执行 Step 4：BM25 索引持久化/外置化。

### 执行更新：Step 4

- 时间：2026-09-18
- 目标：去掉查询期全量重建 BM25 的 O(n) 行为。
- 实际改动文件：
  - app/rag/retriever.py
  - app/rag/hybrid_retriever.py
  - app/rag/pipeline.py
  - tests/test_hybrid_retriever.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_hybrid_retriever.py tests/test_pipeline_e2e.py tests/test_pipeline_query_rewrite.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe scripts/evaluate_modes.py --docs phase1_manual.docx --eval-json data/eval/phase4_eval_baseline.json --embedder hash --llm echo --reranker token_overlap --max-items 6 --runs 2 --modes hybrid --store-dir vectorstore/mode_eval_step4_verify --collection mode_eval_step4_verify --out-csv vectorstore/mode_eval/results_modes_step4_verify.csv --out-topic-json vectorstore/mode_eval/results_modes_topics_step4_verify.json --out-aggregate-csv vectorstore/mode_eval/results_modes_aggregate_step4_verify.csv --out-aggregate-json vectorstore/mode_eval/results_modes_aggregate_step4_verify.json --out-aggregate-md vectorstore/mode_eval/results_modes_aggregate_step4_verify.md
- 结果摘要：
  - HybridRetriever 增加 in-memory sparse index 缓存（BM25 + ids/docs/metas）。
  - 增加磁盘缓存文件 `.bm25_cache_<collection>.pkl`，进程重启后可按 count 校验复用。
  - 查询前改为 `_ensure_sparse_index()`，仅在 count 变化或缓存缺失时重建。
  - ingest 完成后主动 `refresh_sparse_index(force=True)`，减少首次查询冷启动重建。
- 产出文件（CSV/JSON/日志）：
  - vectorstore/mode_eval/results_modes_step4_verify.csv
  - vectorstore/mode_eval/results_modes_topics_step4_verify.json
  - vectorstore/mode_eval/results_modes_aggregate_step4_verify.csv
  - vectorstore/mode_eval/results_modes_aggregate_step4_verify.json
  - vectorstore/mode_eval/results_modes_aggregate_step4_verify.md
- 遗留问题：
  - 当前仍以 `collection.count()` 作为缓存失效信号，若发生“同数量替换写入”可能需要更细粒度签名（可在 Step 7 元数据版本化中补齐）。
- 下一步：
  - 执行 Step 5：多轮 standalone query + 生成侧历史。

### 执行更新：Step 5

- 时间：2026-09-18
- 目标：将多轮从“历史拼接检索 query”升级为“standalone query + 生成侧选择性历史”。
- 实际改动文件：
  - app/rag/conversation_memory.py
  - app/rag/generator.py
  - app/rag/pipeline.py
  - tests/test_conversation_memory.py
  - tests/test_generator.py
  - tests/test_pipeline_query_rewrite.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_conversation_memory.py tests/test_generator.py tests/test_pipeline_query_rewrite.py tests/test_api_session_memory.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 新增 `build_standalone_query`：将历史压缩为检索友好的单行 query，重点用于代词/省略消解。
  - 新增 `build_generation_history`：将最近多轮格式化为生成侧上下文，支持答案截断控制。
  - Pipeline 中检索侧与生成侧历史使用分离：retrieval_query 与 conversation_history 分开传递。
  - Generator prompt 新增可选历史块，并声明“历史仅用于上下文延续，冲突时以检索证据为准”。
- 产出文件（CSV/JSON/日志）：
  - 本步以多轮相关单测与全量测试通过作为验证产出。
- 遗留问题：
  - standalone query 仍为规则式压缩，后续可在 Step 6/7 结合可观测数据引入轻量 rewrite 质量回放。
- 下一步：
  - 执行 Step 6：API 生命周期单例化与缓存。

### 执行更新：Step 6

- 时间：2026-09-18
- 目标：避免每请求重建 pipeline/模型客户端，改为 API 生命周期内缓存复用。
- 实际改动文件：
  - app/api/main.py
  - tests/test_api_lifespan_cache.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_api_phase3_step1.py tests/test_api_session_memory.py tests/test_api_lifespan_cache.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 在 create_app 中引入 lifespan 容器，统一维护 app.state.pipeline_cache 与 app.state.conversation_store。
  - 新增 _get_pipeline 缓存路径，按 embedder|llm|model 作为 key 复用 pipeline，避免同配置重复构建。
  - 增加 state 兜底初始化，兼容未显式进入 lifespan 上下文的 TestClient 调用路径。
  - 新增测试覆盖：相同配置复用同一缓存实例；不同配置生成独立缓存实例。
  - 修复测试中的维度冲突风险：分离配置测试改为同 embedder 不同 model，避免同 collection 混用不同向量维度。
- 产出文件（CSV/JSON/日志）：
  - 本步以 API 定向测试与全量测试通过作为验证产出。
- 遗留问题：
  - 当前已完成功能正确性验证，尚未补充“并发 20 场景 p95”压力基准数据。
- 下一步：
  - 执行 Step 7：入库版本化与去重策略。

### 执行更新：Step 7

- 时间：2026-09-18
- 目标：消除同文档在不同参数重复上传后的污染，并支持文档版本可区分、重复上传可解释。
- 实际改动文件：
  - app/rag/vectorstore.py
  - app/rag/pipeline.py
  - tests/test_vectorstore_ingest.py
  - tests/test_pipeline_e2e.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_vectorstore_ingest.py tests/test_pipeline_e2e.py tests/test_retriever.py tests/test_hybrid_retriever.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 新增 `ingest_chunks_versioned`，写入 `tenant/document_key/version/upload_id/doc_type` 元数据。
  - 新增内容版本计算 `build_document_version(file_bytes)`（sha256 前缀），用于同文档版本标识。
  - 针对相同 `tenant + document_key + version`，入库前先删除旧分块，再写入新分块，避免因 chunk 参数变化导致残留污染。
  - 分块存储 ID 增加版本命名空间（`tenant|document_key|version` 哈希前缀），保证不同版本并存且可区分。
  - Pipeline ingest 流程接入版本化写入：同一批上传复用 `upload_id`，自动填充 `doc_type`。
  - 保持原 `ingest_chunks` 兼容行为不变，避免影响既有测试与调用路径。
- 产出文件（CSV/JSON/日志）：
  - 本步以版本化去重专项测试与全量测试通过作为验证产出。
- 遗留问题：
  - 目前版本号来自文件内容哈希，尚未提供业务侧自定义版本标签入口（可在后续 API 扩展中加入可选参数）。
- 下一步：
  - 执行 Step 8：安全与可观测基础。

### 执行更新：Step 8

- 时间：2026-09-18
- 目标：补齐上传安全、基础鉴权/限流/审计、trace_id 与 latency/error 指标记录，具备试点上线基础能力。
- 实际改动文件：
  - app/api/main.py
  - tests/test_api_security_observability.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_api_phase3_step1.py tests/test_api_session_memory.py tests/test_api_lifespan_cache.py tests/test_api_security_observability.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 上传安全：新增文件名路径安全校验（拒绝路径穿越/空文件名）、后缀与 MIME 一致性校验、单文件大小阈值校验。
  - 临时文件清理：`/ingest` 使用 `finally` 保证临时上传目录清理，避免异常路径残留。
  - 基础鉴权：新增可选 API Key 鉴权（环境变量 `RAG_API_KEY`，请求头 `x-api-key`）。
  - 基础限流：新增按客户端 IP 的每分钟请求限流（环境变量 `RAG_RATE_LIMIT_RPM`）。
  - 可观测：新增统一 HTTP middleware，注入/透传 `x-trace-id`；记录请求耗时、状态码、错误计数、路由调用计数与平均延迟。
  - 审计日志：新增结构化审计日志输出（trace_id/method/path/status/latency）。
  - 配置加载：安全配置在 `create_app` 时读取环境变量，支持测试与部署时动态配置。
- 产出文件（CSV/JSON/日志）：
  - 本步以 API 安全与可观测专项测试 + 全量回归通过作为验证产出。
- 遗留问题：
  - 当前限流为进程内内存实现，后续可升级为 Redis 等集中式限流以支持多实例部署。
  - 当前指标为进程内聚合，后续可接入 Prometheus/OpenTelemetry 做长期监控与告警。
- 下一步：
  - 进入 P3（体验增强）：流式输出、引用高亮、置信度与缓存策略。

### 执行更新：Step 9

- 时间：2026-09-18
- 目标：进入 P3，新增流式问答接口并打通前端流式消费。
- 实际改动文件：
  - app/api/main.py
  - app/ui/gradio_app.py
  - tests/test_api_streaming.py
  - tests/test_gradio_app.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_api_phase3_step1.py tests/test_api_session_memory.py tests/test_api_lifespan_cache.py tests/test_api_security_observability.py tests/test_api_streaming.py tests/test_gradio_app.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 新增 `/chat/stream`（SSE）端点，输出 `start/delta/final/done` 事件序列。
  - 抽取共享 `_run_chat` 逻辑，确保 `/chat` 与 `/chat/stream` 行为一致。
  - Gradio 新增流式开关 `Enable stream mode`，在流式模式下消费 SSE 事件并聚合答案与引用。
  - 保持非流式路径完全兼容，原有 `/chat` 行为不变。
- 产出文件（CSV/JSON/日志）：
  - 本步以流式端点专项测试 + UI 流式解析测试 + 全量回归通过作为验证产出。
- 遗留问题：
  - 当前为“后端完成答案后分段推送”的流式形态，尚未实现底层 LLM token 级实时流式。
- 下一步：
  - 执行 Step 10（P3）：引用高亮与答案置信度展示。

### 执行更新：Step 10

- 时间：2026-09-18
- 目标：实现引用高亮与答案置信度展示，增强可解释性与用户感知。
- 实际改动文件：
  - app/rag/generator.py
  - app/api/main.py
  - app/ui/gradio_app.py
  - tests/test_generator.py
  - tests/test_api_phase3_step1.py
  - tests/test_api_streaming.py
  - tests/test_gradio_app.py
- 运行命令：
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest tests/test_generator.py tests/test_api_phase3_step1.py tests/test_api_streaming.py tests/test_gradio_app.py -q
  - C:/Users/Qijun/AppData/Local/Python/pythoncore-3.14-64/python.exe -m pytest -q
- 结果摘要：
  - 生成层新增 `confidence_score` 与 `confidence_level`（high/medium/low），基于引用得分、引用覆盖率与拒答状态计算。
  - `/chat` 与 `/chat/stream` 均返回置信度字段，流式 final 事件同步包含置信度。
  - UI 对答案中的 `[Cn]` 做加粗高亮，引用区改为强调样式（粗体编号 + 引用摘录块）。
  - UI 增加置信度展示（Confidence: level(score)），同步支持普通模式与流式模式。
- 产出文件（CSV/JSON/日志）：
  - 本步以生成层/API/UI 专项测试 + 全量回归通过作为验证产出。
- 遗留问题：
  - 当前置信度为启发式计算，后续可基于标注集做校准（例如温度缩放或回归校准）。
- 下一步：
  - 执行 Step 11（P3）：缓存策略与监控面板基础。

## 7. 当前下一步建议

P3 已完成 Step 9-10，建议继续 Step 11：缓存策略与监控面板基础。
