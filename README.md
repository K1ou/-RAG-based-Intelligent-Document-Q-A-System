# RAG-based-Intelligent-Document-Q-A-System

A RAG (Retrieval-Augmented Generation) document Q&A system built for Chinese-language scenarios. It supports PDF/Word document upload, semantic chunking, vector retrieval, hybrid retrieval, re-ranking, query rewriting, multi-turn conversation memory, and citation tracing.

The goal of this project is to provide a runnable, reproducible, and quantitatively evaluable end-to-end demo that can serve as a foundation for further engineering work.

## 1. Overview and Features

Implemented capabilities:

- Document parsing: supports `.pdf` and `.docx`
- Semantic chunking: configurable `chunk_size` and `chunk_overlap`
- Embedding and storage: Hash/BGE embeddings with Chroma persistence
- Retrieval strategies: `dense`, `hybrid` (Dense + BM25), and `hybrid_rerank`
- Query rewriting: rule-based rewriting and LLM rewriting (switchable)
- Generation and traceability: answers return structured citations containing `index/score/quote_excerpt`
- Multi-turn conversation: history is managed per `session_id` and used in subsequent retrieval
- API service: `/health`, `/ingest`, `/chat`
- Frontend demo: Gradio interface for upload and Q&A
- Containerization: `Dockerfile` + `docker-compose.yml` to start the API and UI with one command

## 2. Architecture

```mermaid
flowchart LR
	U[User] --> UI[Gradio UI]
	UI --> API[FastAPI /chat /ingest /health]

	API --> PARSER[PDF/DOCX Parser]
	PARSER --> CHUNK[Chunker]
	CHUNK --> EMBED[Embedder Hash/BGE]
	EMBED --> VS[(Chroma Vector Store)]

	API --> RETRIEVE[Retriever Dense/Hybrid]
	RETRIEVE --> RERANK[Reranker]
	API --> REWRITE[Query Rewriter Rule/LLM]
	API --> MEMORY[Session Memory]

	VS --> RETRIEVE
	RETRIEVE --> PROMPT[Prompt Builder]
	RERANK --> PROMPT
	PROMPT --> LLM[Ollama Qwen2:7b or Echo]
	LLM --> RESP[Answer + Citations]
	RESP --> UI
```

## 3. Tech Stack

| Component | Choice |
|---|---|
| Language | Python 3.11+ |
| RAG orchestration | Custom pipeline + LangChain Text Splitters |
| Vector store | Chroma |
| Sparse retrieval | rank-bm25 |
| Embedding model | BAAI/bge-small-zh-v1.5 (optional) |
| Re-ranking | TokenOverlapReranker (current) / BGE Reranker (reserved) |
| Parsing | PyMuPDF + python-docx |
| Backend | FastAPI + Uvicorn |
| Frontend | Gradio |
| LLM inference | Ollama (qwen2:7b) |
| Deployment | Docker + Docker Compose |

## 4. Quick Start

### 4.1 Requirements

- Windows 10/11 (or Linux/macOS)
- Python 3.11+
- Git
- Ollama (local model inference)
- Docker Desktop (for containerized runs)

### 4.2 Install dependencies

```powershell
cd D:\vscode项目\RAG-based-Intelligent-Document-Q-A-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4.3 Prepare a local model (optional, for a real LLM)

```powershell
ollama pull qwen2:7b
ollama run qwen2:7b
```

### 4.4 Run locally (without Docker)

Start the API:

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Start the UI in a new terminal:

```powershell
python scripts/run_ui.py --api-base-url http://127.0.0.1:8000 --host 127.0.0.1 --port 7860
```

Access:

- API docs: http://127.0.0.1:8000/docs
- UI: http://127.0.0.1:7860

### 4.5 Run with Docker

```powershell
docker compose up --build
```

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

Stop:

```powershell
docker compose down
```

Common Windows issue: if you get a `docker_engine` named-pipe connection error, the Docker daemon is usually not running or WSL is not installed.

## 5. API Examples

### 5.1 Health

```bash
curl http://127.0.0.1:8000/health
```

### 5.2 Ingest

```bash
curl -X POST http://127.0.0.1:8000/ingest \
	-F "files=@phase1_manual.docx" \
	-F "chunk_size=500" \
	-F "chunk_overlap=50" \
	-F "embedder=hash"
```

### 5.3 Chat

The sample question below is in Chinese ("How many days of annual leave does the company policy provide per year?") because the sample document and the target use case are Chinese.

```bash
curl -X POST http://127.0.0.1:8000/chat \
	-H "Content-Type: application/json" \
	-d '{
		"question": "公司请假制度每年有多少天年假？",
		"top_k": 5,
		"embedder": "hash",
		"llm": "echo",
		"retrieval_mode": "hybrid_rerank",
		"query_rewrite": true,
		"rewrite_mode": "rule",
		"use_session_memory": true,
		"session_id": "demo-session"
	}'
```

## 6. Results

### 6.1 Current verification results (text summary)

Core verification results are recorded as text at this stage, with no dependency on screenshots:

- Service availability: the API and UI start and are reachable (ports 8000/7860).
- Document ingestion: PDF/DOCX upload, chunking, and persistent vector storage are supported.
- Q&A pipeline: dense/hybrid/hybrid_rerank retrieval, query rewriting, multi-turn session memory, and citation tracing are supported.
- Citation quality: the `strict_citation_hit_rate` metric is supported (strict match on `source_file` + `source_location`).
- Evaluation conclusions:
	- 10-sample set: Ollama achieves a higher answer_hit_rate than Echo in `hybrid` and `hybrid_rerank`.
	- 60-sample set: Ollama achieves a clearly higher answer_hit_rate than Echo in all three modes and refuses out-of-scope questions better; the trade-off is that average latency rises from milliseconds to seconds.

### 6.2 Measured test data (current stage)

The data below comes from locally executed tests using `phase1_manual.docx` and 2 Q&A samples, with `top_k=5`, `embedder=hash`, and `llm=echo`.

| Configuration | Samples | Top-5 hit rate | Avg. response time (ms) |
|---|---:|---:|---:|
| dense | 2 | 1.0000 | 4.74 |
| hybrid | 2 | 1.0000 | 6.35 |
| hybrid_rerank | 2 | 1.0000 | 5.41 |

Notes:

- These are small-sample smoke-test figures used to confirm the pipeline works; they do not represent the performance ceiling.
- Phase 4 will expand the evaluation set to 50-100 samples to produce more stable accuracy, hallucination, and latency metrics.

Phase 4 Step 2 added the following metrics and artifacts:

- strict_citation_hit_rate (strict match on source_file + source_location)
- Per-topic statistics JSON (annual_leave / probation_rule / out_of_scope)
- Result files:
	- vectorstore/mode_eval/results_modes.csv
	- vectorstore/mode_eval/results_modes_topics.json

Phase 4 Step 3 completed the Ollama comparison evaluation (qwen2:7b):

- Comparison files:
	- vectorstore/mode_eval/results_modes_echo.csv
	- vectorstore/mode_eval/results_modes_ollama.csv
- Summary:
	- On the current 10 samples, Ollama has a higher answer_hit_rate than Echo in `hybrid` and `hybrid_rerank`.
	- strict_citation_hit_rate is 0.8000 for both model types.
	- Ollama clearly improves refusal-related metrics in out-of-scope scenarios (lower hallucination_proxy_rate).
	- The cost is significantly higher latency (milliseconds -> seconds).

Phase 4 Step 4 completed the expanded 60-sample evaluation:

- Result files:
	- vectorstore/mode_eval/results_modes_echo_60.csv
	- vectorstore/mode_eval/results_modes_ollama_60.csv
	- vectorstore/mode_eval/results_modes_topics_ollama_60.json
- Key conclusions:
	- On the 60 samples, Ollama's answer_hit_rate is significantly higher than Echo's in all three modes.
	- strict_citation_hit_rate is the same for both model types (0.7000).
	- Ollama reduces hallucination_proxy_rate from 1.0000 to 0.0000, at the cost of an average latency of about 3.5s-4.3s.

## 7. Project Structure

```text
RAG-based-Intelligent-Document-Q-A-System/
	app/
		api/
			main.py
		rag/
			parser.py
			chunker.py
			embeddings.py
			vectorstore.py
			retriever.py
			hybrid_retriever.py
			reranker.py
			query_rewriter.py
			generator.py
			conversation_memory.py
			evaluation.py
			pipeline.py
		ui/
			gradio_app.py
	scripts/
		check_env.py
		ingest.py
		chat_cli.py
		evaluate_chunk_params.py
		run_ui.py
	Dockerfile
	docker-compose.yml
	requirements.txt
```

## 8. Development and Testing

Common test commands:

```powershell
python -m pytest -q tests/test_parser.py
python -m pytest -q tests/test_api_phase3_step1.py
python -m pytest -q tests/test_gradio_app.py
python -m pytest -q tests/test_docker_assets.py
```

Parameter experiment command:

```powershell
python scripts/evaluate_chunk_params.py \
	--docs phase1_manual.docx \
	--eval-json your_eval_dataset.json \
	--chunk-sizes 300,500,800 \
	--overlaps 0,50,100 \
	--top-k 5 \
	--embedder hash \
	--workspace-store-dir vectorstore/chunk_param_eval \
	--out-csv vectorstore/chunk_param_eval/results.csv
```

## 9. Current Status

- Phase 1: complete
- Phase 2: complete (hybrid retrieval, re-ranking, query rewriting, chunk-parameter experiments)
- Phase 3: complete (API, citation tracing, multi-turn memory, Gradio, Docker)
- Phase 4: in progress (Steps 1-4 done: mode baselines + strict citation hit rate + per-topic grouping + Ollama comparison + 60-sample expanded evaluation)

## 10. Roadmap

- Run the full evaluation set with BGE embeddings + BGE Reranker
- Add scripts for automatic evaluation of citation accuracy and hallucination rate
- Add streaming output and chat history display in the frontend
- Add pluggable support for production vector stores such as Milvus/pgvector
- Add monitoring, caching, and concurrency load testing
