from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Literal
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.rag.conversation_memory import InMemoryConversationStore
from app.rag.pipeline import EchoLLMClient, RAGPipeline


LOGGER = logging.getLogger("rag.api")

ALLOWED_SUFFIXES = {".pdf", ".docx"}
ALLOWED_MIME_BY_SUFFIX: dict[str, set[str]] = {
    ".pdf": {"application/pdf", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    embedder: Literal["hash", "bge"] = "hash"
    llm: Literal["echo", "ollama"] = "echo"
    model: str = "qwen2:7b"
    retrieval_mode: Literal["dense", "hybrid", "hybrid_rerank"] = "dense"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    query_rewrite: bool = False
    rewrite_mode: Literal["rule", "llm"] = "rule"
    use_session_memory: bool = False
    session_id: str | None = None
    history_turn_limit: int = Field(default=4, ge=1, le=20)


class CitationResponse(BaseModel):
    index: int
    chunk_id: str
    source_file: str
    source_location: str
    score: float
    quote_excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    citation_warning: str | None = None
    confidence_score: float = 0.0
    confidence_level: str = "low"


class IngestResponse(BaseModel):
    inserted_chunks: int
    collection_count: int
    files: list[str]


def _resolve_safe_filename(raw_name: str) -> str:
    name = raw_name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Empty filename is not allowed")
    if "/" in name or "\\" in name:
        raise HTTPException(status_code=400, detail=f"Invalid filename path: {raw_name}")
    normalized = Path(name).name
    if normalized != name or ".." in normalized:
        raise HTTPException(status_code=400, detail=f"Invalid filename path: {raw_name}")
    return normalized


def _require_api_key(request: Request) -> None:
    config: dict[str, object] = request.app.state.security_config
    api_key = str(config.get("api_key", "")).strip()
    if not api_key:
        return
    provided = request.headers.get("x-api-key", "").strip()
    if not provided or provided != api_key:
        raise HTTPException(status_code=401, detail="Unauthorized")


def _enforce_rate_limit(request: Request) -> None:
    config: dict[str, object] = request.app.state.security_config
    rate_limit_rpm = int(config.get("rate_limit_rpm", 0))
    if rate_limit_rpm <= 0:
        return
    if request.url.path == "/health":
        return

    now = time.time()
    minute_bucket = int(now // 60)
    client_host = request.client.host if request.client else "unknown"
    key = f"{client_host}:{minute_bucket}"

    buckets: dict[str, int] = request.app.state.rate_limit_buckets
    buckets[key] = buckets.get(key, 0) + 1
    if buckets[key] > rate_limit_rpm:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    stale_prefix = f"{client_host}:{minute_bucket - 2}"
    if stale_prefix in buckets:
        del buckets[stale_prefix]


def _observe_request(
    request: Request,
    *,
    trace_id: str,
    status_code: int,
    latency_ms: float,
) -> None:
    metrics: dict[str, object] = request.app.state.metrics
    total_requests = int(metrics.get("total_requests", 0)) + 1
    total_errors = int(metrics.get("total_errors", 0)) + (1 if status_code >= 400 else 0)
    total_latency_ms = float(metrics.get("total_latency_ms", 0.0)) + latency_ms
    route_key = f"{request.method} {request.url.path}"
    route_counts = metrics.get("route_counts", {})
    if isinstance(route_counts, dict):
        route_counts[route_key] = int(route_counts.get(route_key, 0)) + 1

    metrics["total_requests"] = total_requests
    metrics["total_errors"] = total_errors
    metrics["total_latency_ms"] = total_latency_ms
    metrics["avg_latency_ms"] = total_latency_ms / total_requests if total_requests > 0 else 0.0
    metrics["route_counts"] = route_counts

    LOGGER.info(
        "audit trace_id=%s method=%s path=%s status=%s latency_ms=%.2f",
        trace_id,
        request.method,
        request.url.path,
        status_code,
        latency_ms,
    )


def create_app(store_dir: str = "vectorstore/chroma_api", collection: str = "rag_docs") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline_cache = {}
        app.state.conversation_store = InMemoryConversationStore()
        app.state.rate_limit_buckets = {}
        app.state.security_config = {
            "max_upload_bytes": int(os.getenv("RAG_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            "rate_limit_rpm": int(os.getenv("RAG_RATE_LIMIT_RPM", "120")),
            "api_key": os.getenv("RAG_API_KEY", "").strip(),
        }
        app.state.metrics = {
            "total_requests": 0,
            "total_errors": 0,
            "total_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
            "route_counts": {},
        }
        yield
        app.state.pipeline_cache.clear()

    app = FastAPI(title="RAG Document QA API", version="0.1.0", lifespan=lifespan)
    if not hasattr(app.state, "pipeline_cache"):
        app.state.pipeline_cache = {}
    if not hasattr(app.state, "conversation_store"):
        app.state.conversation_store = InMemoryConversationStore()
    if not hasattr(app.state, "rate_limit_buckets"):
        app.state.rate_limit_buckets = {}
    if not hasattr(app.state, "security_config"):
        app.state.security_config = {
            "max_upload_bytes": int(os.getenv("RAG_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
            "rate_limit_rpm": int(os.getenv("RAG_RATE_LIMIT_RPM", "120")),
            "api_key": os.getenv("RAG_API_KEY", "").strip(),
        }
    if not hasattr(app.state, "metrics"):
        app.state.metrics = {
            "total_requests": 0,
            "total_errors": 0,
            "total_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
            "route_counts": {},
        }

    @app.middleware("http")
    async def auth_rate_limit_trace(request: Request, call_next):
        trace_id = request.headers.get("x-trace-id", "").strip() or uuid.uuid4().hex
        started = time.perf_counter()
        status_code = 500

        try:
            _require_api_key(request)
            _enforce_rate_limit(request)
            response = await call_next(request)
            status_code = response.status_code
        except HTTPException as exc:
            status_code = exc.status_code
            response = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        except Exception:
            status_code = 500
            response = JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

        response.headers["x-trace-id"] = trace_id
        latency_ms = (time.perf_counter() - started) * 1000
        _observe_request(request, trace_id=trace_id, status_code=status_code, latency_ms=latency_ms)
        return response

    def _build_pipeline(embedder: str, llm_mode: str, model: str) -> RAGPipeline:
        llm_client = EchoLLMClient() if llm_mode == "echo" else None
        return RAGPipeline(
            persist_directory=store_dir,
            collection_name=collection,
            embedder_name=embedder,
            llm_client=llm_client,
            llm_model=model,
        )

    def _get_pipeline(embedder: str, llm_mode: str, model: str) -> RAGPipeline:
        cache_key = f"{embedder}|{llm_mode}|{model}"
        cache: dict[str, RAGPipeline] = app.state.pipeline_cache
        if cache_key not in cache:
            cache[cache_key] = _build_pipeline(embedder=embedder, llm_mode=llm_mode, model=model)
        return cache[cache_key]

    def _run_chat(payload: ChatRequest) -> ChatResponse:
        conversation_store: InMemoryConversationStore = app.state.conversation_store
        conversation_turns = []
        if payload.use_session_memory and payload.session_id:
            conversation_turns = conversation_store.get_recent_turns(
                payload.session_id,
                limit=payload.history_turn_limit,
            )

        pipeline = _get_pipeline(
            embedder=payload.embedder,
            llm_mode=payload.llm,
            model=payload.model,
        )

        result = pipeline.ask(
            question=payload.question,
            top_k=payload.top_k,
            retrieval_mode=payload.retrieval_mode,
            alpha=payload.alpha,
            enable_query_rewrite=payload.query_rewrite,
            rewrite_mode=payload.rewrite_mode,
            conversation_turns=conversation_turns,
        )

        if payload.use_session_memory and payload.session_id:
            conversation_store.append_turn(
                payload.session_id,
                payload.question,
                result.answer,
            )

        return ChatResponse(
            answer=result.answer,
            citations=[
                CitationResponse(
                    index=item.index,
                    chunk_id=item.chunk_id,
                    source_file=item.source_file,
                    source_location=item.source_location,
                    score=item.score,
                    quote_excerpt=item.quote_excerpt,
                )
                for item in result.citations
            ],
            citation_warning=result.citation_warning,
            confidence_score=result.confidence_score,
            confidence_level=result.confidence_level,
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(
        request: Request,
        files: list[UploadFile] = File(...),
        chunk_size: int = Form(500),
        chunk_overlap: int = Form(50),
        embedder: Literal["hash", "bge"] = Form("hash"),
    ) -> IngestResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided")

        upload_dir = Path("data") / "uploads_tmp" / uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)

        try:
            saved_paths: list[Path] = []
            accepted_names: list[str] = []
            for f in files:
                safe_name = _resolve_safe_filename(f.filename or "")
                suffix = Path(safe_name).suffix.lower()
                if suffix not in ALLOWED_SUFFIXES:
                    raise HTTPException(status_code=400, detail=f"Unsupported file type: {safe_name}")

                content_type = (f.content_type or "").strip().lower()
                if content_type and content_type not in ALLOWED_MIME_BY_SUFFIX[suffix]:
                    raise HTTPException(status_code=400, detail=f"MIME type mismatch: {safe_name}")

                content = await f.read()
                max_upload_bytes = int(request.app.state.security_config.get("max_upload_bytes", 0))
                if max_upload_bytes > 0 and len(content) > max_upload_bytes:
                    raise HTTPException(status_code=400, detail=f"File too large: {safe_name}")

                target = upload_dir / safe_name
                target.write_bytes(content)
                saved_paths.append(target)
                accepted_names.append(safe_name)

            pipeline = _get_pipeline(embedder=embedder, llm_mode="echo", model="qwen2:7b")
            tenant = request.headers.get("x-tenant", "default")
            inserted = pipeline.ingest_files(
                file_paths=saved_paths,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                tenant=tenant,
            )

            return IngestResponse(
                inserted_chunks=inserted,
                collection_count=pipeline.store.count(),
                files=accepted_names,
            )
        finally:
            shutil.rmtree(upload_dir, ignore_errors=True)

    @app.post("/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest) -> ChatResponse:
        return _run_chat(payload)

    @app.post("/chat/stream")
    async def chat_stream(payload: ChatRequest) -> StreamingResponse:
        chat_response = _run_chat(payload)

        async def _event_stream():
            yield "data: {\"type\":\"start\"}\n\n"

            answer = chat_response.answer
            chunk_size = 24
            for idx in range(0, len(answer), chunk_size):
                delta = answer[idx : idx + chunk_size]
                yield (
                    "data: "
                    + json.dumps({"type": "delta", "delta": delta}, ensure_ascii=False)
                    + "\n\n"
                )

            final_payload = {
                "type": "final",
                "answer": chat_response.answer,
                "citations": [c.model_dump() for c in chat_response.citations],
                "citation_warning": chat_response.citation_warning,
                "confidence_score": chat_response.confidence_score,
                "confidence_level": chat_response.confidence_level,
            }
            yield "data: " + json.dumps(final_payload, ensure_ascii=False) + "\n\n"
            yield "data: {\"type\":\"done\"}\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return app


app = create_app()
