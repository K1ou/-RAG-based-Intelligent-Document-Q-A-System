from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterable

from app.rag.chunker import split_parsed_chunks
from app.rag.conversation_memory import (
    ConversationTurn,
    build_generation_history,
    build_standalone_query,
)
from app.rag.embeddings import BGEEmbedder, HashEmbedder, TextEmbedder
from app.rag.generator import GeneratedAnswer, LLMClient, OllamaClient, RAGGenerator
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.parser import parse_document
from app.rag.query_rewriter import LLMQueryRewriter, RuleBasedQueryRewriter
from app.rag.reranker import BGEReranker, Reranker, TokenOverlapReranker
from app.rag.retriever import ChromaRetriever
from app.rag.vectorstore import ChromaIngestStore, build_document_version


class EchoLLMClient:
    """Simple local LLM stub for smoke tests without Ollama dependency."""

    def generate(self, prompt: str, model: str) -> str:
        del model
        marker = "检索上下文:\n"
        if marker in prompt:
            context = prompt.split(marker, maxsplit=1)[1].strip()
            if context:
                preview = context.splitlines()[-1][:80]
                return f"基于检索内容，相关信息为: {preview}"
        return "根据已检索内容无法确定。"


def build_embedder(embedder_name: str) -> TextEmbedder:
    name = embedder_name.strip().lower()
    if name == "hash":
        return HashEmbedder(dimension=64)
    if name == "bge":
        return BGEEmbedder()
    raise ValueError("embedder_name must be one of: hash, bge")


class RAGPipeline:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedder_name: str = "hash",
        llm_client: LLMClient | None = None,
        llm_model: str = "qwen2:7b",
        reranker_name: str = "bge",
        reranker_device: str = "cpu",
    ) -> None:
        self.embedder = build_embedder(embedder_name)
        self.store = ChromaIngestStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedder=self.embedder,
        )
        self.retriever = ChromaRetriever(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedder=self.embedder,
        )
        self.hybrid_retriever = HybridRetriever(self.retriever)
        self._requested_reranker_name = reranker_name.strip().lower() or "bge"
        self._reranker_device = reranker_device
        self._token_reranker = TokenOverlapReranker()
        self._bge_reranker: BGEReranker | None = None
        self._active_reranker_name = "token_overlap"
        self.rule_rewriter = RuleBasedQueryRewriter()
        self.llm_rewriter = LLMQueryRewriter(llm_client=llm_client or OllamaClient(), model=llm_model)
        self.generator = RAGGenerator(
            llm_client=llm_client or OllamaClient(),
            model=llm_model,
        )

    @property
    def active_reranker_name(self) -> str:
        return self._active_reranker_name

    @property
    def requested_reranker_name(self) -> str:
        return self._requested_reranker_name

    def _get_reranker(self) -> Reranker:
        if self._requested_reranker_name == "token_overlap":
            self._active_reranker_name = "token_overlap"
            return self._token_reranker

        if self._requested_reranker_name in {"bge", "cross_encoder", "cross-encoder"}:
            if self._bge_reranker is None:
                try:
                    self._bge_reranker = BGEReranker(device=self._reranker_device)
                except Exception:
                    self._active_reranker_name = "token_overlap_fallback"
                    return self._token_reranker
            self._active_reranker_name = "bge"
            return self._bge_reranker

        self._active_reranker_name = "token_overlap_fallback"
        return self._token_reranker

    def ingest_files(
        self,
        file_paths: Iterable[str | Path],
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        tenant: str = "default",
    ) -> int:
        total = 0
        upload_id = uuid.uuid4().hex
        for file_path in file_paths:
            path = Path(file_path)
            file_bytes = path.read_bytes()
            parsed = parse_document(path)
            chunked = split_parsed_chunks(
                parsed,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            total += self.store.ingest_chunks_versioned(
                chunked,
                document_key=path.name,
                version=build_document_version(file_bytes),
                upload_id=upload_id,
                tenant=tenant,
                doc_type=path.suffix.lower().lstrip("."),
            )
        if total > 0:
            self.hybrid_retriever.refresh_sparse_index(force=True)
        return total

    def ask(
        self,
        question: str,
        top_k: int = 5,
        retrieval_mode: str = "dense",
        alpha: float = 0.5,
        enable_query_rewrite: bool = False,
        rewrite_mode: str = "rule",
        conversation_turns: list[ConversationTurn] | None = None,
    ) -> GeneratedAnswer:
        retrieval_query = question
        generation_history = ""
        if conversation_turns:
            retrieval_query = build_standalone_query(question, conversation_turns)
            generation_history = build_generation_history(conversation_turns)

        if enable_query_rewrite:
            normalized_rewrite_mode = rewrite_mode.strip().lower()
            if normalized_rewrite_mode == "llm":
                retrieval_query = self.llm_rewriter.rewrite(retrieval_query)
            else:
                retrieval_query = self.rule_rewriter.rewrite(retrieval_query)

        mode = retrieval_mode.strip().lower()
        if mode == "hybrid":
            contexts = self.hybrid_retriever.search(
                query=retrieval_query,
                top_k=top_k,
                dense_k=max(top_k, 10),
                sparse_k=max(top_k, 10),
                alpha=alpha,
            )
        elif mode == "hybrid_rerank":
            candidates = self.hybrid_retriever.search(
                query=retrieval_query,
                top_k=max(top_k, 20),
                dense_k=max(top_k, 20),
                sparse_k=max(top_k, 20),
                alpha=alpha,
            )
            reranker = self._get_reranker()
            contexts = reranker.rerank(question, candidates, top_k=top_k)
        else:
            contexts = self.retriever.search(retrieval_query, top_k=top_k)
        return self.generator.answer(
            question=question,
            contexts=contexts,
            conversation_history=generation_history,
        )
