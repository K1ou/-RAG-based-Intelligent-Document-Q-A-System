from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.rag.retriever import ChromaRetriever, RetrievedChunk


def _tokenize(text: str) -> list[str]:
    normalized = text.strip().lower()
    if not normalized:
        return []
    if " " in normalized:
        return [tok for tok in re.split(r"\s+", normalized) if tok]
    return list(normalized)


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [1.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


class HybridRetriever:
    def __init__(self, dense_retriever: ChromaRetriever) -> None:
        self.dense_retriever = dense_retriever
        self.collection = dense_retriever.collection
        self._bm25: BM25Okapi | None = None
        self._cached_count = -1
        self._cached_ids: list[str] = []
        self._cached_docs: list[str] = []
        self._cached_metas: list[dict[str, str]] = []
        collection_name = getattr(dense_retriever, "collection_name", self.collection.name)
        self._cache_file = Path(dense_retriever.persist_directory) / f".bm25_cache_{collection_name}.pkl"

    def _load_cache_from_disk(self, expected_count: int) -> bool:
        if not self._cache_file.exists():
            return False
        try:
            payload = pickle.loads(self._cache_file.read_bytes())
        except Exception:
            return False

        if int(payload.get("count", -1)) != expected_count:
            return False

        bm25 = payload.get("bm25")
        ids = payload.get("ids")
        docs = payload.get("docs")
        metas = payload.get("metas")
        if not isinstance(bm25, BM25Okapi):
            return False
        if not isinstance(ids, list) or not isinstance(docs, list) or not isinstance(metas, list):
            return False

        self._bm25 = bm25
        self._cached_count = expected_count
        self._cached_ids = [str(v) for v in ids]
        self._cached_docs = [str(v) for v in docs]
        self._cached_metas = [m if isinstance(m, dict) else {} for m in metas]
        return True

    def _persist_cache_to_disk(self) -> None:
        payload: dict[str, Any] = {
            "count": self._cached_count,
            "ids": self._cached_ids,
            "docs": self._cached_docs,
            "metas": self._cached_metas,
            "bm25": self._bm25,
        }
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache_file.write_bytes(pickle.dumps(payload))

    def refresh_sparse_index(self, force: bool = False) -> None:
        count = self.collection.count()
        if count == 0:
            self._bm25 = None
            self._cached_count = 0
            self._cached_ids = []
            self._cached_docs = []
            self._cached_metas = []
            return

        if not force and self._bm25 is not None and self._cached_count == count:
            return

        all_records = self.collection.get(include=["documents", "metadatas"])
        ids: list[str] = all_records.get("ids", [])
        docs: list[str] = all_records.get("documents", [])
        metas: list[dict[str, str]] = all_records.get("metadatas", [])

        tokenized_docs = [_tokenize(doc) for doc in docs]
        self._bm25 = BM25Okapi(tokenized_docs)
        self._cached_count = count
        self._cached_ids = [str(v) for v in ids]
        self._cached_docs = [str(v) for v in docs]
        self._cached_metas = [m if isinstance(m, dict) else {} for m in metas]
        try:
            self._persist_cache_to_disk()
        except Exception:
            # Disk cache is best-effort; in-memory cache remains valid.
            pass

    def _ensure_sparse_index(self) -> None:
        count = self.collection.count()
        if count == 0:
            self._bm25 = None
            self._cached_count = 0
            self._cached_ids = []
            self._cached_docs = []
            self._cached_metas = []
            return

        if self._bm25 is not None and self._cached_count == count:
            return

        if self._load_cache_from_disk(expected_count=count):
            return

        self.refresh_sparse_index(force=True)

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_k: int = 10,
        sparse_k: int = 10,
        alpha: float = 0.5,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if dense_k <= 0 or sparse_k <= 0:
            raise ValueError("dense_k and sparse_k must be greater than 0")
        if alpha < 0.0 or alpha > 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if self.collection.count() == 0:
            return []

        dense_results = self.dense_retriever.search(query=query, top_k=dense_k)
        dense_scores_raw = [item.score for item in dense_results]
        dense_scores_norm = _normalize_scores(dense_scores_raw)
        dense_by_id: dict[str, tuple[RetrievedChunk, float]] = {}
        for item, score in zip(dense_results, dense_scores_norm):
            dense_by_id[item.chunk_id] = (item, score)

        self._ensure_sparse_index()
        if self._bm25 is None:
            return dense_results[:top_k]

        query_tokens = _tokenize(query)
        sparse_scores_all = list(self._bm25.get_scores(query_tokens))

        ranked_sparse_indices = sorted(
            range(len(sparse_scores_all)),
            key=lambda idx: sparse_scores_all[idx],
            reverse=True,
        )[: min(sparse_k, len(sparse_scores_all))]

        sparse_items: list[RetrievedChunk] = []
        sparse_scores_raw: list[float] = []
        for idx in ranked_sparse_indices:
            meta = self._cached_metas[idx] if idx < len(self._cached_metas) and self._cached_metas[idx] else {}
            sparse_items.append(
                RetrievedChunk(
                    chunk_id=self._cached_ids[idx],
                    text=self._cached_docs[idx],
                    source_file=str(meta.get("source_file", "")),
                    source_location=str(meta.get("source_location", "")),
                    score=float(sparse_scores_all[idx]),
                )
            )
            sparse_scores_raw.append(float(sparse_scores_all[idx]))

        sparse_scores_norm = _normalize_scores(sparse_scores_raw)
        sparse_by_id: dict[str, tuple[RetrievedChunk, float]] = {}
        for item, score in zip(sparse_items, sparse_scores_norm):
            sparse_by_id[item.chunk_id] = (item, score)

        merged_ids = set(dense_by_id.keys()) | set(sparse_by_id.keys())
        fused: list[RetrievedChunk] = []
        for chunk_id in merged_ids:
            dense_item, dense_score = dense_by_id.get(chunk_id, (None, 0.0))
            sparse_item, sparse_score = sparse_by_id.get(chunk_id, (None, 0.0))
            base_item = dense_item or sparse_item
            if base_item is None:
                continue
            final_score = alpha * dense_score + (1.0 - alpha) * sparse_score
            fused.append(
                RetrievedChunk(
                    chunk_id=base_item.chunk_id,
                    text=base_item.text,
                    source_file=base_item.source_file,
                    source_location=base_item.source_location,
                    score=final_score,
                )
            )

        fused.sort(key=lambda item: item.score, reverse=True)
        return fused[:top_k]
