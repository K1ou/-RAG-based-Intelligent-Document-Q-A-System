from pathlib import Path
from unittest.mock import patch

from app.rag.chunker import ChunkedDocument
from app.rag.embeddings import HashEmbedder
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.retriever import ChromaRetriever
from app.rag.vectorstore import ChromaIngestStore


def _seed_store(tmp_path: Path) -> tuple[Path, str, HashEmbedder]:
    store_dir = tmp_path / "hybrid_store"
    collection_name = "phase2_step1_hybrid"
    embedder = HashEmbedder(dimension=16)

    chunks = [
        ChunkedDocument(
            chunk_id="doc-a:1",
            text="annual leave policy gives 10 vacation days",
            source_file="policy.docx",
            source_location="paragraph:1",
        ),
        ChunkedDocument(
            chunk_id="doc-a:2",
            text="probation employees get prorated leave",
            source_file="policy.docx",
            source_location="paragraph:2",
        ),
        ChunkedDocument(
            chunk_id="doc-b:1",
            text="travel reimbursement policy requires receipts",
            source_file="travel.docx",
            source_location="paragraph:1",
        ),
    ]

    store = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name=collection_name,
        embedder=embedder,
    )
    store.ingest_chunks(chunks)
    return store_dir, collection_name, embedder


def test_hybrid_search_returns_keyword_match(tmp_path: Path) -> None:
    store_dir, collection_name, embedder = _seed_store(tmp_path)
    dense = ChromaRetriever(store_dir, collection_name, embedder)
    hybrid = HybridRetriever(dense)

    results = hybrid.search(
        query="how many vacation days in annual leave policy",
        top_k=2,
        dense_k=3,
        sparse_k=3,
        alpha=0.3,
    )

    assert len(results) == 2
    assert "10 vacation days" in results[0].text


def test_hybrid_search_deduplicates_ids(tmp_path: Path) -> None:
    store_dir, collection_name, embedder = _seed_store(tmp_path)
    dense = ChromaRetriever(store_dir, collection_name, embedder)
    hybrid = HybridRetriever(dense)

    results = hybrid.search(
        query="policy",
        top_k=3,
        dense_k=3,
        sparse_k=3,
        alpha=0.5,
    )

    ids = [item.chunk_id for item in results]
    assert len(ids) == len(set(ids))


def test_hybrid_search_rejects_invalid_alpha(tmp_path: Path) -> None:
    store_dir, collection_name, embedder = _seed_store(tmp_path)
    dense = ChromaRetriever(store_dir, collection_name, embedder)
    hybrid = HybridRetriever(dense)

    try:
        hybrid.search(query="policy", alpha=1.5)
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "alpha" in str(exc)


def test_hybrid_search_reuses_sparse_index_without_rebuild(tmp_path: Path) -> None:
    store_dir, collection_name, embedder = _seed_store(tmp_path)
    dense = ChromaRetriever(store_dir, collection_name, embedder)
    hybrid = HybridRetriever(dense)

    with patch("app.rag.hybrid_retriever.BM25Okapi") as bm25_mock:
        bm25_mock.side_effect = None
        hybrid.search(query="annual leave", top_k=2, dense_k=3, sparse_k=3, alpha=0.5)
        hybrid.search(query="probation leave", top_k=2, dense_k=3, sparse_k=3, alpha=0.5)

        assert bm25_mock.call_count == 1


def test_hybrid_search_rebuilds_sparse_index_after_new_ingest(tmp_path: Path) -> None:
    store_dir, collection_name, embedder = _seed_store(tmp_path)
    dense = ChromaRetriever(store_dir, collection_name, embedder)
    hybrid = HybridRetriever(dense)

    hybrid.search(query="annual leave", top_k=2, dense_k=3, sparse_k=3, alpha=0.5)

    store = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name=collection_name,
        embedder=embedder,
    )
    store.ingest_chunks(
        [
            ChunkedDocument(
                chunk_id="doc-c:1",
                text="remote work policy needs manager approval",
                source_file="remote.docx",
                source_location="paragraph:1",
            )
        ]
    )

    with patch("app.rag.hybrid_retriever.BM25Okapi") as bm25_mock:
        bm25_mock.side_effect = None
        hybrid.search(query="remote work", top_k=2, dense_k=3, sparse_k=3, alpha=0.5)
        assert bm25_mock.call_count == 1
