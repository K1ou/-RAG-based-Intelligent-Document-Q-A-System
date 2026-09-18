from pathlib import Path

from app.rag.chunker import ChunkedDocument
from app.rag.embeddings import HashEmbedder
from app.rag.vectorstore import ChromaIngestStore


def _sample_chunks() -> list[ChunkedDocument]:
    return [
        ChunkedDocument(
            chunk_id="doc-a:page:1:0-0",
            text="RAG system overview",
            source_file="doc-a.pdf",
            source_location="page:1",
        ),
        ChunkedDocument(
            chunk_id="doc-a:page:2:0-1",
            text="Vector database stores embeddings",
            source_file="doc-a.pdf",
            source_location="page:2",
        ),
        ChunkedDocument(
            chunk_id="doc-b:page:1:1-0",
            text="BM25 improves sparse retrieval",
            source_file="doc-b.pdf",
            source_location="page:1",
        ),
    ]


def _rechunked_sample_chunks() -> list[ChunkedDocument]:
    return [
        ChunkedDocument(
            chunk_id="doc-a:page:1:0-0",
            text="RAG system overview and architecture",
            source_file="doc-a.pdf",
            source_location="page:1",
        ),
        ChunkedDocument(
            chunk_id="doc-a:page:1:0-1",
            text="Vector database stores embeddings and metadata",
            source_file="doc-a.pdf",
            source_location="page:1",
        ),
    ]


def test_ingest_chunks_persists_and_counts(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma_store"
    store = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name="phase1_step4_test",
        embedder=HashEmbedder(dimension=16),
    )

    inserted = store.ingest_chunks(_sample_chunks())

    assert inserted == 3
    assert store.count() == 3



def test_reopen_store_keeps_data(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma_store"
    collection_name = "phase1_step4_reload"

    writer = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name=collection_name,
        embedder=HashEmbedder(dimension=16),
    )
    writer.ingest_chunks(_sample_chunks())
    assert writer.count() == 3

    reader = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name=collection_name,
        embedder=HashEmbedder(dimension=16),
    )

    assert reader.count() == 3
    records = reader.peek(limit=3)
    assert len(records["ids"]) == 3
    assert len(records["documents"]) == 3
    assert len(records["metadatas"]) == 3


def test_versioned_ingest_replaces_same_document_version(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma_store"
    store = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name="phase4_step7_replace",
        embedder=HashEmbedder(dimension=16),
    )

    first_inserted = store.ingest_chunks_versioned(
        _sample_chunks(),
        document_key="policy.docx",
        version="v1",
        tenant="default",
        upload_id="batch1",
        doc_type="docx",
    )
    assert first_inserted == 3
    assert store.count() == 3

    second_inserted = store.ingest_chunks_versioned(
        _rechunked_sample_chunks(),
        document_key="policy.docx",
        version="v1",
        tenant="default",
        upload_id="batch2",
        doc_type="docx",
    )

    assert second_inserted == 2
    assert store.count() == 2


def test_versioned_ingest_keeps_different_versions(tmp_path: Path) -> None:
    store_dir = tmp_path / "chroma_store"
    store = ChromaIngestStore(
        persist_directory=store_dir,
        collection_name="phase4_step7_versions",
        embedder=HashEmbedder(dimension=16),
    )

    store.ingest_chunks_versioned(
        _sample_chunks(),
        document_key="policy.docx",
        version="v1",
        tenant="default",
        upload_id="batch1",
        doc_type="docx",
    )
    store.ingest_chunks_versioned(
        _rechunked_sample_chunks(),
        document_key="policy.docx",
        version="v2",
        tenant="default",
        upload_id="batch2",
        doc_type="docx",
    )

    assert store.count() == 5

    records = store.peek(limit=10)
    versions = {meta.get("version") for meta in records["metadatas"]}
    assert "v1" in versions
    assert "v2" in versions
