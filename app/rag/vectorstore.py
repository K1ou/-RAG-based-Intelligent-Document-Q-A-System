from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import chromadb

from app.rag.chunker import ChunkedDocument
from app.rag.embeddings import TextEmbedder


class ChromaIngestStore:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedder: TextEmbedder,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = embedder

    def ingest_chunks(self, chunks: list[ChunkedDocument]) -> int:
        if not chunks:
            return 0

        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "source_file": chunk.source_file,
                "source_location": chunk.source_location,
            }
            for chunk in chunks
        ]
        ids = [chunk.chunk_id for chunk in chunks]
        embeddings = self.embedder.embed_texts(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def ingest_chunks_versioned(
        self,
        chunks: list[ChunkedDocument],
        *,
        document_key: str = "",
        version: str = "",
        upload_id: str = "",
        tenant: str = "default",
        doc_type: str = "",
    ) -> int:
        if not chunks:
            return 0

        normalized_tenant = tenant.strip() or "default"
        resolved_document_key = (document_key or chunks[0].source_file).strip()
        resolved_version = (version or "unversioned").strip()
        resolved_doc_type = doc_type.strip().lower() if doc_type else ""
        resolved_upload_id = upload_id.strip() or "manual"

        # For the same document version, replace old chunks before upsert to avoid pollution
        # when chunking parameters change across repeated ingests.
        self.collection.delete(
            where={
                "$and": [
                    {"tenant": {"$eq": normalized_tenant}},
                    {"document_key": {"$eq": resolved_document_key}},
                    {"version": {"$eq": resolved_version}},
                ]
            }
        )

        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "source_file": chunk.source_file,
                "source_location": chunk.source_location,
                "tenant": normalized_tenant,
                "document_key": resolved_document_key,
                "version": resolved_version,
                "upload_id": resolved_upload_id,
                "doc_type": resolved_doc_type,
            }
            for chunk in chunks
        ]
        ids = [
            _build_storage_chunk_id(
                chunk_id=chunk.chunk_id,
                tenant=normalized_tenant,
                document_key=resolved_document_key,
                version=resolved_version,
            )
            for chunk in chunks
        ]
        embeddings = self.embedder.embed_texts(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def count(self) -> int:
        return self.collection.count()

    def peek(self, limit: int = 5) -> dict[str, Any]:
        return self.collection.get(
            limit=limit,
            include=["documents", "metadatas", "embeddings"],
        )


def build_document_version(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def _build_storage_chunk_id(
    *,
    chunk_id: str,
    tenant: str,
    document_key: str,
    version: str,
) -> str:
    key_raw = f"{tenant}|{document_key}|{version}"
    key_hash = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:12]
    return f"{key_hash}:{chunk_id}"
