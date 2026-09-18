from __future__ import annotations

from io import BytesIO
from pathlib import Path

import docx
from fastapi.testclient import TestClient

from app.api.main import create_app


def _build_docx_bytes(lines: list[str]) -> bytes:
    buffer = BytesIO()
    document = docx.Document()
    for line in lines:
        document.add_paragraph(line)
    document.save(buffer)
    return buffer.getvalue()


def test_health_endpoint() -> None:
    app = create_app(store_dir="vectorstore/test_api_health", collection="api_health")
    client = TestClient(app)

    resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ingest_and_chat_endpoints(tmp_path: Path) -> None:
    store_dir = tmp_path / "api_store"
    app = create_app(store_dir=str(store_dir), collection="api_step1")
    client = TestClient(app)

    content = _build_docx_bytes([
        "公司请假制度每年有10天年假。",
        "试用期员工年假按比例折算。",
    ])

    files = {
        "files": (
            "policy.docx",
            content,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    }
    ingest_resp = client.post(
        "/ingest",
        files=files,
        data={"chunk_size": "100", "chunk_overlap": "10", "embedder": "hash"},
    )

    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["inserted_chunks"] >= 1
    assert ingest_data["collection_count"] >= 1

    chat_resp = client.post(
        "/chat",
        json={
            "question": "公司请假制度每年有多少天年假？",
            "top_k": 3,
            "embedder": "hash",
            "llm": "echo",
            "retrieval_mode": "hybrid",
            "query_rewrite": True,
            "rewrite_mode": "rule",
        },
    )

    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["answer"]
    assert "confidence_score" in chat_data
    assert "confidence_level" in chat_data
    assert 0.0 <= float(chat_data["confidence_score"]) <= 1.0
    assert "citations" in chat_data
    if chat_data["citations"]:
        assert "index" in chat_data["citations"][0]
        assert "score" in chat_data["citations"][0]
        assert "quote_excerpt" in chat_data["citations"][0]
    else:
        assert "citation_warning" in chat_data


def test_ingest_rejects_unsupported_file(tmp_path: Path) -> None:
    store_dir = tmp_path / "api_store_invalid"
    app = create_app(store_dir=str(store_dir), collection="api_invalid")
    client = TestClient(app)

    files = {"files": ("bad.txt", b"not allowed", "text/plain")}
    resp = client.post("/ingest", files=files)

    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]
