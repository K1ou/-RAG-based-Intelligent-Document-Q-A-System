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


def test_chat_session_memory_multi_turn(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "api_store"), collection="api_session")
    client = TestClient(app)

    content = _build_docx_bytes([
        "公司请假制度每年有10天年假。",
        "试用期员工年假按比例折算。",
    ])

    ingest_files = {
        "files": (
            "policy.docx",
            content,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    }
    ingest_resp = client.post(
        "/ingest",
        files=ingest_files,
        data={"chunk_size": "100", "chunk_overlap": "10", "embedder": "hash"},
    )
    assert ingest_resp.status_code == 200

    first = client.post(
        "/chat",
        json={
            "question": "公司请假制度是什么？",
            "top_k": 3,
            "embedder": "hash",
            "llm": "echo",
            "retrieval_mode": "hybrid",
            "use_session_memory": True,
            "session_id": "s-1",
        },
    )
    assert first.status_code == 200

    second = client.post(
        "/chat",
        json={
            "question": "那试用期呢？",
            "top_k": 3,
            "embedder": "hash",
            "llm": "echo",
            "retrieval_mode": "hybrid",
            "use_session_memory": True,
            "session_id": "s-1",
            "history_turn_limit": 4,
        },
    )
    assert second.status_code == 200
    payload = second.json()
    assert payload["answer"]
    assert "citations" in payload
    if not payload["citations"]:
        assert "citation_warning" in payload
