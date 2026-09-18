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


def _ingest_policy(client: TestClient) -> None:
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
    resp = client.post(
        "/ingest",
        files=files,
        data={"chunk_size": "100", "chunk_overlap": "10", "embedder": "hash"},
    )
    assert resp.status_code == 200


def test_pipeline_cache_reuses_same_config(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "api_store"), collection="api_lifespan_same")

    with TestClient(app) as client:
        _ingest_policy(client)

        first = client.post(
            "/chat",
            json={
                "question": "公司请假制度是什么？",
                "top_k": 3,
                "embedder": "hash",
                "llm": "echo",
                "retrieval_mode": "hybrid",
            },
        )
        assert first.status_code == 200

        second = client.post(
            "/chat",
            json={
                "question": "试用期年假规则？",
                "top_k": 3,
                "embedder": "hash",
                "llm": "echo",
                "retrieval_mode": "hybrid",
            },
        )
        assert second.status_code == 200

        cache = app.state.pipeline_cache
        assert len(cache) == 1
        assert "hash|echo|qwen2:7b" in cache


def test_pipeline_cache_separates_different_configs(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "api_store"), collection="api_lifespan_diff")

    with TestClient(app) as client:
        _ingest_policy(client)

        first_resp = client.post(
            "/chat",
            json={
                "question": "公司请假制度是什么？",
                "top_k": 3,
                "embedder": "hash",
                "llm": "echo",
                "model": "qwen2:7b",
                "retrieval_mode": "dense",
            },
        )
        assert first_resp.status_code == 200

        second_resp = client.post(
            "/chat",
            json={
                "question": "公司请假制度是什么？",
                "top_k": 3,
                "embedder": "hash",
                "llm": "echo",
                "model": "qwen2:1.5b",
                "retrieval_mode": "dense",
            },
        )
        assert second_resp.status_code == 200

        cache = app.state.pipeline_cache
        assert len(cache) == 2
        assert "hash|echo|qwen2:7b" in cache
        assert "hash|echo|qwen2:1.5b" in cache
