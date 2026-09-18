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


def test_ingest_rejects_path_like_filename(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_path")
    client = TestClient(app)

    files = {
        "files": (
            "../../evil.docx",
            _build_docx_bytes(["内容"]),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    }
    resp = client.post("/ingest", files=files)

    assert resp.status_code == 400
    assert "Invalid filename path" in resp.json()["detail"]


def test_ingest_rejects_mime_mismatch(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_mime")
    client = TestClient(app)

    files = {
        "files": (
            "policy.docx",
            _build_docx_bytes(["内容"]),
            "application/pdf",
        )
    }
    resp = client.post("/ingest", files=files)

    assert resp.status_code == 400
    assert "MIME type mismatch" in resp.json()["detail"]


def test_ingest_rejects_file_too_large(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAG_MAX_UPLOAD_BYTES", "10")
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_size")
    client = TestClient(app)

    files = {
        "files": (
            "policy.docx",
            _build_docx_bytes(["这是一段会超过10字节的文本"]),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    }
    resp = client.post("/ingest", files=files)

    assert resp.status_code == 400
    assert "File too large" in resp.json()["detail"]


def test_trace_id_header_and_metrics_recorded(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_metrics")
    with TestClient(app) as client:
        resp = client.get("/health", headers={"x-trace-id": "trace-abc"})

        assert resp.status_code == 200
        assert resp.headers.get("x-trace-id") == "trace-abc"

        metrics = app.state.metrics
        assert int(metrics["total_requests"]) >= 1
        assert float(metrics["avg_latency_ms"]) >= 0.0
        route_counts = metrics["route_counts"]
        assert isinstance(route_counts, dict)
        assert route_counts.get("GET /health", 0) >= 1


def test_api_key_auth_when_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAG_API_KEY", "secret-key")
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_auth")
    with TestClient(app) as client:
        denied = client.get("/health")
        allowed = client.get("/health", headers={"x-api-key": "secret-key"})

    assert denied.status_code == 401
    assert allowed.status_code == 200


def test_rate_limit_when_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "1")
    app = create_app(store_dir=str(tmp_path / "store"), collection="sec_limit")
    with TestClient(app) as client:
        first = client.post(
            "/chat",
            json={
                "question": "你好",
                "top_k": 1,
                "embedder": "hash",
                "llm": "echo",
            },
        )
        second = client.post(
            "/chat",
            json={
                "question": "再问一次",
                "top_k": 1,
                "embedder": "hash",
                "llm": "echo",
            },
        )

    assert first.status_code in {200, 422}
    assert second.status_code == 429