from __future__ import annotations

import json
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


def test_chat_stream_endpoint_returns_sse_events(tmp_path: Path) -> None:
    app = create_app(store_dir=str(tmp_path / "api_store"), collection="api_stream")

    with TestClient(app) as client:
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

        with client.stream(
            "POST",
            "/chat/stream",
            json={
                "question": "公司请假制度每年有多少天年假？",
                "top_k": 3,
                "embedder": "hash",
                "llm": "echo",
                "retrieval_mode": "hybrid",
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers.get("content-type", "")

            event_types: list[str] = []
            final_payload: dict[str, object] = {}
            for raw_line in stream_resp.iter_lines():
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else str(raw_line)
                if not line or not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                event_type = str(event.get("type", ""))
                event_types.append(event_type)
                if event_type == "final":
                    final_payload = event

            assert "start" in event_types
            assert "delta" in event_types
            assert "final" in event_types
            assert "done" in event_types
            assert isinstance(final_payload.get("answer", ""), str)
            assert "citations" in final_payload
            assert "confidence_score" in final_payload
            assert "confidence_level" in final_payload
