from __future__ import annotations

from pathlib import Path
from typing import Any

from app.ui import gradio_app


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict[str, Any]:
        return self._payload


class _DummyStreamResponse:
    def __init__(self, status_code: int, lines: list[str], text: str = "") -> None:
        self.status_code = status_code
        self._lines = lines
        self.text = text

    def iter_lines(self, decode_unicode: bool = False):
        del decode_unicode
        for line in self._lines:
            yield line


def test_format_citations_contains_index_and_excerpt() -> None:
    text = gradio_app._format_citations(
        [
            {
                "index": 1,
                "source_file": "policy.docx",
                "source_location": "paragraph:1",
                "score": 0.88,
                "quote_excerpt": "公司请假制度每年有10天年假。",
            }
        ]
    )

    assert "[C1]" in text
    assert "**[C1]**" in text
    assert "policy.docx" in text
    assert "> 公司请假制度每年有10天年假。" in text


def test_chat_returns_answer_and_citations_with_mocked_request() -> None:
    original_post = gradio_app.requests.post

    def _fake_post(url: str, json: dict[str, Any], timeout: int):
        del json, timeout
        assert url.endswith("/chat")
        return _DummyResponse(
            status_code=200,
            payload={
                "answer": "回答内容 [C1]",
                "confidence_score": 0.82,
                "confidence_level": "high",
                "citations": [
                    {
                        "index": 1,
                        "source_file": "policy.docx",
                        "source_location": "paragraph:1",
                        "score": 0.9,
                        "quote_excerpt": "10天年假",
                    }
                ],
            },
        )

    gradio_app.requests.post = _fake_post
    try:
        answer, citations = gradio_app._chat(
            question="公司年假多少天？",
            api_base_url="http://127.0.0.1:8000",
            top_k=3,
            embedder="hash",
            llm="echo",
            model="qwen2:7b",
            retrieval_mode="hybrid",
            alpha=0.5,
            query_rewrite=True,
            rewrite_mode="rule",
            use_session_memory=True,
            session_id="s1",
            history_turn_limit=4,
            enable_stream=False,
        )
    finally:
        gradio_app.requests.post = original_post

    assert "回答内容" in answer
    assert "**[C1]**" in answer
    assert "Confidence: high (0.82)" in citations
    assert "[C1]" in citations


def test_chat_stream_returns_answer_and_citations_with_mocked_request() -> None:
    original_post = gradio_app.requests.post

    def _fake_post(url: str, json: dict[str, Any], timeout: int, stream: bool = False):
        del json, timeout
        assert stream is True
        assert url.endswith("/chat/stream")
        return _DummyStreamResponse(
            status_code=200,
            lines=[
                'data: {"type":"start"}',
                'data: {"type":"delta","delta":"回答内容 "}',
                'data: {"type":"delta","delta":"[C1]"}',
                (
                    'data: {"type":"final","answer":"回答内容 [C1]",'
                    '"citations":[{"index":1,"source_file":"policy.docx",'
                    '"source_location":"paragraph:1","score":0.9,'
                    '"quote_excerpt":"10天年假"}],"citation_warning":null,'
                    '"confidence_score":0.77,"confidence_level":"high"}'
                ),
                'data: {"type":"done"}',
            ],
        )

    gradio_app.requests.post = _fake_post
    try:
        answer, citations = gradio_app._chat(
            question="公司年假多少天？",
            api_base_url="http://127.0.0.1:8000",
            top_k=3,
            embedder="hash",
            llm="echo",
            model="qwen2:7b",
            retrieval_mode="hybrid",
            alpha=0.5,
            query_rewrite=True,
            rewrite_mode="rule",
            use_session_memory=True,
            session_id="s1",
            history_turn_limit=4,
            enable_stream=True,
        )
    finally:
        gradio_app.requests.post = original_post

    assert "回答内容" in answer
    assert "**[C1]**" in answer
    assert "Confidence: high (0.77)" in citations
    assert "[C1]" in citations


def test_ingest_returns_status_with_mocked_request(tmp_path: Path) -> None:
    original_post = gradio_app.requests.post

    doc = tmp_path / "a.docx"
    doc.write_bytes(b"test")

    def _fake_post(url: str, files: list[Any], data: dict[str, str], timeout: int):
        del files, data, timeout
        assert url.endswith("/ingest")
        return _DummyResponse(
            status_code=200,
            payload={"inserted_chunks": 2, "collection_count": 2},
        )

    gradio_app.requests.post = _fake_post
    try:
        msg = gradio_app._ingest_files(
            files=[str(doc)],
            api_base_url="http://127.0.0.1:8000",
            chunk_size=500,
            chunk_overlap=50,
            embedder="hash",
        )
    finally:
        gradio_app.requests.post = original_post

    assert "Ingest success" in msg
