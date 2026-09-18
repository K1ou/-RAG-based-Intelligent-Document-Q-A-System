from app.rag.generator import RAGGenerator
from app.rag.retriever import RetrievedChunk


class FakeLLMClient:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, prompt: str, model: str) -> str:
        del prompt, model
        return self.text


def _contexts() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="doc-a:1",
            text="annual leave policy gives 10 vacation days",
            source_file="policy.docx",
            source_location="paragraph:1",
            score=0.91,
        ),
        RetrievedChunk(
            chunk_id="doc-a:2",
            text="probation employees get prorated leave",
            source_file="policy.docx",
            source_location="paragraph:2",
            score=0.82,
        ),
    ]


def test_generator_does_not_auto_append_citation_tags_when_missing() -> None:
    gen = RAGGenerator(FakeLLMClient("系统支持请假制度查询"))

    result = gen.answer("系统支持什么", _contexts())

    assert "引用:" not in result.answer
    assert "[C1]" not in result.answer
    assert result.citations == []
    assert result.citation_warning
