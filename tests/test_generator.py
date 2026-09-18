from app.rag.generator import RAGGenerator, build_prompt
from app.rag.retriever import RetrievedChunk


class FakeLLMClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.called = False
        self.last_prompt = ""
        self.last_model = ""

    def generate(self, prompt: str, model: str) -> str:
        self.called = True
        self.last_prompt = prompt
        self.last_model = model
        return self.text


def _contexts() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="doc-a:page:2:0-1",
            text="Vector database stores embeddings",
            source_file="doc-a.pdf",
            source_location="page:2",
            score=0.95,
        ),
        RetrievedChunk(
            chunk_id="doc-b:page:1:1-0",
            text="BM25 improves sparse retrieval",
            source_file="doc-b.pdf",
            source_location="page:1",
            score=0.80,
        ),
    ]


def test_build_prompt_contains_question_and_context() -> None:
    prompt = build_prompt("什么是向量数据库？", _contexts())

    assert "用户问题" in prompt
    assert "检索上下文" in prompt
    assert "doc-a.pdf" in prompt
    assert "Vector database stores embeddings" in prompt
    assert "[C1]" in prompt


def test_build_prompt_includes_conversation_history_when_provided() -> None:
    prompt = build_prompt(
        "那试用期呢？",
        _contexts(),
        conversation_history="第1轮 用户: 公司年假\n第1轮 助手: 每年10天",
    )

    assert "对话历史" in prompt
    assert "第1轮 用户: 公司年假" in prompt


def test_answer_without_context_returns_refusal_and_no_citations() -> None:
    fake = FakeLLMClient("this should not be called")
    generator = RAGGenerator(llm_client=fake)

    answer = generator.answer(question="这个系统支持什么？", contexts=[])

    assert answer.answer == "根据已检索内容无法确定。"
    assert answer.citations == []
    assert answer.confidence_level == "low"
    assert 0.0 <= answer.confidence_score <= 1.0
    assert fake.called is False


def test_answer_with_context_returns_model_output_and_citations() -> None:
    fake = FakeLLMClient("系统支持向量检索与关键词检索。[C1]")
    generator = RAGGenerator(llm_client=fake, model="qwen2:7b")

    result = generator.answer(question="系统支持什么检索方式？", contexts=_contexts())

    assert fake.called is True
    assert fake.last_model == "qwen2:7b"
    assert "系统支持什么检索方式" in fake.last_prompt
    assert "系统支持向量检索与关键词检索。" in result.answer
    assert "[C1]" in result.answer
    assert result.citation_warning is None
    assert len(result.citations) == 1
    assert result.citations[0].index == 1
    assert result.citations[0].source_file == "doc-a.pdf"
    assert result.citations[0].score > 0
    assert result.citations[0].quote_excerpt
    assert result.confidence_level in {"medium", "high"}
    assert result.confidence_score > 0.0


def test_answer_with_context_without_citation_marks_returns_warning() -> None:
    fake = FakeLLMClient("系统支持向量检索与关键词检索。")
    generator = RAGGenerator(llm_client=fake, model="qwen2:7b")

    result = generator.answer(question="系统支持什么检索方式？", contexts=_contexts())

    assert len(result.citations) == 0
    assert result.citation_warning
    assert result.confidence_level == "low"


def test_refusal_answer_forces_empty_citations() -> None:
    fake = FakeLLMClient("根据已检索内容无法确定。 [C1]")
    generator = RAGGenerator(llm_client=fake)

    result = generator.answer(question="美国税法条款", contexts=_contexts())

    assert "无法确定" in result.answer
    assert result.citations == []
    assert result.citation_warning is None
    assert result.confidence_level == "low"
