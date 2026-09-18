from pathlib import Path
from unittest.mock import patch

from app.rag.conversation_memory import ConversationTurn
from app.rag.generator import GeneratedAnswer
from app.rag.pipeline import EchoLLMClient, RAGPipeline
from app.rag.retriever import RetrievedChunk


class SpyRetriever:
    def __init__(self) -> None:
        self.last_query = ""

    def search(self, query: str, top_k: int = 5):
        del top_k
        self.last_query = query
        return []


class SpyHybridRetriever:
    def __init__(self) -> None:
        self.last_query = ""

    def search(self, query: str, top_k: int = 5, dense_k: int = 10, sparse_k: int = 10, alpha: float = 0.5):
        del top_k, dense_k, sparse_k, alpha
        self.last_query = query
        return []


class SpyReranker:
    def __init__(self) -> None:
        self.called = False

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int):
        del query, top_k
        self.called = True
        return candidates[:1]


class SpyGenerator:
    def __init__(self) -> None:
        self.last_history = ""
        self.last_question = ""

    def answer(self, question: str, contexts: list[RetrievedChunk], conversation_history: str = ""):
        del contexts
        self.last_question = question
        self.last_history = conversation_history
        return GeneratedAnswer(answer="ok", citations=[])


def test_pipeline_uses_rewritten_query_for_dense_mode(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="rewrite_dense",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
    )
    spy = SpyRetriever()
    pipeline.retriever = spy

    result = pipeline.ask(
        question="这个系统怎么检索？",
        retrieval_mode="dense",
        enable_query_rewrite=True,
        rewrite_mode="rule",
    )

    assert "RAG文档问答系统" in spy.last_query
    assert "如何" in spy.last_query
    assert result.answer == "根据已检索内容无法确定。"


def test_pipeline_uses_rewritten_query_for_hybrid_mode(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="rewrite_hybrid",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
    )
    spy = SpyHybridRetriever()
    pipeline.hybrid_retriever = spy

    pipeline.ask(
        question="它有啥检索策略？",
        retrieval_mode="hybrid",
        enable_query_rewrite=True,
        rewrite_mode="rule",
    )

    assert "RAG文档问答系统" in spy.last_query
    assert "有什么" in spy.last_query


def test_pipeline_hybrid_rerank_uses_token_reranker_when_explicit(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="rerank_token_only",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
        reranker_name="token_overlap",
    )

    class _Hybrid:
        def search(
            self,
            query: str,
            top_k: int = 5,
            dense_k: int = 10,
            sparse_k: int = 10,
            alpha: float = 0.5,
        ):
            del query, top_k, dense_k, sparse_k, alpha
            return [
                RetrievedChunk(
                    chunk_id="c1",
                    text="公司请假制度每年有10天年假。",
                    source_file="policy.docx",
                    source_location="paragraph:1",
                    score=0.5,
                )
            ]

    pipeline.hybrid_retriever = _Hybrid()
    pipeline.ask("年假多少天", retrieval_mode="hybrid_rerank", top_k=1)

    assert pipeline.active_reranker_name == "token_overlap"


def test_pipeline_hybrid_rerank_falls_back_when_bge_unavailable(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="rerank_fallback",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
        reranker_name="bge",
    )

    class _Hybrid:
        def search(
            self,
            query: str,
            top_k: int = 5,
            dense_k: int = 10,
            sparse_k: int = 10,
            alpha: float = 0.5,
        ):
            del query, top_k, dense_k, sparse_k, alpha
            return [
                RetrievedChunk(
                    chunk_id="c1",
                    text="公司请假制度每年有10天年假。",
                    source_file="policy.docx",
                    source_location="paragraph:1",
                    score=0.5,
                )
            ]

    pipeline.hybrid_retriever = _Hybrid()

    with patch("app.rag.pipeline.BGEReranker", side_effect=RuntimeError("model init failed")):
        pipeline.ask("年假多少天", retrieval_mode="hybrid_rerank", top_k=1)

    assert pipeline.requested_reranker_name == "bge"
    assert pipeline.active_reranker_name == "token_overlap_fallback"


def test_pipeline_passes_generation_history_to_generator(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="history_generation",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
    )
    spy_retriever = SpyRetriever()
    spy_generator = SpyGenerator()
    pipeline.retriever = spy_retriever
    pipeline.generator = spy_generator  # type: ignore[assignment]

    turns = [
        ConversationTurn(question="公司请假制度是什么", answer="每年10天"),
        ConversationTurn(question="试用期呢", answer="按比例折算"),
    ]

    result = pipeline.ask(
        question="那它怎么计算",
        retrieval_mode="dense",
        conversation_turns=turns,
    )

    assert "对话历史问题" in spy_retriever.last_query
    assert "第1轮 用户" in spy_generator.last_history
    assert result.answer == "ok"
