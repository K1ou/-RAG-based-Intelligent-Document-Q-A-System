from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol
from urllib import error, request

from app.rag.retriever import RetrievedChunk


@dataclass(slots=True)
class Citation:
    index: int
    chunk_id: str
    source_file: str
    source_location: str
    score: float
    quote_excerpt: str


@dataclass(slots=True)
class GeneratedAnswer:
    answer: str
    citations: list[Citation]
    citation_warning: str | None = None
    confidence_score: float = 0.0
    confidence_level: str = "low"


class LLMClient(Protocol):
    def generate(self, prompt: str, model: str) -> str:
        ...


def build_prompt(question: str, contexts: list[RetrievedChunk], conversation_history: str = "") -> str:
    context_lines: list[str] = []
    for idx, item in enumerate(contexts, start=1):
        context_lines.append(
            f"[C{idx}] source={item.source_file} location={item.source_location} chunk_id={item.chunk_id}\n{item.text}"
        )

    context_block = "\n\n".join(context_lines)
    history_block = ""
    if conversation_history.strip():
        history_block = (
            "对话历史（仅供消解代词与延续上下文，若与检索证据冲突请以检索证据为准）:\n"
            f"{conversation_history.strip()}\n\n"
        )
    return (
        "你是企业文档问答助手。请严格根据给定上下文作答。\n"
        "规则:\n"
        "1) 如果上下文不足以回答，请明确回复：'根据已检索内容无法确定'。\n"
        "2) 不要编造事实，不要使用上下文之外的信息。\n"
        "3) 每个关键结论后都标注引用编号，例如 [C1]、[C2]。\n"
        "4) 先给出简洁答案，再给出要点。\n\n"
        f"{history_block}"
        f"用户问题:\n{question}\n\n"
        "可用引用编号说明:\n"
        "- [C1] 表示第1条上下文，以此类推\n\n"
        f"检索上下文:\n{context_block}\n"
    )


_CITATION_PATTERN = re.compile(r"\[C(\d+)\]")
_REFUSAL_MARKERS = (
    "根据已检索内容无法确定",
    "无法确定",
    "信息不足",
)


def _extract_used_citation_indexes(answer_text: str, max_index: int) -> list[int]:
    if max_index <= 0:
        return []

    used: list[int] = []
    for match in _CITATION_PATTERN.findall(answer_text):
        idx = int(match)
        if 1 <= idx <= max_index and idx not in used:
            used.append(idx)
    return used


def _is_refusal_answer(answer_text: str) -> bool:
    normalized = answer_text.strip()
    return any(marker in normalized for marker in _REFUSAL_MARKERS)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _confidence_level(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    return "low"


def _estimate_confidence(
    *,
    citations: list[Citation],
    context_count: int,
    is_refusal: bool,
    citation_warning: str | None,
) -> tuple[float, str]:
    if is_refusal:
        score = 0.25
        return score, _confidence_level(score)

    if not citations or context_count <= 0:
        score = 0.2
        return score, _confidence_level(score)

    mean_citation_score = sum(_clamp01(float(c.score)) for c in citations) / len(citations)
    citation_coverage = min(1.0, len(citations) / min(context_count, 3))
    score = 0.7 * mean_citation_score + 0.3 * citation_coverage
    if citation_warning:
        score -= 0.15
    score = _clamp01(score)
    return score, _confidence_level(score)


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout_seconds: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, model: str) -> str:
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")

        req = request.Request(
            url=f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
        except error.URLError as exc:
            raise RuntimeError(f"Failed to call Ollama API: {exc}") from exc

        data = json.loads(body)
        return str(data.get("response", "")).strip()


class RAGGenerator:
    def __init__(self, llm_client: LLMClient, model: str = "qwen2:7b") -> None:
        self.llm_client = llm_client
        self.model = model

    def answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        conversation_history: str = "",
    ) -> GeneratedAnswer:
        if not question.strip():
            raise ValueError("question must not be empty")

        if not contexts:
            confidence_score, confidence_level = _estimate_confidence(
                citations=[],
                context_count=0,
                is_refusal=True,
                citation_warning=None,
            )
            return GeneratedAnswer(
                answer="根据已检索内容无法确定。",
                citations=[],
                confidence_score=confidence_score,
                confidence_level=confidence_level,
            )

        prompt = build_prompt(
            question=question,
            contexts=contexts,
            conversation_history=conversation_history,
        )
        response_text = self.llm_client.generate(prompt=prompt, model=self.model).strip()
        if not response_text:
            response_text = "根据已检索内容无法确定。"

        if _is_refusal_answer(response_text):
            confidence_score, confidence_level = _estimate_confidence(
                citations=[],
                context_count=len(contexts),
                is_refusal=True,
                citation_warning=None,
            )
            return GeneratedAnswer(
                answer=response_text,
                citations=[],
                confidence_score=confidence_score,
                confidence_level=confidence_level,
            )

        used_indexes = _extract_used_citation_indexes(response_text, max_index=len(contexts))
        citations = [
            Citation(
                index=idx,
                chunk_id=contexts[idx - 1].chunk_id,
                source_file=contexts[idx - 1].source_file,
                source_location=contexts[idx - 1].source_location,
                score=float(contexts[idx - 1].score),
                quote_excerpt=contexts[idx - 1].text[:180],
            )
            for idx in used_indexes
        ]

        warning: str | None = None
        if not citations:
            warning = "模型答案未包含有效引用标记，已返回空引用列表。"

        confidence_score, confidence_level = _estimate_confidence(
            citations=citations,
            context_count=len(contexts),
            is_refusal=False,
            citation_warning=warning,
        )

        return GeneratedAnswer(
            answer=response_text,
            citations=citations,
            citation_warning=warning,
            confidence_score=confidence_score,
            confidence_level=confidence_level,
        )
