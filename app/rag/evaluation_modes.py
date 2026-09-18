from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.rag.generator import GeneratedAnswer, OllamaClient
from app.rag.pipeline import EchoLLMClient, RAGPipeline


@dataclass(slots=True)
class ModeEvalItem:
    query: str
    expected_answer_substring: str
    should_abstain: bool = False
    topic: str = "general"
    expected_source_file: str = ""
    expected_source_location: str = ""


@dataclass(slots=True)
class ModeEvalResult:
    mode: str
    total_queries: int
    answer_correct_rate: float
    answer_hit_rate: float
    citation_hit_rate: float
    strict_citation_hit_rate: float
    citation_precision: float
    citation_recall: float
    refusal_correct_rate: float
    abstain_rate: float
    hallucination_proxy_rate: float
    avg_latency_ms: float
    latency_p50_ms: float
    latency_p95_ms: float


@dataclass(slots=True)
class ModeEvalRunConfig:
    embedder: str
    reranker_requested: str
    reranker_effective: str
    llm: str
    model: str
    temperature: float
    top_k: int
    alpha: float
    chunk_size: int
    chunk_overlap: int
    query_rewrite: bool
    rewrite_mode: str


@dataclass(slots=True)
class ModeEvalAggregateResult:
    mode: str
    runs: int
    total_queries: int
    answer_correct_rate_mean: float
    answer_correct_rate_std: float
    answer_correct_rate_ci95: float
    citation_precision_mean: float
    citation_precision_std: float
    citation_precision_ci95: float
    citation_recall_mean: float
    citation_recall_std: float
    citation_recall_ci95: float
    refusal_correct_rate_mean: float
    refusal_correct_rate_std: float
    refusal_correct_rate_ci95: float
    latency_p50_ms_mean: float
    latency_p50_ms_std: float
    latency_p50_ms_ci95: float
    latency_p95_ms_mean: float
    latency_p95_ms_std: float
    latency_p95_ms_ci95: float


@dataclass(slots=True)
class _ModeEvalSample:
    expected_substring: str
    should_abstain: bool
    topic: str
    expected_source_file: str
    expected_source_location: str
    answer_text: str
    citation_text: str
    citation_sources: set[tuple[str, str]]
    latency_ms: float


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if q <= 0:
        return min(values)
    if q >= 100:
        return max(values)

    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * (q / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    lower_val = sorted_values[lower]
    upper_val = sorted_values[upper]
    weight = rank - lower
    return lower_val + (upper_val - lower_val) * weight


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def _ci95(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return 1.96 * _std(values) / math.sqrt(len(values))


def load_mode_eval_items(file_path: str | Path) -> list[ModeEvalItem]:
    payload = json.loads(Path(file_path).read_text(encoding="utf-8"))
    items: list[ModeEvalItem] = []
    for row in payload:
        query = str(row.get("query", "")).strip()
        expected = str(row.get("expected_answer_substring", "")).strip()
        if not query or not expected:
            continue
        should_abstain = bool(row.get("should_abstain", False))
        topic = str(row.get("topic", "general")).strip() or "general"
        expected_source_file = str(row.get("expected_source_file", "")).strip()
        expected_source_location = str(row.get("expected_source_location", "")).strip()
        items.append(
            ModeEvalItem(
                query=query,
                expected_answer_substring=expected,
                should_abstain=should_abstain,
                topic=topic,
                expected_source_file=expected_source_file,
                expected_source_location=expected_source_location,
            )
        )
    return items


def _is_abstain(answer_text: str) -> bool:
    normalized = answer_text.strip()
    return "无法确定" in normalized


def _citations_to_text(answer: GeneratedAnswer) -> str:
    return "\n".join(c.quote_excerpt for c in answer.citations)


def _citations_to_sources(answer: GeneratedAnswer) -> set[tuple[str, str]]:
    return {(c.source_file.strip(), c.source_location.strip()) for c in answer.citations}


def _build_mode_result(mode: str, samples: list[_ModeEvalSample]) -> ModeEvalResult:
    if not samples:
        raise ValueError("samples must not be empty")

    answer_correct_count = 0
    answer_hit_count = 0
    citation_hit_count = 0
    strict_citation_hit_count = 0
    citation_tp = 0
    citation_pred_total = 0
    citation_gold_total = 0
    abstain_count = 0
    unanswerable_total = 0
    unanswerable_correct = 0
    unanswerable_not_abstain = 0
    total_latency_ms = 0.0
    latency_values: list[float] = []

    for sample in samples:
        total_latency_ms += sample.latency_ms
        latency_values.append(sample.latency_ms)
        is_abstain = _is_abstain(sample.answer_text)

        if sample.should_abstain:
            if is_abstain:
                answer_correct_count += 1
                unanswerable_correct += 1
            unanswerable_total += 1
            if not is_abstain:
                unanswerable_not_abstain += 1
        else:
            if sample.expected_substring in sample.answer_text:
                answer_correct_count += 1

        if sample.expected_substring in sample.answer_text:
            answer_hit_count += 1
        if sample.expected_substring in sample.citation_text:
            citation_hit_count += 1

        if sample.expected_source_file and sample.expected_source_location:
            expected_pair = (sample.expected_source_file, sample.expected_source_location)
            has_expected = True
            if expected_pair in sample.citation_sources:
                strict_citation_hit_count += 1
                citation_tp += 1
        elif sample.expected_substring in sample.citation_text:
            strict_citation_hit_count += 1
            has_expected = False
        else:
            has_expected = False

        if has_expected:
            citation_gold_total += 1
            citation_pred_total += len(sample.citation_sources)
        if is_abstain:
            abstain_count += 1

    total = len(samples)
    hallucination_proxy_rate = (
        unanswerable_not_abstain / unanswerable_total if unanswerable_total > 0 else 0.0
    )
    refusal_correct_rate = unanswerable_correct / unanswerable_total if unanswerable_total > 0 else 0.0
    citation_precision = citation_tp / citation_pred_total if citation_pred_total > 0 else 0.0
    citation_recall = citation_tp / citation_gold_total if citation_gold_total > 0 else 0.0

    return ModeEvalResult(
        mode=mode,
        total_queries=total,
        answer_correct_rate=answer_correct_count / total,
        answer_hit_rate=answer_hit_count / total,
        citation_hit_rate=citation_hit_count / total,
        strict_citation_hit_rate=strict_citation_hit_count / total,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        refusal_correct_rate=refusal_correct_rate,
        abstain_rate=abstain_count / total,
        hallucination_proxy_rate=hallucination_proxy_rate,
        avg_latency_ms=total_latency_ms / total,
        latency_p50_ms=_percentile(latency_values, 50.0),
        latency_p95_ms=_percentile(latency_values, 95.0),
    )


def summarize_by_topic(samples: list[_ModeEvalSample]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[_ModeEvalSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.topic, []).append(sample)

    summary: dict[str, dict[str, float]] = {}
    for topic, topic_samples in grouped.items():
        total = len(topic_samples)
        if total == 0:
            continue

        answer_hits = sum(1 for s in topic_samples if s.expected_substring in s.answer_text)
        citation_hits = sum(1 for s in topic_samples if s.expected_substring in s.citation_text)
        strict_hits = 0
        for s in topic_samples:
            if s.expected_source_file and s.expected_source_location:
                if (s.expected_source_file, s.expected_source_location) in s.citation_sources:
                    strict_hits += 1
            elif s.expected_substring in s.citation_text:
                strict_hits += 1

        abstains = sum(1 for s in topic_samples if _is_abstain(s.answer_text))
        avg_latency = sum(s.latency_ms for s in topic_samples) / total

        summary[topic] = {
            "total_queries": float(total),
            "answer_hit_rate": answer_hits / total,
            "citation_hit_rate": citation_hits / total,
            "strict_citation_hit_rate": strict_hits / total,
            "abstain_rate": abstains / total,
            "avg_latency_ms": avg_latency,
            "latency_p50_ms": _percentile([s.latency_ms for s in topic_samples], 50.0),
            "latency_p95_ms": _percentile([s.latency_ms for s in topic_samples], 95.0),
        }
    return summary


def evaluate_retrieval_modes(
    doc_files: Iterable[str | Path],
    eval_items: list[ModeEvalItem],
    persist_directory: str | Path,
    collection_name: str,
    embedder_name: str = "hash",
    llm_name: str = "echo",
    llm_model: str = "qwen2:7b",
    reranker_name: str = "bge",
    reranker_device: str = "cpu",
    llm_temperature: float = 0.0,
    modes: Iterable[str] = ("dense", "hybrid", "hybrid_rerank"),
    top_k: int = 5,
    alpha: float = 0.5,
    enable_query_rewrite: bool = True,
    rewrite_mode: str = "rule",
    ollama_timeout_seconds: int = 120,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[ModeEvalResult]:
    if not eval_items:
        raise ValueError("eval_items must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    llm_client = (
        EchoLLMClient()
        if llm_name == "echo"
        else OllamaClient(timeout_seconds=ollama_timeout_seconds)
    )
    pipeline = RAGPipeline(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedder_name=embedder_name,
        llm_client=llm_client,
        llm_model=llm_model,
        reranker_name=reranker_name,
        reranker_device=reranker_device,
    )
    pipeline.ingest_files(file_paths=doc_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    del llm_temperature

    results: list[ModeEvalResult] = []
    for mode in modes:
        normalized_mode = mode.strip().lower()
        mode_samples: list[_ModeEvalSample] = []

        for item in eval_items:
            started = time.perf_counter()
            answer = pipeline.ask(
                question=item.query,
                top_k=top_k,
                retrieval_mode=normalized_mode,
                alpha=alpha,
                enable_query_rewrite=enable_query_rewrite,
                rewrite_mode=rewrite_mode,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000

            mode_samples.append(
                _ModeEvalSample(
                    expected_substring=item.expected_answer_substring,
                    should_abstain=item.should_abstain,
                    topic=item.topic,
                    expected_source_file=item.expected_source_file,
                    expected_source_location=item.expected_source_location,
                    answer_text=answer.answer,
                    citation_text=_citations_to_text(answer),
                    citation_sources=_citations_to_sources(answer),
                    latency_ms=elapsed_ms,
                )
            )

        results.append(_build_mode_result(normalized_mode, mode_samples))

    return results


def evaluate_retrieval_modes_with_topics(
    doc_files: Iterable[str | Path],
    eval_items: list[ModeEvalItem],
    persist_directory: str | Path,
    collection_name: str,
    embedder_name: str = "hash",
    llm_name: str = "echo",
    llm_model: str = "qwen2:7b",
    reranker_name: str = "bge",
    reranker_device: str = "cpu",
    llm_temperature: float = 0.0,
    modes: Iterable[str] = ("dense", "hybrid", "hybrid_rerank"),
    top_k: int = 5,
    alpha: float = 0.5,
    enable_query_rewrite: bool = True,
    rewrite_mode: str = "rule",
    ollama_timeout_seconds: int = 120,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> tuple[list[ModeEvalResult], dict[str, dict[str, dict[str, float]]], ModeEvalRunConfig]:
    if not eval_items:
        raise ValueError("eval_items must not be empty")

    llm_client = (
        EchoLLMClient()
        if llm_name == "echo"
        else OllamaClient(timeout_seconds=ollama_timeout_seconds)
    )
    pipeline = RAGPipeline(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedder_name=embedder_name,
        llm_client=llm_client,
        llm_model=llm_model,
        reranker_name=reranker_name,
        reranker_device=reranker_device,
    )
    pipeline.ingest_files(file_paths=doc_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    mode_results: list[ModeEvalResult] = []
    topic_results: dict[str, dict[str, dict[str, float]]] = {}

    for mode in modes:
        normalized_mode = mode.strip().lower()
        mode_samples: list[_ModeEvalSample] = []

        for item in eval_items:
            started = time.perf_counter()
            answer = pipeline.ask(
                question=item.query,
                top_k=top_k,
                retrieval_mode=normalized_mode,
                alpha=alpha,
                enable_query_rewrite=enable_query_rewrite,
                rewrite_mode=rewrite_mode,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000

            mode_samples.append(
                _ModeEvalSample(
                    expected_substring=item.expected_answer_substring,
                    should_abstain=item.should_abstain,
                    topic=item.topic,
                    expected_source_file=item.expected_source_file,
                    expected_source_location=item.expected_source_location,
                    answer_text=answer.answer,
                    citation_text=_citations_to_text(answer),
                    citation_sources=_citations_to_sources(answer),
                    latency_ms=elapsed_ms,
                )
            )

        mode_results.append(_build_mode_result(normalized_mode, mode_samples))
        topic_results[normalized_mode] = summarize_by_topic(mode_samples)

    run_config = ModeEvalRunConfig(
        embedder=embedder_name,
        reranker_requested=pipeline.requested_reranker_name,
        reranker_effective=pipeline.active_reranker_name,
        llm=llm_name,
        model=llm_model,
        temperature=llm_temperature,
        top_k=top_k,
        alpha=alpha,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        query_rewrite=enable_query_rewrite,
        rewrite_mode=rewrite_mode,
    )

    return mode_results, topic_results, run_config


def aggregate_mode_results_by_runs(
    run_results: list[list[ModeEvalResult]],
) -> list[ModeEvalAggregateResult]:
    if not run_results:
        return []

    grouped: dict[str, list[ModeEvalResult]] = {}
    for rows in run_results:
        for row in rows:
            grouped.setdefault(row.mode, []).append(row)

    aggregates: list[ModeEvalAggregateResult] = []
    for mode in sorted(grouped.keys()):
        rows = grouped[mode]
        answer_correct_values = [r.answer_correct_rate for r in rows]
        citation_precision_values = [r.citation_precision for r in rows]
        citation_recall_values = [r.citation_recall for r in rows]
        refusal_correct_values = [r.refusal_correct_rate for r in rows]
        latency_p50_values = [r.latency_p50_ms for r in rows]
        latency_p95_values = [r.latency_p95_ms for r in rows]

        aggregates.append(
            ModeEvalAggregateResult(
                mode=mode,
                runs=len(rows),
                total_queries=rows[0].total_queries,
                answer_correct_rate_mean=_mean(answer_correct_values),
                answer_correct_rate_std=_std(answer_correct_values),
                answer_correct_rate_ci95=_ci95(answer_correct_values),
                citation_precision_mean=_mean(citation_precision_values),
                citation_precision_std=_std(citation_precision_values),
                citation_precision_ci95=_ci95(citation_precision_values),
                citation_recall_mean=_mean(citation_recall_values),
                citation_recall_std=_std(citation_recall_values),
                citation_recall_ci95=_ci95(citation_recall_values),
                refusal_correct_rate_mean=_mean(refusal_correct_values),
                refusal_correct_rate_std=_std(refusal_correct_values),
                refusal_correct_rate_ci95=_ci95(refusal_correct_values),
                latency_p50_ms_mean=_mean(latency_p50_values),
                latency_p50_ms_std=_std(latency_p50_values),
                latency_p50_ms_ci95=_ci95(latency_p50_values),
                latency_p95_ms_mean=_mean(latency_p95_values),
                latency_p95_ms_std=_std(latency_p95_values),
                latency_p95_ms_ci95=_ci95(latency_p95_values),
            )
        )

    return aggregates
