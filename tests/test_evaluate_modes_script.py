from __future__ import annotations

import csv

from app.rag.evaluation_modes import ModeEvalResult, ModeEvalRunConfig
from scripts.evaluate_modes import _write_csv


def test_write_csv_contains_run_config_columns(tmp_path) -> None:
    rows = [
        ModeEvalResult(
            mode="hybrid_rerank",
            total_queries=10,
            answer_correct_rate=0.65,
            answer_hit_rate=0.7,
            citation_hit_rate=0.6,
            strict_citation_hit_rate=0.5,
            citation_precision=0.55,
            citation_recall=0.5,
            refusal_correct_rate=0.9,
            abstain_rate=0.4,
            hallucination_proxy_rate=0.1,
            avg_latency_ms=123.45,
            latency_p50_ms=90.0,
            latency_p95_ms=180.0,
        )
    ]
    cfg = ModeEvalRunConfig(
        embedder="bge",
        reranker_requested="bge",
        reranker_effective="bge",
        llm="echo",
        model="qwen2:7b",
        temperature=0.0,
        top_k=5,
        alpha=0.5,
        chunk_size=500,
        chunk_overlap=50,
        query_rewrite=True,
        rewrite_mode="rule",
    )
    out = tmp_path / "out.csv"

    _write_csv(rows, cfg, out)

    with out.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        data = list(reader)

    assert len(data) == 1
    row = data[0]
    assert row["answer_correct_rate"] == "0.6500"
    assert row["citation_precision"] == "0.5500"
    assert row["citation_recall"] == "0.5000"
    assert row["refusal_correct_rate"] == "0.9000"
    assert row["latency_p50_ms"] == "90.00"
    assert row["latency_p95_ms"] == "180.00"
    assert row["reranker_requested"] == "bge"
    assert row["reranker_effective"] == "bge"
    assert row["embedder"] == "bge"
    assert row["chunk_size"] == "500"
    assert row["chunk_overlap"] == "50"
    assert row["query_rewrite"] == "True"
