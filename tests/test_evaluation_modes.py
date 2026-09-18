from __future__ import annotations

from pathlib import Path

import docx

from app.rag.evaluation_modes import (
    ModeEvalResult,
    aggregate_mode_results_by_runs,
    evaluate_retrieval_modes,
    load_mode_eval_items,
)


def test_load_mode_eval_items_filters_invalid_rows(tmp_path: Path) -> None:
    payload = """
    [
      {"query": "q1", "expected_answer_substring": "a1", "should_abstain": true},
      {"query": "", "expected_answer_substring": "x"},
      {"query": "q2", "expected_answer_substring": "a2"}
    ]
    """.strip()
    data = tmp_path / "eval.json"
    data.write_text(payload, encoding="utf-8")

    items = load_mode_eval_items(data)

    assert len(items) == 2
    assert items[0].should_abstain is True
    assert items[1].query == "q2"


def test_evaluate_retrieval_modes_returns_rows(tmp_path: Path) -> None:
    doc = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("请假制度：每年有10天年假。")
    document.add_paragraph("试用期员工年假按比例折算。")
    document.save(doc)

    eval_json = tmp_path / "eval.json"
    eval_json.write_text(
        """
        [
          {"query": "年假多少天", "expected_answer_substring": "年假", "should_abstain": false},
          {"query": "美国税法条款", "expected_answer_substring": "无法确定", "should_abstain": true}
        ]
        """.strip(),
        encoding="utf-8",
    )

    items = load_mode_eval_items(eval_json)
    rows = evaluate_retrieval_modes(
        doc_files=[doc],
        eval_items=items,
        persist_directory=tmp_path / "store",
        collection_name="eval_modes_test",
        embedder_name="hash",
        llm_name="echo",
        modes=["dense", "hybrid"],
        top_k=3,
    )

    assert len(rows) == 2
    assert rows[0].mode == "dense"
    assert rows[1].mode == "hybrid"
    assert rows[0].total_queries == 2
    assert 0.0 <= rows[0].answer_correct_rate <= 1.0
    assert 0.0 <= rows[0].answer_hit_rate <= 1.0
    assert 0.0 <= rows[0].citation_hit_rate <= 1.0
    assert 0.0 <= rows[0].citation_precision <= 1.0
    assert 0.0 <= rows[0].citation_recall <= 1.0
    assert 0.0 <= rows[0].refusal_correct_rate <= 1.0
    assert 0.0 <= rows[0].hallucination_proxy_rate <= 1.0
    assert rows[0].latency_p50_ms >= 0.0
    assert rows[0].latency_p95_ms >= rows[0].latency_p50_ms


def test_aggregate_mode_results_by_runs_returns_ci_fields() -> None:
    run1 = [
        ModeEvalResult(
            mode="hybrid",
            total_queries=10,
            answer_correct_rate=0.7,
            answer_hit_rate=0.8,
            citation_hit_rate=0.6,
            strict_citation_hit_rate=0.5,
            citation_precision=0.6,
            citation_recall=0.5,
            refusal_correct_rate=0.8,
            abstain_rate=0.2,
            hallucination_proxy_rate=0.1,
            avg_latency_ms=100.0,
            latency_p50_ms=80.0,
            latency_p95_ms=150.0,
        )
    ]
    run2 = [
        ModeEvalResult(
            mode="hybrid",
            total_queries=10,
            answer_correct_rate=0.9,
            answer_hit_rate=0.9,
            citation_hit_rate=0.7,
            strict_citation_hit_rate=0.6,
            citation_precision=0.7,
            citation_recall=0.6,
            refusal_correct_rate=0.9,
            abstain_rate=0.3,
            hallucination_proxy_rate=0.0,
            avg_latency_ms=120.0,
            latency_p50_ms=90.0,
            latency_p95_ms=180.0,
        )
    ]

    agg = aggregate_mode_results_by_runs([run1, run2])

    assert len(agg) == 1
    row = agg[0]
    assert row.mode == "hybrid"
    assert row.runs == 2
    assert row.answer_correct_rate_mean > 0.0
    assert row.answer_correct_rate_std > 0.0
    assert row.answer_correct_rate_ci95 > 0.0
    assert row.latency_p95_ms_mean >= row.latency_p50_ms_mean
