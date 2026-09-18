from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.evaluation_modes import (
    ModeEvalAggregateResult,
    ModeEvalRunConfig,
    ModeEvalResult,
    aggregate_mode_results_by_runs,
    evaluate_retrieval_modes_with_topics,
    load_mode_eval_items,
)


def _parse_modes(raw: str) -> list[str]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("modes must not be empty")
    return values


def _print_results(rows: list[ModeEvalResult]) -> None:
    print(
        "mode,total_queries,answer_correct_rate,citation_precision,citation_recall,refusal_correct_rate,"
        "answer_hit_rate,citation_hit_rate,strict_citation_hit_rate,abstain_rate,hallucination_proxy_rate,"
        "avg_latency_ms,latency_p50_ms,latency_p95_ms"
    )
    for row in rows:
        print(
            f"{row.mode},{row.total_queries},{row.answer_correct_rate:.4f},{row.citation_precision:.4f},"
            f"{row.citation_recall:.4f},{row.refusal_correct_rate:.4f},{row.answer_hit_rate:.4f},"
            f"{row.citation_hit_rate:.4f},{row.strict_citation_hit_rate:.4f},{row.abstain_rate:.4f},"
            f"{row.hallucination_proxy_rate:.4f},{row.avg_latency_ms:.2f},"
            f"{row.latency_p50_ms:.2f},{row.latency_p95_ms:.2f}"
        )


def _write_csv(rows: list[ModeEvalResult], run_config: ModeEvalRunConfig, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mode",
                "total_queries",
                "answer_correct_rate",
                "answer_hit_rate",
                "citation_hit_rate",
                "strict_citation_hit_rate",
                "citation_precision",
                "citation_recall",
                "refusal_correct_rate",
                "abstain_rate",
                "hallucination_proxy_rate",
                "avg_latency_ms",
                "latency_p50_ms",
                "latency_p95_ms",
                "embedder",
                "reranker_requested",
                "reranker_effective",
                "llm",
                "model",
                "temperature",
                "top_k",
                "alpha",
                "chunk_size",
                "chunk_overlap",
                "query_rewrite",
                "rewrite_mode",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.mode,
                    row.total_queries,
                    f"{row.answer_correct_rate:.4f}",
                    f"{row.answer_hit_rate:.4f}",
                    f"{row.citation_hit_rate:.4f}",
                    f"{row.strict_citation_hit_rate:.4f}",
                    f"{row.citation_precision:.4f}",
                    f"{row.citation_recall:.4f}",
                    f"{row.refusal_correct_rate:.4f}",
                    f"{row.abstain_rate:.4f}",
                    f"{row.hallucination_proxy_rate:.4f}",
                    f"{row.avg_latency_ms:.2f}",
                    f"{row.latency_p50_ms:.2f}",
                    f"{row.latency_p95_ms:.2f}",
                    run_config.embedder,
                    run_config.reranker_requested,
                    run_config.reranker_effective,
                    run_config.llm,
                    run_config.model,
                    f"{run_config.temperature:.2f}",
                    run_config.top_k,
                    f"{run_config.alpha:.2f}",
                    run_config.chunk_size,
                    run_config.chunk_overlap,
                    run_config.query_rewrite,
                    run_config.rewrite_mode,
                ]
            )


def _write_topic_json(topic_summary: dict[str, dict[str, dict[str, float]]], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(topic_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_aggregate_csv(rows: list[ModeEvalAggregateResult], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mode",
                "runs",
                "total_queries",
                "answer_correct_rate_mean",
                "answer_correct_rate_std",
                "answer_correct_rate_ci95",
                "citation_precision_mean",
                "citation_precision_std",
                "citation_precision_ci95",
                "citation_recall_mean",
                "citation_recall_std",
                "citation_recall_ci95",
                "refusal_correct_rate_mean",
                "refusal_correct_rate_std",
                "refusal_correct_rate_ci95",
                "latency_p50_ms_mean",
                "latency_p50_ms_std",
                "latency_p50_ms_ci95",
                "latency_p95_ms_mean",
                "latency_p95_ms_std",
                "latency_p95_ms_ci95",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.mode,
                    row.runs,
                    row.total_queries,
                    f"{row.answer_correct_rate_mean:.4f}",
                    f"{row.answer_correct_rate_std:.4f}",
                    f"{row.answer_correct_rate_ci95:.4f}",
                    f"{row.citation_precision_mean:.4f}",
                    f"{row.citation_precision_std:.4f}",
                    f"{row.citation_precision_ci95:.4f}",
                    f"{row.citation_recall_mean:.4f}",
                    f"{row.citation_recall_std:.4f}",
                    f"{row.citation_recall_ci95:.4f}",
                    f"{row.refusal_correct_rate_mean:.4f}",
                    f"{row.refusal_correct_rate_std:.4f}",
                    f"{row.refusal_correct_rate_ci95:.4f}",
                    f"{row.latency_p50_ms_mean:.2f}",
                    f"{row.latency_p50_ms_std:.2f}",
                    f"{row.latency_p50_ms_ci95:.2f}",
                    f"{row.latency_p95_ms_mean:.2f}",
                    f"{row.latency_p95_ms_std:.2f}",
                    f"{row.latency_p95_ms_ci95:.2f}",
                ]
            )


def _write_aggregate_json(rows: list[ModeEvalAggregateResult], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "mode": row.mode,
            "runs": row.runs,
            "total_queries": row.total_queries,
            "answer_correct_rate": {
                "mean": row.answer_correct_rate_mean,
                "std": row.answer_correct_rate_std,
                "ci95": row.answer_correct_rate_ci95,
            },
            "citation_precision": {
                "mean": row.citation_precision_mean,
                "std": row.citation_precision_std,
                "ci95": row.citation_precision_ci95,
            },
            "citation_recall": {
                "mean": row.citation_recall_mean,
                "std": row.citation_recall_std,
                "ci95": row.citation_recall_ci95,
            },
            "refusal_correct_rate": {
                "mean": row.refusal_correct_rate_mean,
                "std": row.refusal_correct_rate_std,
                "ci95": row.refusal_correct_rate_ci95,
            },
            "latency_p50_ms": {
                "mean": row.latency_p50_ms_mean,
                "std": row.latency_p50_ms_std,
                "ci95": row.latency_p50_ms_ci95,
            },
            "latency_p95_ms": {
                "mean": row.latency_p95_ms_mean,
                "std": row.latency_p95_ms_std,
                "ci95": row.latency_p95_ms_ci95,
            },
        }
        for row in rows
    ]
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_aggregate_markdown(rows: list[ModeEvalAggregateResult], out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Mode Evaluation Aggregate Summary",
        "",
        "| mode | runs | answer_correct(mean+-ci95) | citation_precision(mean+-ci95) | citation_recall(mean+-ci95) | refusal_correct(mean+-ci95) | p50(ms mean+-ci95) | p95(ms mean+-ci95) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row.mode} | {row.runs} | "
            f"{row.answer_correct_rate_mean:.4f} +- {row.answer_correct_rate_ci95:.4f} | "
            f"{row.citation_precision_mean:.4f} +- {row.citation_precision_ci95:.4f} | "
            f"{row.citation_recall_mean:.4f} +- {row.citation_recall_ci95:.4f} | "
            f"{row.refusal_correct_rate_mean:.4f} +- {row.refusal_correct_rate_ci95:.4f} | "
            f"{row.latency_p50_ms_mean:.2f} +- {row.latency_p50_ms_ci95:.2f} | "
            f"{row.latency_p95_ms_mean:.2f} +- {row.latency_p95_ms_ci95:.2f} |"
        )
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate dense/hybrid/hybrid_rerank baseline")
    parser.add_argument("--docs", nargs="+", required=True, help="Docx/PDF files")
    parser.add_argument("--eval-json", required=True, help="Evaluation dataset JSON")
    parser.add_argument("--store-dir", default="vectorstore/mode_eval")
    parser.add_argument("--collection", default="mode_eval_docs")
    parser.add_argument("--embedder", choices=["hash", "bge"], default="bge")
    parser.add_argument("--llm", choices=["echo", "ollama"], default="echo")
    parser.add_argument("--model", default="qwen2:7b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--reranker",
        choices=["bge", "token_overlap"],
        default="bge",
        help="Reranker used by hybrid_rerank mode",
    )
    parser.add_argument("--reranker-device", default="cpu")
    parser.add_argument("--modes", default="dense,hybrid,hybrid_rerank")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--query-rewrite", action="store_true")
    parser.add_argument("--rewrite-mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--max-items", type=int, default=0, help="Use first N eval items (0 means all)")
    parser.add_argument("--runs", type=int, default=1, help="Repeat full evaluation runs for aggregate stats")
    parser.add_argument("--ollama-timeout", type=int, default=300, help="Ollama request timeout in seconds")
    parser.add_argument("--out-csv", default="vectorstore/mode_eval/results_modes.csv")
    parser.add_argument("--out-topic-json", default="vectorstore/mode_eval/results_modes_topics.json")
    parser.add_argument("--out-aggregate-csv", default="vectorstore/mode_eval/results_modes_aggregate.csv")
    parser.add_argument("--out-aggregate-json", default="vectorstore/mode_eval/results_modes_aggregate.json")
    parser.add_argument("--out-aggregate-md", default="vectorstore/mode_eval/results_modes_aggregate.md")
    args = parser.parse_args()

    doc_files = [Path(x) for x in args.docs]
    eval_items = load_mode_eval_items(args.eval_json)
    if args.max_items > 0:
        eval_items = eval_items[: args.max_items]
    modes = _parse_modes(args.modes)

    store_dir = Path(args.store_dir)
    if store_dir.exists():
        shutil.rmtree(store_dir)

    all_runs: list[list[ModeEvalResult]] = []
    topic_summary: dict[str, dict[str, dict[str, float]]] = {}
    run_config: ModeEvalRunConfig | None = None
    rows: list[ModeEvalResult] = []
    for run_idx in range(args.runs):
        run_store_dir = store_dir / f"run_{run_idx + 1}" if args.runs > 1 else store_dir
        if run_store_dir.exists():
            shutil.rmtree(run_store_dir)

        rows, topic_summary, run_config = evaluate_retrieval_modes_with_topics(
            doc_files=doc_files,
            eval_items=eval_items,
            persist_directory=run_store_dir,
            collection_name=args.collection,
            embedder_name=args.embedder,
            llm_name=args.llm,
            llm_model=args.model,
            reranker_name=args.reranker,
            reranker_device=args.reranker_device,
            llm_temperature=args.temperature,
            modes=modes,
            top_k=args.top_k,
            alpha=args.alpha,
            enable_query_rewrite=args.query_rewrite,
            rewrite_mode=args.rewrite_mode,
            ollama_timeout_seconds=args.ollama_timeout,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        all_runs.append(rows)

    if run_config is None:
        raise RuntimeError("Evaluation did not produce run_config")

    aggregate_rows = aggregate_mode_results_by_runs(all_runs)

    print(
        "run_config,"
        f"embedder={run_config.embedder},"
        f"reranker_requested={run_config.reranker_requested},"
        f"reranker_effective={run_config.reranker_effective},"
        f"llm={run_config.llm},"
        f"model={run_config.model},"
        f"temperature={run_config.temperature:.2f},"
        f"top_k={run_config.top_k},"
        f"alpha={run_config.alpha:.2f},"
        f"chunk_size={run_config.chunk_size},"
        f"chunk_overlap={run_config.chunk_overlap},"
        f"query_rewrite={run_config.query_rewrite},"
        f"rewrite_mode={run_config.rewrite_mode}"
    )
    _print_results(rows)
    _write_csv(rows, run_config, Path(args.out_csv))
    _write_topic_json(topic_summary, Path(args.out_topic_json))
    _write_aggregate_csv(aggregate_rows, Path(args.out_aggregate_csv))
    _write_aggregate_json(aggregate_rows, Path(args.out_aggregate_json))
    _write_aggregate_markdown(aggregate_rows, Path(args.out_aggregate_md))
    print(f"Saved CSV to: {args.out_csv}")
    print(f"Saved topic summary JSON to: {args.out_topic_json}")
    print(f"Saved aggregate CSV to: {args.out_aggregate_csv}")
    print(f"Saved aggregate JSON to: {args.out_aggregate_json}")
    print(f"Saved aggregate Markdown to: {args.out_aggregate_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
