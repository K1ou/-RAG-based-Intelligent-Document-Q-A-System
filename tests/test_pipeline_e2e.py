from pathlib import Path

import docx

from app.rag.pipeline import EchoLLMClient, RAGPipeline


def test_pipeline_ingest_and_chat_smoke(tmp_path: Path) -> None:
    docx_path = tmp_path / "policy.docx"
    document = docx.Document()
    document.add_paragraph("公司请假制度每年有10天年假。")
    document.save(docx_path)

    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="phase1_step7_smoke",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
    )

    inserted = pipeline.ingest_files([docx_path], chunk_size=100, chunk_overlap=10)
    assert inserted >= 1

    answer = pipeline.ask("公司请假制度每年有10天年假。", top_k=3)
    assert "基于检索内容" in answer.answer
    if answer.citations:
        assert answer.citations[0].source_file == "policy.docx"
    else:
        assert answer.citation_warning


def test_pipeline_reingest_same_file_replaces_same_version(tmp_path: Path) -> None:
    docx_path = tmp_path / "policy.docx"
    document = docx.Document()
    document.add_paragraph("公司请假制度每年有10天年假。")
    document.add_paragraph("试用期员工年假按比例折算。")
    document.add_paragraph("病假需提交医院证明。")
    document.save(docx_path)

    pipeline = RAGPipeline(
        persist_directory=tmp_path / "vectorstore",
        collection_name="phase4_step7_pipeline_replace",
        embedder_name="hash",
        llm_client=EchoLLMClient(),
    )

    first_inserted = pipeline.ingest_files([docx_path], chunk_size=200, chunk_overlap=20)
    first_count = pipeline.store.count()
    assert first_inserted >= 1
    assert first_count >= 1

    second_inserted = pipeline.ingest_files([docx_path], chunk_size=50, chunk_overlap=10)
    second_count = pipeline.store.count()

    assert second_inserted >= 1
    assert second_count == second_inserted
