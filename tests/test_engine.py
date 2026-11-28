"""
Automated Unit and Integration Tests for DocuMind.
Tests Document Parsing, RAG Hybrid Search, Information Extraction,
Persona Summarization, and Study Flashcard Generation.
"""

import sys
from pathlib import Path
import pytest

# Ensure root directory is on sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from src.document_parser import parse_document, ParsedDocument
from src.rag_engine import RAGEngine
from src.extractor import InformationExtractor
from src.summarizer import DocumentSummarizer
from src.study_tools import StudyTools


def test_pdf_parsing():
    pdf_path = root_dir / "sample_docs" / "sample_academic_paper.pdf"
    assert pdf_path.exists(), "Sample PDF file should exist."

    doc = parse_document(pdf_path, filename="sample_academic_paper.pdf")
    assert doc.total_pages >= 1
    assert doc.total_words > 20
    assert "DocuMind Research Demo Document" in doc.full_text
    assert doc.pages[0].page_number == 1


def test_text_parsing():
    txt_path = root_dir / "sample_docs" / "student_lecture_notes.txt"
    assert txt_path.exists(), "Sample text file should exist."

    doc = parse_document(txt_path, filename="student_lecture_notes.txt")
    assert doc.total_pages >= 1
    assert doc.total_words > 100
    assert "Polymorphism" in doc.full_text


def test_rag_indexing_and_search():
    pdf_path = root_dir / "sample_docs" / "sample_academic_paper.pdf"
    doc = parse_document(pdf_path, filename="sample_academic_paper.pdf")

    rag = RAGEngine(chunk_size=300, chunk_overlap=50)
    rag.index_documents([doc])

    assert rag.is_indexed
    assert len(rag.chunks) > 0

    # Test query
    results = rag.search("neural document parsing fidelity", top_k=2)
    assert len(results) > 0
    assert results[0].chunk.document_name == "sample_academic_paper.pdf"
    assert results[0].score > 0

    # Test context builder
    context, citations = rag.build_context(results)
    assert len(context) > 0
    assert len(citations) > 0
    assert citations[0]["document"] == "sample_academic_paper.pdf"

    # Test offline extractive QA
    qa_res = rag.offline_extractive_answer("What is the accuracy and growth?", results)
    assert "answer" in qa_res
    assert len(qa_res["citations"]) > 0


def test_information_extractor():
    pdf_path = root_dir / "sample_docs" / "sample_academic_paper.pdf"
    doc = parse_document(pdf_path, filename="sample_academic_paper.pdf")

    extractor = InformationExtractor()
    entities = extractor.extract_entities(doc)

    assert "dates" in entities
    assert "metrics" in entities
    assert "emails" in entities

    # Check that 2026 or December date was captured
    date_values = [d["value"] for d in entities["dates"]]
    assert any("2026" in d for d in date_values)

    # Check metric captured (45.2% or 98.5%)
    metric_values = [m["value"] for m in entities["metrics"]]
    assert any("%" in m for m in metric_values)

    # Check email captured
    email_values = [e["value"] for e in entities["emails"]]
    assert any("team@documind.io" in e for e in email_values)


def test_study_tools_flashcards():
    txt_path = root_dir / "sample_docs" / "student_lecture_notes.txt"
    doc = parse_document(txt_path, filename="student_lecture_notes.txt")

    study = StudyTools()
    cards = study.generate_flashcards(doc, num_cards=4)
    assert len(cards) > 0
    assert hasattr(cards[0], "front")
    assert hasattr(cards[0], "back")

    # Test Anki CSV export
    csv_str = study.export_flashcards_csv(cards)
    assert "Front,Back,Page,Category" in csv_str


def test_persona_summarizer():
    txt_path = root_dir / "sample_docs" / "student_lecture_notes.txt"
    doc = parse_document(txt_path, filename="student_lecture_notes.txt")

    summarizer = DocumentSummarizer()
    summary = summarizer.summarize(doc, persona="student", length="concise")

    assert "content" in summary
    assert "Student" in summary["title"]
    assert len(summary["content"]) > 50


if __name__ == "__main__":
    pytest.main(["-v", __file__])
