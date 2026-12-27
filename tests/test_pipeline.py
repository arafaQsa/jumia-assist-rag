import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import chunk_document
from rag.prompts import build_prompt, detect_language
from rag.retrieval import TfidfRetriever, has_sufficient_evidence, tokenize


def sample_document():
    return {
        "source_title": "Return Policy",
        "source_url": "https://example.com/returns",
        "language": "en",
        "accessed_at": "2026-12-27",
        "text": "# Returns\n\nCustomers can return an eligible item within the stated period.\n\n# Refunds\n\nRefunds follow the refund policy.",
    }


def test_chunking_preserves_metadata():
    chunks = chunk_document(sample_document())
    assert len(chunks) == 2
    assert chunks[0].section == "Returns"
    assert chunks[0].source_url == "https://example.com/returns"


def test_tfidf_retrieval_ranks_matching_chunk_first():
    chunks = [chunk.to_dict() for chunk in chunk_document(sample_document())]
    results = TfidfRetriever(chunks).search("return eligible item", top_k=2)
    assert results[0]["section"] == "Returns"
    assert has_sufficient_evidence(results, threshold=0.01)
    assert not has_sufficient_evidence(results, threshold=1.1)


def test_prompt_and_language_detection():
    chunks = [chunk.to_dict() for chunk in chunk_document(sample_document())]
    prompt = build_prompt("How do returns work?", chunks)
    assert "Answer only from the evidence" in prompt
    assert "Return Policy" in prompt
    assert detect_language("إزاي أرجع المنتج؟") == "ar"
    assert detect_language("How do I return an item?") == "en"
