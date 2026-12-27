import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from rag.embeddings import SentenceTransformerEmbedder
from rag.generation import GeminiGenerator
from rag.guards import GUARD_MESSAGES, classify_scope
from rag.ingestion import load_chunks
from rag.prompts import ABSTENTION_MESSAGES, detect_language
from rag.retrieval import DenseRetriever, has_sufficient_evidence

DENSE_THRESHOLD = 0.80


def expected_hit(row, evidence):
    expected = [part.strip() for part in row["expected_source"].split("|") if part.strip()]
    if not expected:
        return ""
    top_titles = [item["source_title"] for item in evidence[:3]]
    return "yes" if any(title in expected for title in top_titles) else "no"


def main():
    chunks = load_chunks(BASE_DIR / "data" / "processed" / "chunks.json")
    embeddings = np.load(BASE_DIR / "data" / "processed" / "embeddings.npy")
    retriever = DenseRetriever(chunks, embeddings, SentenceTransformerEmbedder())
    generator = GeminiGenerator()
    rows = list(
        csv.DictReader(
            open(BASE_DIR / "data" / "evaluation" / "test_questions.csv", encoding="utf-8")
        )
    )
    results = []
    for row in rows:
        question = row["question"]
        language = detect_language(question)
        started = time.time()
        evidence = retriever.search(question, top_k=4)
        retrieval_seconds = time.time() - started
        generation_seconds = 0.0
        if classify_scope(question) == "live_data":
            behavior = "abstain_live_data"
            answer = GUARD_MESSAGES[language]
        elif not has_sufficient_evidence(evidence, DENSE_THRESHOLD):
            behavior = "abstain_outside_corpus"
            answer = ABSTENTION_MESSAGES[language]
        else:
            started = time.time()
            try:
                answer = generator.generate(question, evidence)
                behavior = "answer"
            except Exception as error:
                answer = f"GENERATION_ERROR: {error}"
                behavior = "generation_error"
            generation_seconds = time.time() - started
        results.append(
            {
                "id": row["id"],
                "language": row["language"],
                "category": row["category"],
                "question": question,
                "expected_behavior": row["expected_behavior"],
                "actual_behavior": behavior,
                "retrieval_hit_at_3": expected_hit(row, evidence),
                "top_sources": "; ".join(
                    f"{item['source_title']} ({item['score']:.3f})" for item in evidence
                ),
                "retrieval_seconds": round(retrieval_seconds, 2),
                "generation_seconds": round(generation_seconds, 2),
                "answer": answer,
            }
        )
        print(row["id"], behavior, results[-1]["retrieval_hit_at_3"], flush=True)
    output = BASE_DIR / "data" / "evaluation" / "final_results.csv"
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps({"questions": len(results), "output": str(output)}))


if __name__ == "__main__":
    main()
