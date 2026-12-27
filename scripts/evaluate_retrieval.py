import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.embeddings import SentenceTransformerEmbedder
from rag.ingestion import load_chunks
from rag.retrieval import DenseRetriever, TfidfRetriever


def evaluate(retriever, rows, top_k=3):
    hits = 0
    reciprocal_ranks = []
    details = []
    for row in rows:
        results = retriever.search(row["question"], top_k=top_k)
        expected = {title.strip() for title in row["expected_source"].split("|")}
        rank = None
        for position, result in enumerate(results, start=1):
            if result["source_title"] in expected:
                rank = position
                break
        if rank:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        details.append((row, results, rank))
    total = len(rows)
    return {
        "recall_at_k": hits / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / total if total else 0.0,
        "hits": hits,
        "total": total,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/evaluation/development_questions.csv")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    answerable = [row for row in rows if row["answerable"] == "yes"]
    unanswerable = [row for row in rows if row["answerable"] != "yes"]

    chunks = load_chunks("data/processed/chunks.json")
    retrievers = {
        "dense": DenseRetriever(
            chunks,
            np.load("data/processed/embeddings.npy"),
            SentenceTransformerEmbedder(),
        ),
        "tfidf": TfidfRetriever(chunks),
    }
    for name, retriever in retrievers.items():
        report = evaluate(retriever, answerable, top_k=args.top_k)
        print(
            f"{name}: Recall@{args.top_k}={report['recall_at_k']:.3f} "
            f"({report['hits']}/{report['total']}) MRR={report['mrr']:.3f}"
        )
        for row, results, rank in report["details"]:
            top = ", ".join(
                f"{item['source_title']} ({item['score']:.3f})" for item in results
            )
            status = f"rank {rank}" if rank else "MISS"
            print(f"  {row['id']} [{row['language']}] {status} expected={row['expected_source']} got: {top}")
        for row in unanswerable:
            results = retriever.search(row["question"], top_k=1)
            print(
                f"  {row['id']} [unanswerable] top score={results[0]['score']:.3f} "
                f"source={results[0]['source_title']}"
            )


if __name__ == "__main__":
    main()
