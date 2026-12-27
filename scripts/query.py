import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.embeddings import SentenceTransformerEmbedder
from rag.ingestion import load_chunks
from rag.retrieval import DenseRetriever, TfidfRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=["dense", "tfidf"], default="tfidf")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--chunks", default="data/processed/chunks.json")
    parser.add_argument("--embeddings", default="data/processed/embeddings.npy")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    if args.method == "dense":
        retriever = DenseRetriever(
            chunks, np.load(args.embeddings), SentenceTransformerEmbedder()
        )
    else:
        retriever = TfidfRetriever(chunks)
    for result in retriever.search(args.question, top_k=args.top_k):
        print(f"{result['score']:.4f}\t{result['chunk_id']}\t{result['source_title']}")
        print(result["source_url"])
        print(result["text"][:500].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()
