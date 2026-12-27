import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.embeddings import SentenceTransformerEmbedder
from rag.ingestion import build_chunks, save_chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="data/sources")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    chunks = build_chunks(args.source_dir)
    if not chunks:
        raise SystemExit("No chunks built. Add vetted source files to data/sources first.")
    output_dir = Path(args.output_dir)
    save_chunks(chunks, output_dir / "chunks.json")
    print(f"Chunks: {len(chunks)}")
    for chunk in chunks:
        print(f"{chunk.chunk_id}\t{chunk.source_title}\t{chunk.section}\t{len(chunk.text)} chars")
    if args.skip_embeddings:
        return
    embedder = SentenceTransformerEmbedder()
    texts = [f"{chunk.source_title}. {chunk.section}. {chunk.text}" for chunk in chunks]
    embeddings = embedder.encode_passages(texts)
    np.save(output_dir / "embeddings.npy", embeddings)
    chunks_per_source = {}
    for chunk in chunks:
        chunks_per_source[chunk.source_title] = (
            chunks_per_source.get(chunk.source_title, 0) + 1
        )
    metadata = {
        "embedding_model": embedder.model_name,
        "chunk_count": len(chunks),
        "chunks_per_source": chunks_per_source,
        "dimension": int(embeddings.shape[1]),
        "normalized": True,
        "passage_prefix": "passage: ",
        "query_prefix": "query: ",
    }
    (output_dir / "index_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Embeddings: {embeddings.shape}")


if __name__ == "__main__":
    main()
