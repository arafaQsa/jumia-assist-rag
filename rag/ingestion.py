import json
from pathlib import Path

from rag.chunking import chunk_document


def parse_source_file(path):
    raw = Path(path).read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Missing metadata header: {path}")
    _, header, body = raw.split("---", 2)
    metadata = {}
    for line in header.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()
    required = ["source_title", "source_url", "language", "accessed_at"]
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ValueError(f"Missing metadata {missing} in {path}")
    metadata["text"] = body.strip()
    return metadata


def load_documents(source_dir):
    paths = sorted(Path(source_dir).glob("*.md"))
    documents = []
    for path in paths:
        document = parse_source_file(path)
        document["slug"] = path.stem
        documents.append(document)
    return documents


def build_chunks(source_dir):
    chunks = []
    for document in load_documents(source_dir):
        chunks.extend(chunk_document(document))
    return chunks


def save_chunks(chunks, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.to_dict() for chunk in chunks]
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def load_chunks(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
