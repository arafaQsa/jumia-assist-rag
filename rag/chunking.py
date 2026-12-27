import hashlib
import re
from dataclasses import asdict, dataclass


@dataclass
class Chunk:
    chunk_id: str
    source_title: str
    source_url: str
    section: str
    language: str
    accessed_at: str
    text: str
    content_hash: str = ""

    def to_dict(self):
        return asdict(self)


def slugify(value):
    value = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return value or "source"


def split_sections(markdown):
    sections = []
    title = "Overview"
    lines = []
    for line in markdown.splitlines():
        match = re.match(r"^#{1,3}\s+(.*)$", line.strip())
        if match:
            if any(part.strip() for part in lines):
                sections.append((title, "\n".join(lines).strip()))
            title = match.group(1).strip()
            lines = []
        else:
            lines.append(line)
    if any(part.strip() for part in lines):
        sections.append((title, "\n".join(lines).strip()))
    return sections


def split_blocks(text):
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    expanded = []
    for block in blocks:
        if len(block) <= 1400:
            expanded.append(block)
            continue
        sentences = re.split(r"(?<=[.!?؟])\s+", block)
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) + 1 > 1200:
                expanded.append(current.strip())
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            expanded.append(current.strip())
    return expanded


def chunk_document(document, target_chars=1300, overlap_chars=160):
    chunks = []
    source_slug = document.get("slug") or slugify(document["source_title"])
    counter = 0
    for section, body in split_sections(document["text"]):
        current = ""
        for block in split_blocks(body):
            if current and len(current) + len(block) + 2 > target_chars:
                counter += 1
                chunks.append(make_chunk(document, source_slug, counter, section, current))
                tail = current[-overlap_chars:].strip() if overlap_chars else ""
                current = f"{tail}\n\n{block}".strip() if tail else block
            else:
                current = f"{current}\n\n{block}".strip() if current else block
        if current.strip():
            counter += 1
            chunks.append(make_chunk(document, source_slug, counter, section, current))
    return chunks


def make_chunk(document, source_slug, counter, section, text):
    return Chunk(
        chunk_id=f"{source_slug}-{counter:03d}",
        source_title=document["source_title"],
        source_url=document["source_url"],
        section=section,
        language=document.get("language", "en"),
        accessed_at=document["accessed_at"],
        text=text.strip(),
        content_hash=hashlib.sha256(text.strip().encode("utf-8")).hexdigest(),
    )
