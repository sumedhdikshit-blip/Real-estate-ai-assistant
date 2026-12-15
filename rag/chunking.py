"""Markdown-aware chunking.

Strategy
1. Split every document by its `## ` headings, so a chunk never mixes two topics.
2. If a section is longer than `size` words, cut it into overlapping windows
   (the overlap keeps a sentence from losing its meaning at the cut).
3. Every chunk remembers its document, section and source, so answers can cite them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str  # file name inside knowledge/
    url: str = ""
    description: str = ""

    @property
    def embed_text(self) -> str:
        """Text that is embedded: the heading is added so the vector knows the topic."""
        return f"{self.title} - {self.section}. {self.text}"


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Read simple `key: value` lines between two `---` lines at the top of a file."""
    meta: dict = {}
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            return meta, parts[2].lstrip("\n")
    return meta, raw


def split_sections(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (document title, [(section heading, section text), ...])."""
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current_name, current_lines = "Overview", []
    for line in body.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            if "".join(current_lines).strip():
                sections.append((current_name, current_lines))
            current_name, current_lines = line[3:].strip(), []
        else:
            current_lines.append(line)
    if "".join(current_lines).strip():
        sections.append((current_name, current_lines))
    return title, [(name, "\n".join(lines).strip()) for name, lines in sections]


def windows(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Cut a word list into windows of `size` words that share `overlap` words."""
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    out, start = [], 0
    while start < len(words):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def line_pieces(text: str, size: int) -> list[str]:
    """For long bullet lists: group whole lines up to `size` words, repeating the last line
    at the start of the next piece, so no bullet is cut and the line breaks survive."""
    pieces, current, count = [], [], 0
    for line in text.splitlines():
        n = len(line.split())
        if current and count + n > size:
            pieces.append("\n".join(current))
            current, count = current[-1:], len(current[-1].split())
        current.append(line)
        count += n
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(doc_id: str, raw: str, source: str, size: int = 110, overlap: int = 25) -> list[Chunk]:
    meta, body = parse_front_matter(raw)
    title, sections = split_sections(body)
    title = meta.get("title") or title or doc_id
    chunks: list[Chunk] = []
    for section, text in sections:
        words = text.split()
        if not words:
            continue
        # A short section stays exactly as written (bullets and line breaks kept).
        # A long one is cut into overlapping windows of words.
        if len(words) <= size:
            pieces = [text.strip()]
        elif sum(1 for l in text.splitlines() if l.lstrip().startswith("-")) >= 3:
            pieces = line_pieces(text.strip(), size)
        else:
            pieces = [" ".join(w) for w in windows(words, size, overlap)]
        for piece in pieces:
            chunks.append(Chunk(
                id=f"{doc_id}#{len(chunks)}",
                doc_id=doc_id,
                title=title,
                section=section,
                text=piece,
                source=source,
                url=meta.get("url", ""),
                description=meta.get("description", ""),
            ))
    return chunks


STOPWORDS = frozenset("""a an and are as at be by can do does for from has have how i if in into is it its
me my of on or so than that the their them then there these they this to was we were what when where
which who why will with would you your should could not no yes get got give any all also about after
before more most much many one two""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens for the keyword (BM25) search, without very common words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
