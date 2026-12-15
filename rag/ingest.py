"""Build the search index from the files in knowledge/.

    python -m rag.ingest            # index knowledge/*.md (and knowledge/web/*.md if present)
    python -m rag.ingest --web      # first download the pages listed in knowledge/sources.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .chunking import Chunk, chunk_document
from .embeddings import Embedder
from . import store

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE = ROOT / "knowledge"
INDEX_DIR = ROOT / "index"
CHUNK_SIZE, CHUNK_OVERLAP = 110, 25


def knowledge_files(folder: Path = KNOWLEDGE) -> list[Path]:
    files = sorted(folder.glob("*.md")) + sorted((folder / "web").glob("*.md"))
    return [f for f in files if f.name.lower() != "readme.md"]


def load_chunks(folder: Path = KNOWLEDGE) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in knowledge_files(folder):
        raw = path.read_text(encoding="utf-8")
        chunks += chunk_document(path.stem, raw, path.name, CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks


def knowledge_hash(folder: Path = KNOWLEDGE) -> str:
    h = hashlib.sha256(f"v3-{CHUNK_SIZE}-{CHUNK_OVERLAP}".encode())  # bump the version when the chunking code changes
    for path in knowledge_files(folder):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def build_index(embedder: Embedder | None = None, folder: Path = KNOWLEDGE, out: Path = INDEX_DIR) -> dict:
    embedder = embedder or Embedder()
    chunks = load_chunks(folder)
    if not chunks:
        raise SystemExit(f"No .md files found in {folder}")
    started = time.time()
    vectors = embedder.embed([c.embed_text for c in chunks])
    meta = {
        "model": embedder.name,
        "dim": int(vectors.shape[1]),
        "chunks": len(chunks),
        "documents": len({c.doc_id for c in chunks}),
        "knowledge_hash": knowledge_hash(folder),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    store.save(out, chunks, vectors, meta)
    meta["seconds"] = round(time.time() - started, 1)
    return meta


def index_is_fresh(out: Path = INDEX_DIR, folder: Path = KNOWLEDGE, model_name: str | None = None) -> bool:
    try:
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if model_name is not None and meta.get("model") != model_name:
        return False
    return meta.get("knowledge_hash") == knowledge_hash(folder) and (out / "vectors.npy").exists()


# ---- optional: download public web pages into knowledge/web/ --------------
def fetch_web_sources() -> None:
    import urllib.robotparser
    from urllib.parse import urlparse

    import httpx
    from bs4 import BeautifulSoup

    sources = json.loads((KNOWLEDGE / "sources.json").read_text(encoding="utf-8"))
    (KNOWLEDGE / "web").mkdir(exist_ok=True)
    headers = {"User-Agent": "PropAI-ingest/1.0 (student project)"}
    for src in sources:
        url = src["url"]
        parts = urlparse(url)
        robots = urllib.robotparser.RobotFileParser(f"{parts.scheme}://{parts.netloc}/robots.txt")
        try:
            robots.read()
            if not robots.can_fetch(headers["User-Agent"], url):
                print(f"SKIP (robots.txt disallows): {url}")
                continue
            response = httpx.get(url, headers=headers, timeout=20, follow_redirects=True)
            response.raise_for_status()
        except Exception as exc:
            print(f"SKIP ({type(exc).__name__}): {url}")
            continue
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
            tag.decompose()
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if len(line.strip()) > 40)
        body = (f"---\ntitle: {src['title']}\nurl: {url}\ndescription: {src['description']}\n---\n"
                f"# {src['title']}\n\n## Page text\n{text}\n")
        (KNOWLEDGE / "web" / f"{src['id']}.md").write_text(body, encoding="utf-8")
        print(f"OK   {src['id']}: {len(text.split())} words")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the PropAI search index")
    parser.add_argument("--web", action="store_true", help="download pages from knowledge/sources.json first")
    args = parser.parse_args()
    if args.web:
        fetch_web_sources()
    meta = build_index()
    print("Index built:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
