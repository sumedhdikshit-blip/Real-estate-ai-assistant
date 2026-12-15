from rag.chunking import chunk_document, parse_front_matter, split_sections, tokenize, windows


def test_front_matter_is_read_and_removed():
    meta, body = parse_front_matter("---\ntitle: A\nurl: http://x\n---\n# A\ntext")
    assert meta == {"title": "A", "url": "http://x"}
    assert body.startswith("# A")


def test_one_chunk_per_short_section_with_heading_kept():
    raw = "# Doc\n\n## One\nfirst part\n\n## Two\nsecond part\n"
    chunks = chunk_document("doc", raw, "doc.md")
    assert [c.section for c in chunks] == ["One", "Two"]
    assert chunks[0].title == "Doc"
    assert "One" in chunks[0].embed_text and "first part" in chunks[0].embed_text


def test_short_section_keeps_its_bullets():
    chunks = chunk_document("d", "# T\n\n## S\n- one\n- two\n", "d.md")
    assert chunks[0].text == "- one\n- two"


def test_long_section_is_split_with_overlap():
    words = [f"w{i}" for i in range(250)]
    parts = windows(words, size=100, overlap=20)
    assert len(parts) == 3
    assert parts[0][-20:] == parts[1][:20]          # the overlap is shared
    assert sum(len(p) for p in parts) > 250         # because of the overlap
    assert parts[-1][-1] == "w249"                  # nothing is lost at the end


def test_every_word_survives_chunking():
    body = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_document("d", f"# T\n\n## S\n{body}\n", "d.md", size=110, overlap=25)
    seen = set(" ".join(c.text for c in chunks).split())
    assert seen == set(body.split())


def test_chunk_ids_are_unique():
    body = " ".join(["word"] * 400)
    chunks = chunk_document("d", f"# T\n\n## S\n{body}\n", "d.md")
    assert len({c.id for c in chunks}) == len(chunks)


def test_split_sections_text_before_first_heading():
    title, sections = split_sections("# T\nintro text\n## A\nbody")
    assert title == "T" and sections[0][0] == "Overview"


def test_tokenize_drops_common_words():
    assert tokenize("What is the RERA?") == ["rera"]


def test_long_bullet_lists_keep_their_line_breaks():
    from rag.chunking import chunk_document
    bullets = "\n".join(f"- item {i} " + "word " * 12 for i in range(20))
    chunks = chunk_document("d", f"# T\n## S\n{bullets}\n", "d.md")
    assert len(chunks) > 1
    assert all(c.text.count("\n") >= 1 and c.text.startswith("- ") for c in chunks)
