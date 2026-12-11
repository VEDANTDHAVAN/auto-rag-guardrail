import fitz

from app.chunking import parse_pdf_chunks, recursive_character_split, detect_heading


def test_recursive_split_overlap_and_boundaries():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = recursive_character_split(text, chunk_size_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(len(c) <= 410 for c in chunks)
    assert chunks[0][-1:] != " "


def test_metadata_preservation_across_pages(tmp_path):
    path = tmp_path / "structure.pdf"
    doc = fitz.open()
    for index in range(2):
        page = doc.new_page()
        page.insert_text((72, 72), f"INTRODUCTION SECTION\nPage {index + 1} text " + ("fact " * 80))
    doc.save(str(path)); doc.close()
    chunks = parse_pdf_chunks(str(path), chunk_size_tokens=100, overlap_tokens=10)
    assert chunks
    assert {c.page for c in chunks} >= {1, 2}
    assert all(c.source_file == str(path) for c in chunks)
    assert all(c.chunk_id for c in chunks)


def test_heading_detection():
    assert detect_heading("# Executive Summary\nbody") == "Executive Summary"
