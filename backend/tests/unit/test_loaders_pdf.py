import pytest

from app.core.exceptions import DocParseError
from app.ingest.loaders import load_document


def test_pdf_pages_and_headers(sample_pdf):
    parsed = load_document(sample_pdf)
    assert parsed.file_type == "pdf"
    assert parsed.page_count == 3
    assert [block.page_no for block in parsed.blocks] == [1, 2, 3]
    assert all("HEADER" not in block.text for block in parsed.blocks)
    assert "page 2" in parsed.blocks[1].text.lower()


def test_blank_pdf_rejected(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(path)
    doc.close()
    with pytest.raises(DocParseError):
        load_document(path)


def test_corrupt_pdf_rejected(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 not a real pdf")
    with pytest.raises(DocParseError):
        load_document(path)
