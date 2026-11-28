import pytest

from app.core.exceptions import DocParseError
from app.ingest.loaders import decode_text, load_document


def test_markdown_headings_and_line_numbers(sample_files):
    parsed = load_document(sample_files["md"])
    assert parsed.file_type == "md"
    headings = [block.heading_path for block in parsed.blocks]
    assert any("RAG 基础" in heading for heading in headings)
    assert any("文档分块" in heading for heading in headings)
    assert all(block.line_start and block.line_end for block in parsed.blocks)


def test_markdown_code_block_preserved(sample_files):
    parsed = load_document(sample_files["md"])
    code_blocks = [block for block in parsed.blocks if "print(" in block.text]
    assert code_blocks
    assert "print('第二行')" in code_blocks[0].text
    assert code_blocks[0].text.count("print(") == 2


def test_gb18030_text_decoded(sample_files):
    parsed = load_document(sample_files["gb"])
    assert "中文编码测试" in parsed.text
    assert parsed.blocks[0].line_start == 1


def test_binary_text_rejected(tmp_path):
    path = tmp_path / "binary.txt"
    path.write_bytes(b"\x00\x01\x02\x03\xff\xfe\x00\x01")
    with pytest.raises(DocParseError):
        load_document(path)


def test_unsupported_extension(tmp_path):
    from app.core.exceptions import UnsupportedFileError

    path = tmp_path / "file.exe"
    path.write_bytes(b"x")
    with pytest.raises(UnsupportedFileError):
        load_document(path)


def test_decode_empty_bytes():
    with pytest.raises(DocParseError):
        decode_text(b"")
