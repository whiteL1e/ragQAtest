from app.ingest.chunker import Chunker, chunk_document
from app.ingest.loaders import ParsedBlock


def build_block(text: str, **kwargs) -> ParsedBlock:
    defaults = {
        "text": text,
        "page_no": None,
        "line_start": 1,
        "line_end": 1,
        "heading_path": "RAG 基础",
        "char_start": 0,
        "char_end": len(text),
    }
    defaults.update(kwargs)
    return ParsedBlock(**defaults)


def test_long_chinese_text_splits_with_overlap():
    text = "这是一个关于检索增强生成的测试句子。" * 100
    chunks = chunk_document([build_block(text)], chunk_size=500, overlap=80, min_size=80)
    assert len(chunks) >= 2
    assert all(80 <= len(chunk.text) <= 700 for chunk in chunks)
    first, second = chunks[0], chunks[1]
    assert second.char_start < first.char_end
    overlap = first.char_end - second.char_start
    assert 20 <= overlap <= 110
    assert chunks[0].heading_path == "RAG 基础"


def test_code_block_kept_whole():
    text = "```python\n" + "print('x')\n" * 100 + "```"
    chunks = chunk_document([build_block(text, is_code=True)], chunk_size=500, overlap=80)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("```python")


def test_short_document_is_kept_as_single_chunk():
    chunks = chunk_document([build_block("太短了。")], chunk_size=500, overlap=80, min_size=80)
    assert len(chunks) == 1
    assert chunks[0].text == "太短了。"


def test_short_leading_block_is_not_dropped():
    long_text = "这是一个足够长的正文句子。" * 20
    blocks = [
        build_block("引言短句。", line_start=1, line_end=1),
        build_block(long_text, line_start=2, line_end=2),
    ]
    chunks = chunk_document(blocks, chunk_size=500, overlap=80, min_size=80)
    assert any("引言短句。" in chunk.text for chunk in chunks)


def test_short_pdf_page_block_is_not_dropped():
    long_text = "这是第一页上的长内容。" * 40
    blocks = [
        build_block(long_text, page_no=1, line_start=None, line_end=None),
        build_block("第二页很短。", page_no=2, line_start=None, line_end=None),
    ]
    chunks = chunk_document(blocks, chunk_size=500, overlap=80, min_size=80)
    assert any(chunk.page_no == 2 and "第二页很短。" in chunk.text for chunk in chunks)


def test_blank_document_produces_no_chunks():
    chunks = chunk_document([build_block("   \n  ")], chunk_size=500, overlap=80, min_size=80)
    assert chunks == []


def test_short_block_merges_into_previous():
    long_text = "这是一个足够长的句子。" * 30
    blocks = [
        build_block(long_text, page_no=1),
        build_block("短句。", page_no=1, line_start=2, line_end=2),
    ]
    chunks = chunk_document(blocks, chunk_size=500, overlap=80, min_size=80)
    assert len(chunks) == 1
    assert chunks[0].text.endswith("短句。")


def test_pdf_blocks_do_not_cross_pages():
    text = "这是同一页上的内容。" * 50
    blocks = [
        build_block(text, page_no=1, line_start=None, line_end=None),
        build_block(text, page_no=2, line_start=None, line_end=None),
    ]
    chunks = chunk_document(blocks, chunk_size=500, overlap=80)
    assert {chunk.page_no for chunk in chunks} == {1, 2}
    assert all(chunk.page_no is not None for chunk in chunks)


def test_invalid_overlap_rejected():
    try:
        Chunker(chunk_size=100, overlap=100)
    except ValueError:
        return
    raise AssertionError("overlap >= chunk_size should fail")
