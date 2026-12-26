from app.ingest.cleaner import clean_text


def test_merges_broken_chinese_lines():
    assert clean_text("你好\n世界") == "你好世界"


def test_merges_broken_english_lines_with_space():
    assert clean_text("hello world\nfrom python") == "hello world from python"


def test_does_not_merge_sentences():
    assert clean_text("第一句。\n第二句。") == "第一句。\n第二句。"


def test_control_chars_and_fullwidth_space():
    text = clean_text("你好\u3000世界\x07！\n\n\n\n结束")
    assert "\x07" not in text
    assert "你好 世界" in text
    assert "\n\n\n" not in text


def test_code_block_is_protected():
    raw = "```python\n第一行\n第二行\n```"
    cleaned = clean_text(raw)
    assert "第一行\n第二行" in cleaned


def test_headings_are_not_merged():
    raw = "# 标题\n正文第一行\n正文第二行"
    cleaned = clean_text(raw)
    assert cleaned.startswith("# 标题\n")
    assert "正文第一行正文第二行" in cleaned


def test_trailing_whitespace_removed():
    assert clean_text("一行。   \n二行。\t") == "一行。\n二行。"
