"""Tests for BM25 text preparation (`mem0/utils/bm25_tokenization.py`).

设计见 `docs/design/bm25-hybrid.md`：连续汉字串交给 jieba 切分并以空格分隔，
ASCII 片段（配置项名、类名、提交号、任务编号）原样保留；编码版本与源文本摘要
是写入、查询与回填共用的判定口径。
"""

import hashlib
from unittest.mock import patch

from mem0.utils import bm25_tokenization as bm25_text


def test_chinese_run_is_segmented_into_words():
    prepared = bm25_text.prepare_bm25_text("容器重启后需要重新挂载数据卷")
    tokens = prepared.split(" ")
    assert len(tokens) > 3
    assert "挂载" in tokens and "数据" in tokens
    assert prepared != "容器重启后需要重新挂载数据卷"


def test_partial_chinese_phrase_shares_tokens_with_document():
    """局部中文短语与文档按同一规则切词后必须有交集（整段中文按词切分）。"""
    doc_tokens = set(bm25_text.prepare_bm25_text("线上容器重启后需要重新挂载数据卷，否则历史库读取会失败。").split(" "))
    query_tokens = set(bm25_text.prepare_bm25_text("重新挂载数据卷").split(" "))
    assert query_tokens & doc_tokens
    assert doc_tokens & {"挂载", "数据"}


def test_technical_identifiers_are_preserved():
    text = "配置项 MEM0_DECAY_ENABLED 打开后 QdrantBackfill 与 t_4ec095eb 按 376a7d94760a1d3d2267480b813ffda34c481fea 对齐"
    tokens = bm25_text.prepare_bm25_text(text).split(" ")
    assert "MEM0_DECAY_ENABLED" in tokens
    assert "QdrantBackfill" in tokens
    assert "t_4ec095eb" in tokens
    assert "376a7d94760a1d3d2267480b813ffda34c481fea" in tokens


def test_chinese_adjacent_to_identifier_gets_a_boundary():
    """汉字与标识符之间要有空格，否则 fastembed 的 `\\w+` 会把两者粘成一个 token。"""
    prepared = bm25_text.prepare_bm25_text("配置项MEM0_DECAY_ENABLED控制衰减")
    tokens = prepared.split(" ")
    assert tokens.count("MEM0_DECAY_ENABLED") == 1


def test_pure_ascii_text_is_returned_unchanged():
    text = "MEM0_GRAPH_ENABLED graph.endpoint https://example.invalid/a-b"
    assert bm25_text.prepare_bm25_text(text) == text


def test_empty_text_is_returned_unchanged():
    assert bm25_text.prepare_bm25_text("") == ""


def test_source_hash_matches_md5():
    text = "混合检索把语义分与关键词分相加"
    assert bm25_text.source_hash(text) == hashlib.md5(text.encode("utf-8")).hexdigest()


def test_tokenizer_available_reflects_import_state():
    assert bm25_text.tokenizer_available() is True
    with patch.dict("sys.modules", {"jieba": None}):
        assert bm25_text.tokenizer_available() is False


def test_prepare_raises_clear_error_without_jieba():
    with patch.dict("sys.modules", {"jieba": None}):
        try:
            bm25_text.prepare_bm25_text("中文文本")
        except RuntimeError as exc:
            assert "jieba" in str(exc)
        else:  # pragma: no cover - 缺 jieba 时必须显式失败
            raise AssertionError("prepare_bm25_text should require jieba")
