"""The native backend's CJK query segmenter (HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER).

``jieba-rapid`` adds word boundaries to the query side only: the write path
still indexes one lexeme per CJK character, and a tsquery phrase
(``鉴 <-> 黄 <-> 师``) matches consecutive positions. These tests pin the token
shapes and the fallbacks without needing the optional package.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hindsight_api.config import (
    DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER,
    ENV_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER,
    VALID_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTERS,
    HindsightConfig,
)
from hindsight_api.engine.search import cjk_segment
from hindsight_api.engine.search.retrieval import cjk_spaced, tokenize_query


def _cfg(segmenter: str | None):
    if segmenter is None:
        return SimpleNamespace()
    return SimpleNamespace(text_search_extension_native_cjk_segmenter=segmenter)


class _FakeJieba:
    """Returns the given words in order, like jieba.lcut."""

    def __init__(self, words):
        self.words = words

    def lcut(self, text):  # noqa: ARG002
        return list(self.words)


# --- defaults / config -----------------------------------------------------


def test_default_segmenter_is_chars():
    assert DEFAULT_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER == "chars"
    assert VALID_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTERS == ("chars", "jieba-rapid")
    env = {ENV_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER: "jieba-rapid"}
    assert env == {"HINDSIGHT_API_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER": "jieba-rapid"}


def test_from_env_reads_segmenter(monkeypatch):
    monkeypatch.setenv(ENV_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER, "jieba-rapid")
    assert HindsightConfig.from_env().text_search_extension_native_cjk_segmenter == "jieba-rapid"


def test_from_env_rejects_unknown_segmenter(monkeypatch):
    monkeypatch.setenv(ENV_TEXT_SEARCH_EXTENSION_NATIVE_CJK_SEGMENTER, "lindera")
    with pytest.raises(ValueError, match="cjk_segmenter"):
        HindsightConfig.from_env()


def test_stub_config_without_the_field_defaults_to_chars():
    assert cjk_segment.get_segmenter(_cfg(None)) == "chars"


# --- token shapes ----------------------------------------------------------


def test_chars_mode_is_unchanged_by_the_new_option():
    assert tokenize_query("鉴黄师 职业") == ["鉴", "黄", "师", "职", "业"]
    assert tokenize_query("鉴黄师 职业", _cfg("chars")) == ["鉴", "黄", "师", "职", "业"]
    assert tokenize_query("??") == []


def test_cjk_spaced_pads_both_sides():
    # A trailing space alone left "8090端" glued together; the phrase form needs both sides.
    assert cjk_spaced("跑在8090端口") == " 跑  在 8090 端  口 "
    assert tokenize_query("hindsight 8090 端口") == ["hindsight", "8090", "端", "口"]


def test_jieba_tokens_make_phrases_of_multi_char_cjk_words(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["鉴黄师", " ", "职业"]))
    assert tokenize_query("鉴黄师 职业", _cfg("jieba-rapid")) == ["鉴 <-> 黄 <-> 师", "职 <-> 业"]


def test_jieba_tokens_keep_latin_words_and_single_cjk_chars(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["hindsight", " ", "8090", " ", "端口"]))
    assert tokenize_query("hindsight 8090 端口", _cfg("jieba-rapid")) == ["hindsight", "8090", "端 <-> 口"]

    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["冲", "鸭", "变速器"]))
    assert tokenize_query("冲鸭变速器", _cfg("jieba-rapid")) == ["冲", "鸭", "变 <-> 速 <-> 器"]


def test_jieba_tokens_dedupe_and_drop_thin_space(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["项目", "的", "项目", " "]))
    assert tokenize_query("项目的项目", _cfg("jieba-rapid")) == ["项 <-> 目", "的"]


def test_jieba_tokens_punctuation_is_not_a_token(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["记忆", "，", "端口", "。"]))
    assert tokenize_query("记忆，端口。", _cfg("jieba-rapid")) == ["记 <-> 忆", "端 <-> 口"]


# --- fallback --------------------------------------------------------------


def test_missing_package_falls_back_to_char_tokens(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", False)  # sentinel: attempted, unavailable
    monkeypatch.setattr(cjk_segment, "_load_jieba", lambda: None)
    assert cjk_segment.jieba_bm25_tokens("鉴黄师") == []
    assert tokenize_query("鉴黄师", _cfg("jieba-rapid")) == ["鉴", "黄", "师"]


def test_query_with_no_words_stays_empty_in_both_modes(monkeypatch):
    monkeypatch.setattr(cjk_segment, "_jieba_module", _FakeJieba(["?"]))
    assert tokenize_query("??", _cfg("jieba-rapid")) == []
