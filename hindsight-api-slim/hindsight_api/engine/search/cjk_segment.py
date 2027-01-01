"""CJK word segmentation for the native tsvector BM25 arms.

The default ``chars`` mode keeps the behaviour the fork shipped first: the
write path puts a space around every CJK character so PG's parser emits one
lexeme per character, and the query path splits the query the same way and
OR-joins the single characters. That finds a Chinese substring, but scores
every document holding one of its characters, so a query of common characters
comes back with a lot of weak rows.

``jieba-rapid`` mode segments the query into words instead (jieba compatible,
Rust core) and turns every multi-character CJK word into a tsquery phrase
(``鉴 <-> 黄 <-> 师``). The write path is unchanged — per-character lexemes
carry consecutive positions, so a phrase query still matches text indexed that
way, while an exact word only matches where the characters are adjacent.

Both modes share ``tokenize_query``'s normalisation so the index and the query
can never drift apart (see ``pg_search_vector_expr`` for the write side).
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger(__name__)

#: Default: one lexeme per CJK character (no third-party dependency).
SEGMENTER_CHARS = "chars"
SEGMENTER_JIEBA_RAPID = "jieba-rapid"
VALID_CJK_SEGMENTERS = (SEGMENTER_CHARS, SEGMENTER_JIEBA_RAPID)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_RUN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_WORD_RE = re.compile(r"[^\w\s]")

_jieba_lock = threading.Lock()
_jieba_module = None


def get_segmenter(config) -> str:
    """Configured CJK segmenter, defaulting to ``chars`` when a stub config lacks the field."""
    return getattr(config, "text_search_extension_native_cjk_segmenter", SEGMENTER_CHARS) or SEGMENTER_CHARS


def _load_jieba():
    """Import jieba_rapid once. Returns None (and logs) when the optional package is absent."""
    global _jieba_module
    if _jieba_module is not None:
        return _jieba_module
    with _jieba_lock:
        if _jieba_module is None:
            try:
                import jieba_rapid  # type: ignore[import-not-found]
            except Exception:  # pragma: no cover - depends on the optional install
                logger.warning(
                    "text_search_extension_native_cjk_segmenter='%s' but jieba_rapid is not installed; "
                    "falling back to per-character tokens. Install with: pip install jieba-rapid",
                    SEGMENTER_JIEBA_RAPID,
                )
                return None
            _jieba_module = jieba_rapid
    return _jieba_module


def _clean_word(word: str) -> str:
    return _WORD_RE.sub("", word)


def _phrase(word: str) -> str:
    """A tsquery phrase for a multi-character CJK word, the bare word otherwise."""
    if len(word) > 1 and _CJK_RUN_RE.match(word):
        return " <-> ".join(word)
    return word.lower()


def jieba_bm25_tokens(query_text: str) -> list[str]:
    """Split a query into BM25 tsquery terms with jieba-rapid word boundaries.

    Returns ``[]`` when jieba_rapid is unavailable so the caller can fall back
    to the character tokens.
    """
    jieba = _load_jieba()
    if jieba is None:
        return []
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in jieba.lcut(query_text):
        word = _clean_word(raw)
        if not word or word.isspace():
            continue
        token = _phrase(word)
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def bm25_tokens(query_text: str, config, fallback) -> list[str]:
    """Query tokens for the configured segmenter.

    ``fallback`` is the character-based tokenizer (``tokenize_query``), used for
    the default mode and whenever the optional segmenter is not available.
    """
    if get_segmenter(config) == SEGMENTER_JIEBA_RAPID:
        tokens = jieba_bm25_tokens(query_text)
        if tokens:
            return tokens
    return fallback(query_text)


def cjk_spaced_around(text: str) -> str:
    """Put a space on BOTH sides of every CJK character.

    The trailing space alone is not enough: ``8090端口`` becomes ``8090端 口``
    and PG keeps ``8090端`` as one lexeme, so a phrase query for ``端 <-> 口``
    could not match it. Mirrors the SQL expression in ``pg_search_vector_expr``.
    """
    return _CJK_RE.sub(lambda m: f" {m.group(1)} ", text)
