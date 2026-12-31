"""Ghép các bước tiền xử lý thành pipeline.

PhoBERT dùng văn bản đã tách từ, giữ stopwords, không gắn thẻ phủ định.

Phụ trách: Người A.
"""


import json
import re
from functools import lru_cache
from pathlib import Path

from .normalize import normalize_unicode, replace_emoji, replace_teencode
from .segment import segment_words

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"

NEGATIONS = {"không", "chẳng", "chưa"}
NEG_PREFIX = "NEG_"


@lru_cache(maxsize=None)
def _load_resources():
    """Đọc các từ điển trong configs/ một lần."""
    teencode = json.loads((_CONFIGS / "teencode_dict.json").read_text(encoding="utf-8"))
    emoji = json.loads((_CONFIGS / "emoji_dict.json").read_text(encoding="utf-8"))
    lines = (_CONFIGS / "stopwords_vi.txt").read_text(encoding="utf-8").splitlines()
    # Đưa về dạng nối bằng _ để khớp với từ đã tách
    stopwords = frozenset(
        normalize_unicode(line).replace(" ", "_") for line in lines if line.strip()
    )
    return teencode, emoji, stopwords


def clean_text(text):
    """Làm sạch một câu, chưa tách từ (dùng cho cột text_clean).

    Args:
        text: câu gốc.

    Returns:
        Câu đã làm sạch.
    """
    teencode, emoji, _ = _load_resources()
    text = normalize_unicode(text)
    # Loại URL trước các bước khác để chúng không làm hỏng link
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    # Ký hiệu mà UIT-VSFC đã mã hóa thành chữ: 8doubledot30, 9dot5, wzjwz123
    text = re.sub(r"(?<=\d)doubledot(?=\d)", ":", text)
    text = re.sub(r"(?<=\d)dot(?=\d)", ".", text)
    text = re.sub(r"wzjwz\d+", " tên ", text)
    text = replace_emoji(text, emoji)
    # Rút gọn chữ kéo dài: "ngonnnn" -> "ngon"
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    return " ".join(replace_teencode(text, teencode).split())


def mark_negation(tokens):
    """Gắn thẻ cho từ đứng sau từ phủ định (không, chẳng, chưa).

    Args:
        tokens: danh sách từ.

    Returns:
        Danh sách từ đã gắn thẻ.
    """
    result = []
    negate = False
    for token in tokens:
        is_word = any(c.isalnum() for c in token)
        if token.lower() in NEGATIONS:
            result.append(token)
            negate = True
            continue
        result.append(NEG_PREFIX + token if negate and is_word else token)
        negate = False  # chỉ gắn một từ; dấu câu cũng kết thúc phạm vi
    return result


def remove_stopwords(tokens, stopwords):
    """Loại stopwords, luôn giữ từ phủ định.

    Args:
        tokens: danh sách từ.
        stopwords: tập stopwords.

    Returns:
        Danh sách từ còn lại.
    """
    return [t for t in tokens if t.lower() in NEGATIONS or t not in stopwords]


def preprocess(text, for_phobert=False):
    """Chạy toàn bộ pipeline cho một câu.

    Args:
        text: câu gốc.
        for_phobert: True thì bỏ bước phủ định và stopwords.

    Returns:
        Câu đã xử lý. Có thể rỗng nếu câu gốc chỉ có dấu câu.
    """
    segmented = segment_words(clean_text(text))
    if for_phobert:
        return segmented
    tokens = mark_negation(segmented.split())
    tokens = [t for t in tokens if any(c.isalnum() for c in t)]
    return " ".join(remove_stopwords(tokens, _load_resources()[2]))
