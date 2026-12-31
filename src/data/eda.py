"""Thống kê và biểu đồ khám phá dữ liệu.

Phụ trách: Người A.
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
_TEENCODE_FILE = _ROOT / "configs" / "teencode_dict.json"

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

# Ký tự emoji (các khối Unicode thường gặp)
_EMOJI_CHAR = re.compile("[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55]")
# UIT-VSFC đã thay biểu tượng cảm xúc bằng chữ: colonsmile, colonsad, ...
_EMOJI_TOKEN = re.compile(r"\bcolon[a-z]+\b")


def _normalize(text):
    """Đưa về NFC, chữ thường, gộp khoảng trắng (chỉ dùng để so khớp)."""
    return " ".join(unicodedata.normalize("NFC", str(text)).lower().split())


def label_distribution(df):
    """Đếm số lượng và tỷ lệ từng nhãn.

    Args:
        df: DataFrame có cột label.

    Returns:
        DataFrame thống kê theo nhãn.
    """
    counts = df["label"].value_counts().reindex(list(LABEL_NAMES), fill_value=0)
    total = counts.sum()
    ratio = counts / total * 100 if total else counts * 0.0
    return pd.DataFrame(
        {
            "label": list(LABEL_NAMES),
            "name": list(LABEL_NAMES.values()),
            "count": counts.to_numpy(),
            "ratio_percent": ratio.round(2).to_numpy(),
        }
    )


def length_stats(df):
    """Thống kê độ dài câu theo từng lớp.

    Độ dài tính theo số âm tiết/token cách nhau bởi khoảng trắng, bỏ token
    chỉ gồm dấu câu.

    Args:
        df: DataFrame có cột text_raw, label.

    Returns:
        DataFrame thống kê mô tả, mỗi dòng là một nhãn.
    """
    lengths = df["text_raw"].fillna("").map(
        lambda t: sum(any(c.isalnum() for c in token) for token in str(t).split())
    ).astype("int64")
    stats = lengths.groupby(df["label"]).describe()
    stats.insert(0, "name", stats.index.map(LABEL_NAMES))
    return stats.round(2)


def find_noise(df, teencode=None):
    """Phát hiện teencode, emoji, câu rỗng và câu trùng.

    Args:
        df: DataFrame có cột text_raw.
        teencode: dict teencode; None thì đọc configs/teencode_dict.json.

    Returns:
        Dict kết quả theo từng loại nhiễu. Mỗi loại có n_rows (số câu dính)
        và index (chỉ số dòng trong df); teencode và emoji có thêm counts
        (số lần xuất hiện của từng từ/biểu tượng).
    """
    if teencode is None:
        teencode = json.loads(_TEENCODE_FILE.read_text(encoding="utf-8"))
    words = {_normalize(word) for word in teencode}

    texts = df["text_raw"].fillna("").map(_normalize)

    def summarize(found):
        rows = found[found.map(bool)]
        return {
            "n_rows": len(rows),
            "index": rows.index.tolist(),
            "counts": dict(Counter(x for items in rows for x in items).most_common()),
        }

    teencode_found = texts.map(lambda t: [w for w in re.findall(r"\w+", t) if w in words])
    emoji_found = texts.map(lambda t: _EMOJI_CHAR.findall(t) + _EMOJI_TOKEN.findall(t))

    empty = texts == ""
    # Đếm các bản lặp từ lần xuất hiện thứ hai, không tính câu rỗng
    duplicate = texts.duplicated() & ~empty

    return {
        "teencode": summarize(teencode_found),
        "emoji": summarize(emoji_found),
        "empty": {"n_rows": int(empty.sum()), "index": df.index[empty].tolist()},
        "duplicate": {"n_rows": int(duplicate.sum()), "index": df.index[duplicate].tolist()},
    }

