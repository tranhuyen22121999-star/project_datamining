"""Chuẩn hóa văn bản tiếng Việt.

Phụ trách: Người A.
"""

import re
import unicodedata


def normalize_unicode(text):
    """Đưa về Unicode NFC, chữ thường, giữ dấu.

    Args:
        text: câu gốc.

    Returns:
        Câu đã chuẩn hóa, khoảng trắng được gộp lại.
    """
    text = unicodedata.normalize("NFC", str(text)).lower()
    # Lower có thể tách ký tự (vd. İ), nên chuẩn hóa NFC lại lần nữa
    return " ".join(unicodedata.normalize("NFC", text).split())


def replace_teencode(text, mapping):
    """Mở rộng teencode theo từ điển, so khớp theo nguyên từ.

    Args:
        text: câu đã chuẩn hóa.
        mapping: nội dung teencode_dict.json.

    Returns:
        Câu đã thay teencode.
    """
    if not mapping:
        return text

    def replace(match):
        word = match.group(0)
        # "100 k" là một trăm nghìn, không phải "không"
        if word == "k" and re.search(r"\d\s*$", match.string[: match.start()]):
            return word
        return mapping[word]

    words = sorted(mapping, key=len, reverse=True)
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)"
    return re.sub(pattern, replace, text)


# Emoji và ký hiệu còn sót lại sau khi đã thay theo từ điển
_LEFTOVER = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\uFFFC]"
)


def replace_emoji(text, mapping):
    """Đổi emoji thành mô tả văn bản.

    Khóa chỉ gồm chữ cái (vd. "colonsmile" của UIT-VSFC) được so khớp theo
    nguyên từ. Emoji không có trong từ điển bị bỏ.

    Args:
        text: câu đầu vào.
        mapping: nội dung emoji_dict.json.

    Returns:
        Câu đã thay emoji.
    """
    for key in sorted(mapping, key=len, reverse=True):
        pattern = re.escape(key)
        if key.isalpha():
            pattern = rf"(?<![^\W\d_]){pattern}(?![^\W\d_])"
        text = re.sub(pattern, f" {mapping[key]} ", text)
    return " ".join(_LEFTOVER.sub(" ", text).split())
