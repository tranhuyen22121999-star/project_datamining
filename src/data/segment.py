"""Tách từ tiếng Việt (underthesea hoặc PyVi). Không đặt tên tokenize.py để tránh trùng thư viện chuẩn.

Phụ trách: Người B.
"""

from underthesea import word_tokenize


def segment_words(text):
    """Tách từ, nối âm tiết của một từ bằng dấu gạch dưới.

    Args:
        text: câu đã chuẩn hóa.

    Returns:
        Câu đã tách từ.
    """
    if not text.strip():
        return ""
    return word_tokenize(text, format="text")