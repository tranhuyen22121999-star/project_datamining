"""Suy luận dùng chung cho API và demo.

Phụ trách: Người B.
"""


def predict(text):
    """Dự đoán cảm xúc của một câu.

    Args:
        text: câu gốc.

    Returns:
        Dict {"label": str, "confidence": float}.
    """
    raise NotImplementedError
