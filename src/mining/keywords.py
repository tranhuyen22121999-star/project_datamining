"""Từ khóa đặc trưng theo lớp.

Phụ trách: Người A.
"""
import math
from collections import Counter


def top_keywords(df, k=20, min_count=None):
    """Lấy k từ/ngữ đặc trưng nhất mỗi lớp.

    Điểm là log tỷ số giữa tỷ lệ câu chứa từ trong lớp và ngoài lớp (làm trơn
    Laplace). Truyền text đã tách từ để từ ghép được giữ nguyên.

    Args:
        df: có cột text_clean, label.
        k: số từ khóa.
        min_count: số câu tối thiểu của lớp phải chứa từ; None thì lấy
            1% số câu của lớp (ít nhất 5).

    Returns:
        Dict nhãn sang danh sách từ khóa.
    """
    sets = df["text_clean"].map(lambda t: {w for w in str(t).split() if any(c.isalnum() for c in w)})
    total = Counter(w for words in sets for w in words)
    result = {}
    for label, group in sets.groupby(df["label"]):
        n, rest = len(group), len(df) - len(group)
        counts = Counter(w for words in group for w in words)
        need = min_count or max(5, int(0.01 * n))
        score = {
            w: math.log(((c + 1) / (n + 2)) / ((total[w] - c + 1) / (rest + 2)))
            for w, c in counts.items()
            if c >= need
        }
        result[label] = sorted(score, key=lambda w: (-score[w], w))[:k]
    return result