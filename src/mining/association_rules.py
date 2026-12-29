"""Luật kết hợp bằng Apriori/FP-Growth.

Phụ trách: Người A.
"""


def mine_rules(transactions, min_support, min_confidence):
    """Khai phá luật dạng tập từ sang nhãn cảm xúc.

    Args:
        transactions: danh sách tập từ kèm nhãn.
        min_support: độ hỗ trợ tối thiểu.
        min_confidence: độ tin cậy tối thiểu.

    Returns:
        DataFrame gồm luật, support, confidence, lift.
    """
    raise NotImplementedError
