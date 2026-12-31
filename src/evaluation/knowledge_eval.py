"""Đánh giá luật và cụm.

Phụ trách: Người A.
"""


def evaluate_clusters(vectors, labels):
    """Tính chỉ số chất lượng cụm (silhouette).

    Args:
        vectors: vector câu.
        labels: nhãn cụm.

    Returns:
        Dict chỉ số.
    """
    raise NotImplementedError


def filter_rules(rules, min_lift=1.0):
    """Giữ các luật có lift lớn hơn ngưỡng.

    Args:
        rules: DataFrame luật.
        min_lift: ngưỡng lift.

    Returns:
        DataFrame luật đã lọc.
    """
    raise NotImplementedError
