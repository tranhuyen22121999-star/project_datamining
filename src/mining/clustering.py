"""Phân cụm phản hồi (K-Means/DBSCAN).

Phụ trách: Người A.
"""


def cluster_texts(vectors, method="kmeans", **params):
    """Phân cụm các vector câu.

    Args:
        vectors: TF-IDF hoặc embedding.
        method: "kmeans" hoặc "dbscan".

    Returns:
        Mảng nhãn cụm.
    """
    raise NotImplementedError


def summarize_clusters(df, labels):
    """Tóm tắt từ khóa và câu tiêu biểu mỗi cụm.

    Args:
        df: dữ liệu câu.
        labels: nhãn cụm.

    Returns:
        DataFrame tóm tắt.
    """
    raise NotImplementedError
