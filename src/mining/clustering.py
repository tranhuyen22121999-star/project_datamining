"""Phân cụm phản hồi (K-Means/DBSCAN).

Phụ trách: Người A.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans


def cluster_texts(vectors, method="kmeans", **params):
    """Phân cụm các vector câu.

    Args:
        vectors: TF-IDF hoặc embedding.
        method: "kmeans" hoặc "dbscan".
        params: tham số truyền cho KMeans hoặc DBSCAN.

    Returns:
        Mảng nhãn cụm (DBSCAN dùng -1 cho điểm nhiễu).
    """
    if method == "kmeans":
        model = KMeans(**{"n_clusters": 4, "n_init": 10, "random_state": 42, **params})
    elif method == "dbscan":
        model = DBSCAN(**{"eps": 0.7, "min_samples": 5, "metric": "cosine", **params})
    else:
        raise ValueError(f"method phải là kmeans hoặc dbscan, nhận {method!r}")
    return model.fit_predict(vectors)


def summarize_clusters(df, labels, k=8, n_examples=3):
    """Tóm tắt từ khóa và câu tiêu biểu mỗi cụm.

    Args:
        df: dữ liệu câu, có cột text_clean (đã tách từ) và text_raw.
        labels: nhãn cụm.
        k: số từ khóa mỗi cụm.
        n_examples: số câu tiêu biểu mỗi cụm.

    Returns:
        DataFrame tóm tắt.
    """
    labels = np.asarray(labels)
    sets = df["text_clean"].map(lambda t: {w for w in str(t).split() if any(c.isalnum() for c in w)})
    overall = pd.Series([w for s in sets for w in s]).value_counts() / len(df)
    rows = []
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        inside = pd.Series([w for s in sets[mask] for w in s], dtype=object).value_counts() / mask.sum()
        # Từ xuất hiện trong cụm nhiều hơn mức chung nhất
        score = (inside - overall.reindex(inside.index)).sort_values(ascending=False)
        words = list(score.head(k).index)
        # Câu tiêu biểu: chứa nhiều từ khóa nhất so với độ dài
        rank = sets[mask].map(lambda s: len(s & set(words)) / (len(s) + 3))
        examples = df.loc[rank.sort_values(ascending=False, kind="stable").index, "text_raw"]
        rows.append({
            "cluster": int(cluster),
            "size": int(mask.sum()),
            "keywords": ", ".join(words),
            "examples": list(examples.drop_duplicates().head(n_examples)),
        })
    return pd.DataFrame(rows)