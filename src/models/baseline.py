"""TF-IDF kết hợp SVM và Logistic Regression.

Phụ trách: Người A.
"""


def train_baseline(X_train, y_train, kind="svm"):
    """Huấn luyện mô hình baseline, có class weight.

    Args:
        X_train: ma trận đặc trưng.
        y_train: nhãn.
        kind: "svm" hoặc "logreg".

    Returns:
        Mô hình đã huấn luyện.
    """
    raise NotImplementedError
