"""Chỉ số đánh giá.

Phụ trách: Người B.
"""


from sklearn.metrics import accuracy_score, precision_recall_fscore_support

LABELS = ["negative", "neutral", "positive"]


def compute_metrics(y_true, y_pred):
    """Tính Accuracy, Precision, Recall, Macro-F1 và F1 từng lớp.

    Args:
        y_true: nhãn thật.
        y_pred: nhãn dự đoán.

    Returns:
        Dict chỉ số. precision và recall là trung bình macro.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }
    result.update({f"f1_{name}": float(value) for name, value in zip(LABELS, f1)})
    return result

