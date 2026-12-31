"""Chỉ số đánh giá.

Phụ trách: Người B.
"""


def compute_metrics(y_true, y_pred):
    """Tính Accuracy, Precision, Recall, Macro-F1 và F1 từng lớp.

    Args:
        y_true: nhãn thật.
        y_pred: nhãn dự đoán.

    Returns:
        Dict chỉ số.
    """
    raise NotImplementedError
