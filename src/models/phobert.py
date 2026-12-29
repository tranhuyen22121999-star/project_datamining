"""Fine-tune vinai/phobert-base (tối đa 256 token).

Phụ trách: Người B.
"""


def build_phobert(model_name="vinai/phobert-base", num_labels=3):
    """Nạp tokenizer và mô hình phân loại.

    Args:
        model_name: tên hoặc đường dẫn checkpoint.
        num_labels: số lớp.

    Returns:
        Tuple (tokenizer, model).
    """
    raise NotImplementedError
