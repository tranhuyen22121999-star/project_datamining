"""Vòng huấn luyện dùng chung cho BiLSTM và PhoBERT.

Phụ trách: Người B.
"""


def train(model, train_loader, dev_loader, config):
    """Huấn luyện và lưu checkpoint tốt nhất theo Macro-F1 trên dev.

    Args:
        model: mô hình PyTorch.
        train_loader: dữ liệu train.
        dev_loader: dữ liệu dev.
        config: siêu tham số.

    Returns:
        Đường dẫn checkpoint tốt nhất.
    """
    raise NotImplementedError
