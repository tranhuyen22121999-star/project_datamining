"""Ma trận nhầm lẫn.

Phụ trách: Người B.
"""


from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

DISPLAY_LABELS = ["Negative", "Neutral", "Positive"]


def plot_confusion(y_true, y_pred, out_path):
    """Vẽ và lưu confusion matrix.

    Màu là tỷ lệ theo hàng (nhãn thật), số trong ô là số câu.

    Args:
        y_true: nhãn thật.
        y_pred: nhãn dự đoán.
        out_path: file ảnh trong reports/figures/.
    """
    counts = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    rates = counts / counts.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(4.8, 4))
    display = ConfusionMatrixDisplay(rates, display_labels=DISPLAY_LABELS)
    display.plot(ax=ax, cmap="Blues", include_values=False, colorbar=False)
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{counts[i, j]:,}\n{rates[i, j]:.0%}", ha="center", va="center",
                color="white" if rates[i, j] > 0.5 else "black",
            )
    ax.set_title(Path(out_path).stem.replace("_", " "))
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
