"""Suy luận dùng chung cho API và demo.

Phụ trách: Người B.
"""


import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..data.preprocess import preprocess

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
LABELS = ["negative", "neutral", "positive"]
BEST_FILE = MODELS_DIR / "best_model.json"


def prepare_texts(texts, name):
    """Tiền xử lý câu đúng theo cách của từng mô hình.

    Args:
        texts: danh sách câu gốc.
        name: "svm", "logreg", "bilstm" hoặc "phobert".

    Returns:
        Danh sách câu đã xử lý.
    """
    # Baseline: gắn thẻ phủ định, lọc stopwords. Mô hình học sâu: chỉ làm sạch và tách từ.
    keep_all = name in ("bilstm", "phobert")
    return [preprocess(t, for_phobert=keep_all) for t in texts]


@lru_cache(maxsize=None)
def load_model(name):
    """Nạp mô hình đã lưu trong models/.

    Chỉ nạp file do chính project tạo ra, vì pickle có thể chạy mã tùy ý.

    Args:
        name: "svm", "logreg", "bilstm" hoặc "phobert".

    Returns:
        Hàm nhận danh sách câu đã xử lý, trả ma trận xác suất (số câu, 3).
    """
    if name in ("svm", "logreg"):
        with open(MODELS_DIR / "baseline" / f"{name}.pkl", "rb") as file:
            saved = pickle.load(file)
        return lambda texts: saved["model"].predict_proba(saved["vectorizer"].transform(texts))

    if name == "bilstm":
        import torch

        from ..models.bilstm import build_bilstm, make_bilstm_loader
        from ..models.trainer import predict_loader

        saved = torch.load(MODELS_DIR / "bilstm" / "best.pt", map_location="cpu")
        state, vocab = saved["state_dict"], saved["vocab"]
        model = build_bilstm(
            np.zeros(tuple(state["embedding.weight"].shape), dtype=np.float32),
            hidden_size=state["lstm.weight_ih_l0"].shape[0] // 4,
        )
        model.load_state_dict(state)
        return lambda texts: predict_loader(
            model, make_bilstm_loader(texts, [0] * len(texts), vocab)
        )[2]

    if name == "phobert":
        from ..models.phobert import build_phobert, make_phobert_loader
        from ..models.trainer import predict_loader

        tokenizer, model = build_phobert(str(MODELS_DIR / "phobert" / "checkpoint"))
        return lambda texts: predict_loader(
            model, make_phobert_loader(tokenizer, texts, [0] * len(texts))
        )[2]

    raise ValueError(f"Không có mô hình tên {name!r}")


def predict_proba(texts, name):
    """Xác suất 3 lớp cho danh sách câu gốc.

    Args:
        texts: danh sách câu gốc.
        name: tên mô hình.

    Returns:
        Mảng numpy (số câu, 3).
    """
    return load_model(name)(prepare_texts(texts, name))


def predict(text, name=None):
    """Dự đoán cảm xúc của một câu.

    Args:
        text: câu gốc.
        name: tên mô hình; None thì dùng mô hình tốt nhất ghi trong
            models/best_model.json (do notebook 04 tạo).

    Returns:
        Dict {"label": str, "confidence": float}.
    """
    if not str(text).strip():
        raise ValueError("Câu đầu vào đang trống")
    if name is None:
        name = json.loads(BEST_FILE.read_text(encoding="utf-8"))["name"]
    probs = predict_proba([text], name)[0]
    best = int(np.argmax(probs))
    return {"label": LABELS[best], "confidence": float(probs[best])}

