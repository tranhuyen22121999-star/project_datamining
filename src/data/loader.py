"""Nạp UIT-VSFC và bộ Shopee/Tiki. Hai bộ luôn được nạp riêng, không gộp khi huấn luyện.

"""
import json
from pathlib import Path

# Mã nhãn khớp Encoded_sentiment của UIT-VSFC
LABEL_IDS = {"Negative": 0, "Neutral": 1, "Positive": 2}
_MAPPING_FILE = Path(__file__).resolve().parents[2] / "configs" / "star_mapping.json"
STAR_TO_LABEL = {
    int(star): LABEL_IDS[name]
    for star, name in json.loads(_MAPPING_FILE.read_text(encoding="utf-8")).items()
}


def stars_to_label(star):
    """Đổi số sao 1-5 sang nhãn 3 lớp theo configs/star_mapping.json.

    Args:
        star: số sao, là số nguyên từ 1 đến 5 (chấp nhận 4.0 hoặc "4").

    Returns:
        0, 1 hoặc 2.

    Raises:
        ValueError: khi số sao thiếu hoặc không hợp lệ.
    """
    try:
        value = float(star)
    except (TypeError, ValueError):
        raise ValueError(f"Số sao không hợp lệ: {star!r}") from None
    if value not in STAR_TO_LABEL:
        raise ValueError(f"Số sao không hợp lệ: {star!r}")
    return STAR_TO_LABEL[value]


def load_uit_vsfc(split):
    """Nạp một tập của UIT-VSFC.

    Args:
        split: "train", "dev" hoặc "test".

    Returns:
        DataFrame có cột id, text_raw, label.
    """
    raise NotImplementedError


def load_ecommerce(path):
    """Nạp đánh giá Shopee/Tiki, đổi số sao sang nhãn bằng stars_to_label.

    Args:
        path: đường dẫn file trong data/raw/ecommerce_reviews/.

    Returns:
        DataFrame có cột id, text_raw, star, label.
    """
    raise NotImplementedError


def split_ecommerce(df, seed):
    """Chia Shopee/Tiki thành train/dev/test trước khi chạy zero-shot.

    Args:
        df: dữ liệu đã loại trùng.
        seed: seed lấy từ config.

    Returns:
        Dict gồm ba DataFrame train, dev, test.
    """
    raise NotImplementedError
