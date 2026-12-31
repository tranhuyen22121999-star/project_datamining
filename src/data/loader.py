"""Nạp UIT-VSFC và bộ Shopee/Tiki. Hai bộ luôn được nạp riêng, không gộp khi huấn luyện.

"""


import json
from pathlib import Path
import unicodedata
from sklearn.model_selection import train_test_split

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]

# Dữ liệu UIT-VSFC
UIT_DIR = _ROOT / "data" / "raw" / "uit-vsfc"
UIT_FILES = {"train": "train.json", "dev": "valid.json", "test": "test.json"}

LABEL_IDS = {"Negative": 0, "Neutral": 1, "Positive": 2}
_MAPPING_FILE = _ROOT / "configs" / "star_mapping.json"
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

def _read_json(path):
    """Đọc file JSON dạng một mảng hoặc mỗi dòng một đối tượng."""
    content = Path(path).read_text(encoding="utf-8-sig").strip()
    if content.startswith("["):
        return pd.DataFrame(json.loads(content))
    return pd.DataFrame([json.loads(line) for line in content.splitlines() if line.strip()])


def load_uit_vsfc(split):
    """Nạp một tập của UIT-VSFC.

    Args:
        split: "train", "dev" hoặc "test".

    Returns:
        DataFrame có cột id, text_raw, label.
    """
    if split not in UIT_FILES:
        raise ValueError(f"split phải là một trong {list(UIT_FILES)}, nhận {split!r}")
    raw = _read_json(UIT_DIR / UIT_FILES[split])
    names = {name.lower(): code for name, code in LABEL_IDS.items()}
    expected = raw["Sentiment"].str.lower().map(names)
    if not raw["Encoded_sentiment"].isin(LABEL_IDS.values()).all():
        raise ValueError(f"Có mã nhãn lạ trong tập {split}") 
    if not expected.eq(raw["Encoded_sentiment"]).all():
        raise ValueError(f"Nhãn chữ và mã nhãn không khớp trong tập {split}")
    return pd.DataFrame(
        {
            "id": [f"{split}_{i:05d}" for i in range(len(raw))],
            "text_raw": raw["Sentence"],
            "label": raw["Encoded_sentiment"],
            "topic": raw["Topic"]
        }
    )

def load_ecommerce(path):
    """Nạp đánh giá Shopee/Tiki, đổi số sao sang nhãn bằng stars_to_label.

    Args:
        path: đường dẫn file trong data/raw/ecommerce_reviews/.

    Returns:
        DataFrame có cột id, text_raw, star, label.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["com", "rat"])
    df = pd.DataFrame({
        "text_raw": raw["com"].astype(str).str.strip(),
        "star": raw["rat"],
        "product": raw["prod"],
    })
    df = df[df["text_raw"] != ""].copy()
    df["label"] = df["star"].map(stars_to_label)
    df["star"] = df["star"].astype(int)

# Khóa so trùng: chuẩn hóa Unicode, chữ thường, gộp khoảng trắng
    key = df["text_raw"].map(
        lambda t: " ".join(unicodedata.normalize("NFC", t).lower().split())
    )
    conflict = df.groupby(key)["label"].transform("nunique") > 1
    df = df[~conflict & ~key.duplicated()].reset_index(drop=True)

    df.insert(0, "id", [f"ecom_{i:05d}" for i in range(len(df))])
    return df[["id", "text_raw", "star", "label", "product"]]

def split_ecommerce(df, seed):
    """Chia Shopee/Tiki thành train/dev/test trước khi chạy zero-shot.

    Args:
        df: dữ liệu đã loại trùng.
        seed: seed lấy từ config.

    Returns:
        Dict gồm ba DataFrame train, dev, test.
    """
    train, rest = train_test_split(
        df, test_size=0.3, random_state=seed, stratify=df["label"]
    )
    dev, test = train_test_split(
        rest, test_size=0.5, random_state=seed, stratify=rest["label"]
    )
    return {
        name: part.reset_index(drop=True)
        for name, part in (("train", train), ("dev", dev), ("test", test))
    }
    
