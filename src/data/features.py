"""Trích xuất đặc trưng.

Phụ trách: Người B.
"""

import gzip

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def build_tfidf(train_texts, min_df=2, max_features=50000):
    """Fit TF-IDF (word và char n-gram) chỉ trên tập train.

    Args:
        train_texts: danh sách câu train (nên là text_segmented).
        min_df: bỏ n-gram xuất hiện ở ít hơn số câu này.
        max_features: số đặc trưng tối đa của mỗi loại (word, char).

    Returns:
        Vectorizer đã fit. Dùng .transform() cho dev và test.
    """
    word = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",  # giữ từ 1 ký tự và từ ghép nối bằng _
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word), ("char", char)]).fit(train_texts)


def load_fasttext(path, vocab, seed=42):
    """Tạo ma trận embedding từ fastText.

    Args:
        path: file vector dạng văn bản (.vec hoặc .vec.gz) trong data/external/.
        vocab: từ điển từ sang chỉ số. Nếu có "<pad>" thì dòng đó bằng 0.
        seed: seed để khởi tạo ngẫu nhiên cho từ không có vector.

    Returns:
        Ma trận numpy float32, dòng i là vector của từ có chỉ số i.
    """
    # Từ ghép (giảng_viên) có thể không có trong fastText, nên lấy thêm từng âm tiết
    needed = set(vocab)
    for word in vocab:
        needed.update(word.split("_"))

    vectors, dim = {}, None
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as file:
        for line in file:
            parts = line.rstrip().split(" ")
            if len(parts) <= 2:  # dòng tiêu đề "số_từ số_chiều"
                continue
            if dim is None:
                dim = len(parts) - 1
            if parts[0] in needed and len(parts) == dim + 1:
                vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    if dim is None:
        raise ValueError(f"Không đọc được vector nào từ {path}")

    rng = np.random.default_rng(seed)
    size = max(vocab.values(), default=-1) + 1
    matrix = rng.uniform(-0.25, 0.25, (size, dim)).astype(np.float32)
    for word, index in vocab.items():
        # Thử từ nguyên trước, không có thì lấy trung bình các âm tiết
        if word in vectors:
            matrix[index] = vectors[word]
        else:
            parts = [vectors[p] for p in word.split("_") if p in vectors]
            if parts:
                matrix[index] = np.mean(parts, axis=0)
    if "<pad>" in vocab:
        matrix[vocab["<pad>"]] = 0.0
    return matrix
