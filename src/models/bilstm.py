"""Mô hình BiLSTM dùng fastText.

Phụ trách: Người B.
"""


from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader

PAD, UNK = "<pad>", "<unk>"


def build_vocab(train_texts, min_freq=1):
    """Tạo từ điển từ sang chỉ số, chỉ dùng tập train.

    Args:
        train_texts: danh sách câu đã tách từ.
        min_freq: bỏ từ xuất hiện ít hơn số lần này.

    Returns:
        Dict, "<pad>" là 0 và "<unk>" là 1.
    """
    counts = Counter(word for text in train_texts for word in text.lower().split())
    words = [PAD, UNK] + [w for w, c in counts.most_common() if c >= min_freq]
    return {word: index for index, word in enumerate(words)}


def make_bilstm_loader(texts, labels, vocab, batch_size=64, max_length=256, shuffle=False):
    """Đổi câu thành chỉ số và gom thành batch.

    Args:
        texts: danh sách câu.
        labels: danh sách nhãn cùng độ dài.
        vocab: từ điển từ build_vocab.
        batch_size: số câu mỗi batch.
        max_length: cắt câu dài hơn số từ này.
        shuffle: True cho tập train.

    Returns:
        DataLoader trả dict input_ids, attention_mask, labels.
    """
    data = []
    for text, label in zip(texts, labels):
        ids = [vocab.get(w, vocab[UNK]) for w in text.lower().split()[:max_length]]
        data.append((ids or [vocab[UNK]], int(label)))

    def collate(batch):
        longest = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), longest), vocab[PAD], dtype=torch.long)
        mask = torch.zeros_like(input_ids)
        for row, (ids, _) in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            mask[row, : len(ids)] = 1
        targets = torch.tensor([label for _, label in batch])
        return {"input_ids": input_ids, "attention_mask": mask, "labels": targets}

    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


class BiLSTMClassifier(nn.Module):
    """Embedding, BiLSTM, max pooling và lớp phân loại."""

    def __init__(self, embedding_matrix, num_labels=3, hidden_size=128, dropout=0.3):
        super().__init__()
        weights = torch.tensor(embedding_matrix, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.lstm = nn.LSTM(
            weights.size(1), hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, input_ids, attention_mask):
        lengths = attention_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.dropout(self.embedding(input_ids)),
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            output, batch_first=True, padding_value=float("-inf")
        )
        return self.classifier(self.dropout(output.max(dim=1).values))


def build_bilstm(embedding_matrix, num_labels=3, hidden_size=128, dropout=0.3):
    """Khởi tạo mạng BiLSTM.

    Args:
        embedding_matrix: ma trận fastText.
        num_labels: số lớp.
        hidden_size: kích thước ẩn mỗi chiều.
        dropout: tỷ lệ dropout.

    Returns:
        Mô hình PyTorch.
    """
    return BiLSTMClassifier(embedding_matrix, num_labels, hidden_size, dropout)

