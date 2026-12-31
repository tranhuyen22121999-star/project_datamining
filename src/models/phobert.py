"""Fine-tune vinai/phobert-base (tối đa 256 token).

Phụ trách: Người B.
"""


from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def build_phobert(model_name="vinai/phobert-base", num_labels=3):
    """Nạp tokenizer và mô hình phân loại.

    Args:
        model_name: tên hoặc đường dẫn checkpoint.
        num_labels: số lớp.

    Returns:
        Tuple (tokenizer, model).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    return tokenizer, model


def make_phobert_loader(tokenizer, texts, labels, batch_size=16, max_length=256, shuffle=False):
    """Mã hóa câu (đã tách từ) thành batch cho PhoBERT.

    Args:
        tokenizer: tokenizer từ build_phobert.
        texts: danh sách câu đã tách từ.
        labels: danh sách nhãn cùng độ dài.
        batch_size: số câu mỗi batch.
        max_length: số token tối đa.
        shuffle: True cho tập train.

    Returns:
        DataLoader trả dict input_ids, attention_mask, labels.
    """
    data = [(str(text), int(label)) for text, label in zip(texts, labels)]

    def collate(batch):
        encoded = tokenizer(
            [text for text, _ in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["input_ids"].new_tensor([label for _, label in batch]),
        }

    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

