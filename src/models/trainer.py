"""Vòng huấn luyện dùng chung cho BiLSTM và PhoBERT.

Phụ trách: Người B.
"""


import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


def predict_loader(model, loader):
    """Dự đoán trên một DataLoader.

    Args:
        model: BiLSTM hoặc PhoBERT.
        loader: DataLoader trả dict input_ids, attention_mask, labels.

    Returns:
        Tuple (y_true, y_pred, xác suất) dạng mảng numpy.
    """
    device = next(model.parameters()).device
    model.eval()
    truths, probs = [], []
    with torch.no_grad():
        for batch in loader:
            logits = _logits(model, batch, device)
            probs.append(torch.softmax(logits, dim=1).cpu())
            truths.append(batch["labels"])
    probs = torch.cat(probs).numpy()
    return torch.cat(truths).numpy(), probs.argmax(axis=1), probs


def _logits(model, batch, device):
    output = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
    )
    # PhoBERT trả đối tượng có .logits, BiLSTM trả tensor
    return getattr(output, "logits", output)


def train(model, train_loader, dev_loader, config):
    """Huấn luyện và lưu checkpoint tốt nhất theo Macro-F1 trên dev.

    Args:
        model: mô hình PyTorch.
        train_loader: dữ liệu train.
        dev_loader: dữ liệu dev.
        config: dict gồm lr, epochs, output_dir. Tùy chọn: seed (42),
            class_weight (True), warmup_ratio (0.0), patience (None),
            tokenizer (PhoBERT), vocab (BiLSTM) để lưu kèm checkpoint.
            Muốn kết quả lặp lại được thì đặt seed cả trước khi tạo mô hình.

    Returns:
        Đường dẫn checkpoint tốt nhất.
    """
    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    weight = None
    if config.get("class_weight", True):
        labels = torch.tensor([item[1] for item in train_loader.dataset])
        counts = torch.bincount(labels, minlength=3).float()
        weight = (counts.sum() / (len(counts) * counts.clamp(min=1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]))
    total = len(train_loader) * config["epochs"]
    warmup = int(total * config.get("warmup_ratio", 0.0))

    def schedule(step):
        if not warmup:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(1, total - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    is_hf = hasattr(model, "save_pretrained")
    checkpoint = output_dir if is_hf else output_dir / "best.pt"

    best_f1, best_state, waited = -1.0, None, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(_logits(model, batch, device), batch["labels"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()

        y_true, y_pred, _ = predict_loader(model, dev_loader)
        f1 = f1_score(y_true, y_pred, average="macro")
        print(f"epoch {epoch}: loss {loss_sum / len(train_loader):.4f}, dev macro-F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1, waited = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if is_hf:
                model.save_pretrained(checkpoint)
                if config.get("tokenizer") is not None:
                    config["tokenizer"].save_pretrained(checkpoint)
            else:
                torch.save({"state_dict": best_state, "vocab": config.get("vocab")}, checkpoint)
        else:
            waited += 1
            if config.get("patience") and waited >= config["patience"]:
                break

    model.load_state_dict(best_state)  # trả mô hình về trạng thái tốt nhất
    return str(checkpoint)

