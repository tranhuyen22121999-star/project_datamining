"""Bảng chính trên UIT-VSFC test.

Sau đó chạy mô hình tốt nhất (chọn theo dev) zero-shot trên Shopee/Tiki.
Nếu còn thời gian: fine-tune thêm và so trước/sau trên cùng tập test Shopee/Tiki.

Phụ trách: Người B.
Cách chạy: python scripts/09_evaluate.py
"""
import sys
from pathlib import Path

