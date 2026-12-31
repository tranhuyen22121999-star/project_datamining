# Phân tích cảm xúc tiếng Việt

3 lớp: tiêu cực, trung tính, tích cực. Quy trình CRISP-DM.

- Dữ liệu chính: UIT-VSFC (data/raw/uit-vsfc/).
- Dữ liệu cross-domain: Shopee/Tiki (data/raw/ecommerce_reviews/). Không gộp với UIT-VSFC khi huấn luyện.

## Đổi số sao sang nhãn (Shopee/Tiki)
| Số sao | Nhãn | Mã |
|---|---|---|
| 1-2 | tiêu cực | 0 |
| 3 | trung tính | 1 |
| 4-5 | tích cực | 2 |

## Cài đặt
    pip install -r requirements.txt

## Chạy
Chạy lần lượt scripts/01 đến 10. Hiện đây là bộ khung, các hàm chưa được cài đặt.
