"""FastAPI: endpoint POST /predict. Chạy bằng uvicorn sau khi cài đặt.

Phụ trách: Người B.
"""


def predict_endpoint(payload):
    """Nhận {"text": ...} và trả về label, confidence.

    Args:
        payload: thân yêu cầu JSON.

    Returns:
        Dict kết quả từ inference.predict.
    """
    raise NotImplementedError
