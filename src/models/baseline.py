"""TF-IDF kết hợp SVM và Logistic Regression.

Phụ trách: Người A.
"""



from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def train_baseline(X_train, y_train, kind="svm", C=1.0, seed=42):
    """Huấn luyện mô hình baseline, có class weight.

    Args:
        X_train: ma trận đặc trưng.
        y_train: nhãn.
        kind: "svm" hoặc "logreg".
        C: hệ số điều chuẩn, chọn trên tập dev.
        seed: seed lấy từ config.

    Returns:
        Mô hình đã huấn luyện, có predict và predict_proba.
    """
    if kind == "svm":
        # LinearSVC không trả xác suất, nên hiệu chỉnh để predict() có confidence
        model = CalibratedClassifierCV(
            LinearSVC(C=C, class_weight="balanced", random_state=seed), cv=5
        )
    elif kind == "logreg":
        model = LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000, random_state=seed
        )
    else:
        raise ValueError(f'kind phải là "svm" hoặc "logreg", nhận {kind!r}')
    return model.fit(X_train, y_train)

