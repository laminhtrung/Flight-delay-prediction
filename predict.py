# predict_new.py
import joblib, pandas as pd
from pathlib import Path

MODELS_DIR = Path("/root/trunglm8/BA_midterm_capstone/outputs")  # thư mục gốc outputs
# chọn run mới nhất:
latest = sorted(MODELS_DIR.iterdir())[-1]
print("Using artifacts from:", latest)

pre = joblib.load(latest / "models" / "preprocessor.joblib")
clf = joblib.load(latest / "models" / "lgbm_classifier.joblib")  # hoặc rf_classifier.joblib
reg = joblib.load(latest / "models" / "lgbm_regressor.joblib")   # hoặc rf_regressor.joblib

# Load dữ liệu mới -> chuẩn hóa schema giống train (cần chạy cùng logic preprocess như trong script gốc!)
new_df = pd.read_csv("/path/to/new_flights.csv")

# TODO: áp dụng cùng bước: tạo hour_of_day, cyclical, dummies carrier, origin/dest grouped,
# congestion, aggregate avg_airline_delay/avg_origin_delay (có thể cần lưu các mapping từ train),
# drop cols text..., để X_new có đúng cột như X_train

X_new_processed = pre.transform(new_df)  # phải cùng schema

proba = clf.predict_proba(X_new_processed)[:, 1]
minutes_pred = reg.predict(X_new_processed)

out = pd.DataFrame({
    "proba_delay": proba,
    "pred_delay_minutes": minutes_pred
})
out.to_csv("/path/to/new_predictions.csv", index=False)
print("Saved /path/to/new_predictions.csv")
