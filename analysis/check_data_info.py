import os
import csv
import pandas as pd

# === Nhập đường dẫn file CSV cần kiểm tra ===
file_path = "/root/trunglm8/BA_midterm_capstone/data/2024.csv"

# === 1️⃣ Tính dung lượng file ===
file_size = os.path.getsize(file_path) / (1024 ** 2)  # MB
print(f"📦 Kích thước file: {file_size:.2f} MB")

# === 2️⃣ Đếm số dòng (rows) ===
with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    n_rows = sum(1 for _ in f) - 1  # trừ dòng header
print(f"🧾 Số dòng (records): {n_rows:,}")

# === 3️⃣ Đếm số cột (columns) và lấy tên cột ===
with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f)
    header = next(reader)
    n_cols = len(header)
print(f"📊 Số cột (features): {n_cols}")
print(f"📋 Tên các cột: {header}")

# === 4️⃣ (Tuỳ chọn) Kiểm tra nhanh 5 dòng đầu tiên ===
print("\n🔍 5 dòng đầu tiên trong dataset:")
df_head = pd.read_csv(file_path, nrows=5)
print(df_head)
