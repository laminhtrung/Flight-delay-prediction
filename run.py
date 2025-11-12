import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

data_path = "/root/trunglm8/BA_midterm_capstone/data/delayed_2024.csv"
df = pd.read_csv(data_path)

### Time of day ###
df['hour_of_day'] = df['crs_dep_time']//100
df['hour_of_day'] = df['hour_of_day'].clip(upper=23)

# Keep delay by minutes for calculate MAE minutes
df['dep_delay_minutes'] = df['dep_delay'].clip(lower=0)

'''def delays(row):
    delay = row['dep_delay']
    if delay < 15:
        return 0
    else:
        return 1

df['delay'] = df.apply(delays, axis=1)
df = df.drop(columns='dep_delay')'''

df['delay'] = (df['dep_delay'] >= 15).astype(int)
df = df.drop(columns='dep_delay')

### Carrier ###
df['carrier'] = df['op_unique_carrier']
df = pd.get_dummies(df, columns=['carrier'])

### Route ###
top_airports = df['origin'].value_counts().nlargest(10).index
df['origin_grouped'] = df['origin'].apply(lambda x: x if x in top_airports else 'other')
origin_airport_dummies = pd.get_dummies(df['origin_grouped'], prefix='origin')

top_airports = df['dest'].value_counts().nlargest(10).index
df['dest_grouped'] = df['dest'].apply(lambda x: x if x in top_airports else 'other')
dest_airport_dummies = pd.get_dummies(df['dest_grouped'], prefix='dest')

df = pd.concat([df, origin_airport_dummies, dest_airport_dummies], axis=1)

### Congestion ###
if 'flight_number' not in df.columns:
    if 'op_carrier_fl_num' in df.columns:
        df['flight_number'] = df['op_carrier_fl_num']
    else:
        df['flight_number'] = np.arange(len(df))

# Đếm số chuyến xuất phát & đến theo (sân bay, giờ)
df['dep_congestion'] = df.groupby(['origin', 'hour_of_day'])['flight_number'].transform('count')
df['arr_congestion'] = df.groupby(['dest',   'hour_of_day'])['flight_number'].transform('count')
# Tổng hợp mức tắc nghẽn hệ thống
df['system_congestion'] = df['dep_congestion'] + df['arr_congestion']

df = df.drop(columns=['flight_number'])

# Encode hour/day cyclical
df['hour_sin'] = np.sin(2*np.pi*df['hour_of_day']/24)
df['hour_cos'] = np.cos(2*np.pi*df['hour_of_day']/24)
df['dow_sin']  = np.sin(2*np.pi*df['day_of_week']/7)
df['dow_cos']  = np.cos(2*np.pi*df['day_of_week']/7)
df = df.drop(columns=['hour_of_day', 'day_of_week'])

# (optional) lưu snapshot
save_path = "/root/trunglm8/BA_midterm_capstone/data/delayed_2024_v2.csv"
df.to_csv(save_path, index=False)
print(pd.read_csv(save_path, nrows=5))

### split train and test set ###
X = df.drop(columns=['delay'])
y_cls = df['delay']
y_reg = df['dep_delay_minutes']

X_train, X_test, y_train, y_test, y_train_reg, y_test_reg = train_test_split(
    X, y_cls, y_reg, test_size=0.2, random_state=64,stratify= y_cls
)

### Aggregate features ###
train_with_target = X_train.copy()
train_with_target['delay'] = y_train

avg_airline_delay = train_with_target.groupby('op_unique_carrier')['delay'].mean()
avg_origin_delay  = train_with_target.groupby('origin')['delay'].mean()

X_train['avg_airline_delay'] = X_train['op_unique_carrier'].map(avg_airline_delay)
X_test['avg_airline_delay']  = X_test['op_unique_carrier'].map(avg_airline_delay)
X_train['avg_origin_delay']  = X_train['origin'].map(avg_origin_delay)
X_test['avg_origin_delay']   = X_test['origin'].map(avg_origin_delay)

global_avg = y_train.mean()
X_test['avg_airline_delay'] = X_test['avg_airline_delay'].fillna(global_avg)
X_test['avg_origin_delay']  = X_test['avg_origin_delay'].fillna(global_avg)

# Drop string/grouped cols
drop_cols = ['op_unique_carrier', 'origin', 'dest', 'origin_grouped', 'dest_grouped']
X_train = X_train.drop(columns=drop_cols, errors='ignore')
X_test  = X_test.drop(columns=drop_cols, errors='ignore')

# Safety check
bad_cols_train = X_train.select_dtypes(include=['object']).columns.tolist()
bad_cols_test  = X_test.select_dtypes(include=['object']).columns.tolist()
if bad_cols_train or bad_cols_test:
    raise ValueError(f"Object columns remain! Train: {bad_cols_train} | Test: {bad_cols_test}")

### Normalize data ###
passthrough = [
    'carrier_9E','carrier_AA','carrier_AS','carrier_B6','carrier_DL','carrier_F9','carrier_G4','carrier_HA',
    'carrier_MQ','carrier_NK','carrier_OH','carrier_OO','carrier_UA','carrier_WN','carrier_YX',
    'origin_ATL','origin_CLT','origin_DEN','origin_DFW','origin_LAS','origin_LAX','origin_LGA','origin_ORD',
    'origin_PHX','origin_SEA','origin_other',
    'dest_ATL','dest_CLT','dest_DEN','dest_DFW','dest_LAS','dest_LAX','dest_LGA','dest_ORD',
    'dest_PHX','dest_SEA','dest_other'
]

columns_to_scale = [
    'month', 'day_of_month', 'crs_dep_time', 'crs_arr_time',
    'crs_elapsed_time', 'distance',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'avg_airline_delay', 'avg_origin_delay',
    'dep_congestion', 'arr_congestion', 'system_congestion'
]

preprocessor = ColumnTransformer(
    transformers=[
        ('scale', StandardScaler(), columns_to_scale),
        ('pass', 'passthrough', passthrough)
    ]
)

print("[i] Fitting preprocessor...")
preprocessor.fit(X_train)
print("[i] Transforming train/test...")
X_train_processed = preprocessor.transform(X_train)
X_test_processed  = preprocessor.transform(X_test)

X_train_processed = pd.DataFrame(
    X_train_processed, 
    columns=columns_to_scale + passthrough
)
print(X_train_processed.head())

# Save raw train/test (không transform)
train_path = "/root/trunglm8/BA_midterm_capstone/data/train_2024.csv"
test_path  = "/root/trunglm8/BA_midterm_capstone/data/test_2024.csv"
X_train.to_csv(train_path, index=False)
X_test.to_csv(test_path, index=False)

# --------------------------------------------- BASELINE ----------------------------------------------#

##################### CLASSIFICATION #######################
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, recall_score, precision_score, f1_score
import numpy as np

n_trees_cls = 100
clf_model = RandomForestClassifier(
    n_estimators=n_trees_cls,
    random_state=64,
    n_jobs=-1,
    class_weight={0:1, 1:6},   # Tăng trọng số class 1 để nâng Recall
    verbose=1
)

print("[i] Training RandomForestClassifier...")
clf_model.fit(X_train_processed, y_train)

# Lấy xác suất dự đoán class 1 (delay)
y_proba = clf_model.predict_proba(X_test_processed)[:, 1]

# Duyệt nhiều ngưỡng threshold để tìm Recall tốt nhất
thresholds = np.arange(0.20, 0.51, 0.05)  # từ 0.20 đến 0.50
results = []

print("\n================= THRESHOLD SCAN =================")
for thr in thresholds:
    y_pred_thr = (y_proba >= thr).astype(int)
    rec = recall_score(y_test, y_pred_thr)
    pre = precision_score(y_test, y_pred_thr)
    f1  = f1_score(y_test, y_pred_thr)
    results.append({"Threshold": thr, "Recall": rec, "Precision": pre, "F1": f1})
    print(f"Threshold={thr:.2f} | Recall={rec:.3f} | Precision={pre:.3f} | F1={f1:.3f}")

# Tạo bảng kết quả
df_results = pd.DataFrame(results)
print("\n=== BẢNG KẾT QUẢ THEO TỪNG NGƯỠNG ===")
print(df_results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Chọn threshold có F1 cao nhất
best = df_results.loc[df_results["F1"].idxmax()]
best_thr = best["Threshold"]
best_rec = best["Recall"]
best_pre = best["Precision"]
best_f1  = best["F1"]

print("\n================= BEST THRESHOLD =================")
print(f"✅ Best threshold = {best_thr:.2f}")
print(f"Recall = {best_rec:.3f}, Precision = {best_pre:.3f}, F1 = {best_f1:.3f}")

# Dự đoán với ngưỡng tốt nhất
y_pred_best = (y_proba >= best_thr).astype(int)
cm = confusion_matrix(y_test, y_pred_best)

print("\nConfusion Matrix (threshold={:.2f}):".format(best_thr))
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, digits=3))


##################### REGRESSION (MAE minutes) #######################
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

n_trees_reg = 100
reg_model = RandomForestRegressor(
    n_estimators=n_trees_reg,
    random_state=64,
    n_jobs = -1,
    verbose=1   # log nhẹ
    # gợi ý thêm nếu RAM chật: n_jobs=2, max_depth=20, min_samples_leaf=5, max_samples=0.5
)

print("[i] Training RandomForestRegressor...")
reg_model.fit(X_train_processed, y_train_reg)

y_pred_minutes = reg_model.predict(X_test_processed)
mae_minutes = mean_absolute_error(y_test_reg, y_pred_minutes)
print("MAE (minutes):", mae_minutes)



# -------------------------------------------------- STRETCH -------------------------------- #

# =================== LIGHTGBM (STRETCH) ===================
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, mean_absolute_error, r2_score
)

# ---- 1) Classification: delay >= 15min ----
try:
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    lgbm_early = True
except Exception:
    from lightgbm import LGBMClassifier
    lgbm_early = False

# imbalance weight
neg = int((y_train == 0).sum())
pos = int((y_train == 1).sum())
scale_pos = (neg/pos)*0.3

# split hold-out validation for early stopping
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_processed, y_train, test_size=0.1, random_state=64, stratify=y_train
)

# try GPU first, fallback CPU
clf_params_gpu = dict(
    boosting_type='gbdt', n_estimators=3000, learning_rate=0.03,
    num_leaves=64, max_depth=-1, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos, random_state=64
)
clf = None
for dev_key in ['device', 'device_type', None]:
    try:
        if dev_key == 'device':
            clf = LGBMClassifier(**clf_params_gpu, device='gpu')
        elif dev_key == 'device_type':
            clf = LGBMClassifier(**clf_params_gpu, device_type='gpu')
        else:
            raise TypeError("try CPU")
        break
    except TypeError:
        clf = None
        continue
if clf is None:
    clf = LGBMClassifier(**{**clf_params_gpu, 'n_estimators':1500, 'learning_rate':0.05})  # CPU

print("[i] Training LGBMClassifier (Stretch)...")
if lgbm_early:
    clf.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
else:
    # older API (hiếm gặp)
    clf.fit(X_tr, y_tr)

# predict proba on test
y_proba = clf.predict_proba(X_test_processed)[:, 1]

# scan thresholds to maximize Recall (you can switch to F1 if needed)
thresholds = np.arange(0.20, 0.51, 0.05)  # 0.20, 0.25, ..., 0.50 (bao gồm 0.50)
rows = []
for thr in thresholds:
    y_pred_thr = (y_proba >= thr).astype(int)
    rec = recall_score(y_test, y_pred_thr, zero_division=0)
    pre = precision_score(y_test, y_pred_thr, zero_division=0)
    f1  = f1_score(y_test, y_pred_thr, zero_division=0)
    acc = accuracy_score(y_test, y_pred_thr)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thr).ravel()
    rows.append({
        "threshold": thr,
        "recall": rec,
        "precision": pre,
        "f1": f1,
        "accuracy": acc,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn
    })

scan_df = pd.DataFrame(rows).sort_values(["threshold"]).reset_index(drop=True)

# In toàn bộ kết quả theo từng ngưỡng
print("\n=== THRESHOLD SCAN (per threshold) ===")
print(scan_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Chọn best theo F1
best_f1_row = scan_df.iloc[scan_df['f1'].idxmax()]
best_thr_f1 = float(best_f1_row["threshold"])

# (tuỳ chọn) Chọn best theo Recall để đối chiếu
best_rec_row = scan_df.iloc[scan_df['recall'].idxmax()]
best_thr_rec = float(best_rec_row["threshold"])

# Dự đoán với ngưỡng best theo F1
y_pred_best = (y_proba >= best_thr_f1).astype(int)

print("\n=== LightGBM CLASSIFICATION (Stretch) ===")
print("AUC:", roc_auc_score(y_test, y_proba))
print(f"Best threshold by F1 = {best_thr_f1:.2f} | F1={best_f1_row['f1']:.3f} | "
      f"Recall={best_f1_row['recall']:.3f} | Precision={best_f1_row['precision']:.3f} | Acc={best_f1_row['accuracy']:.3f}")
print(f"(Ref) Best threshold by Recall = {best_thr_rec:.2f} | Recall={best_rec_row['recall']:.3f} | "
      f"Precision={best_rec_row['precision']:.3f} | F1={best_rec_row['f1']:.3f}")

print("Confusion Matrix (best F1):\n", confusion_matrix(y_test, y_pred_best))
print("Classification Report (best F1):\n", classification_report(y_test, y_pred_best, digits=3))

# ---- 2) Regression: minutes of delay ----
try:
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    lgbm_early = True
except Exception:
    from lightgbm import LGBMRegressor
    lgbm_early = False

X_tr_r, X_val_r, y_tr_r, y_val_r = train_test_split(
    X_train_processed, y_train_reg, test_size=0.1, random_state=64
)
reg_params = dict(
    boosting_type='gbdt', n_estimators=3000, learning_rate=0.03,
    num_leaves=64, max_depth=-1, subsample=0.8, colsample_bytree=0.8,
    random_state=64
)
reg = None
for dev_key in ['device', 'device_type', None]:
    try:
        if dev_key == 'device':
            reg = LGBMRegressor(**reg_params, device='gpu')
        elif dev_key == 'device_type':
            reg = LGBMRegressor(**reg_params, device_type='gpu')
        else:
            raise TypeError("try CPU")
        break
    except TypeError:
        reg = None
        continue
if reg is None:
    reg = LGBMRegressor(**{**reg_params, 'n_estimators':1500, 'learning_rate':0.05})  # CPU

print("[i] Training LGBMRegressor (Stretch)...")
if lgbm_early:
    reg.fit(
        X_tr_r, y_tr_r,
        eval_set=[(X_val_r, y_val_r)],
        eval_metric='l1',  # MAE
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
else:
    reg.fit(X_tr_r, y_tr_r)

y_pred_minutes = reg.predict(X_test_processed)
mae_minutes = mean_absolute_error(y_test_reg, y_pred_minutes)
r2 = r2_score(y_test_reg, y_pred_minutes)
print("\n=== LightGBM REGRESSION (Stretch) ===")
print("MAE (minutes):", mae_minutes)
print("R2:", r2)

# ================ SHAP EXPLAINABILITY ================
# === SHAP for LightGBM (robust) ===
import numpy as np
import shap

# Lấy mẫu nhỏ để vẽ nhanh
idx = np.random.choice(X_test_processed.shape[0], size=min(3000, X_test_processed.shape[0]), replace=False)
X_shap = X_test_processed[idx]
# Nếu X_shap là sparse -> chuyển sang dense
try:
    import scipy.sparse as sp
    if sp.issparse(X_shap):
        X_shap = X_shap.toarray()
except Exception:
    pass
# Tên cột (nếu có DataFrame)
feature_names = None
try:
    feature_names = list(getattr(X_train, "columns", []))  # ưu tiên tên cột gốc
    if not feature_names:  # fallback sang cột sau ColumnTransformer nếu bạn có giữ
        feature_names = list(getattr(X_test_processed, "columns", []))
except Exception:
    feature_names = None
# Lấy SHAP values trực tiếp từ LightGBM
# shape = (n_samples, n_features + 1), cột cuối là bias
sv_full = clf.predict(X_shap, pred_contrib=True)
sv = sv_full[:, :-1]           # bỏ cột bias để vẽ summary
base_value = float(sv_full[:, -1].mean())  # base value (kỳ vọng)

# --- Global: summary plot ---
shap.summary_plot(sv, X_shap, feature_names=feature_names, show=True)

# --- Local: giải thích 3 mẫu bằng force_plot (legacy) hoặc waterfall (mới) ---
try:
    # Waterfall (API mới, đẹp hơn)
    for i in range(min(3, sv.shape[0])):
        ex = shap.Explanation(values=sv[i],
                              base_values=base_value,
                              data=X_shap[i],
                              feature_names=feature_names)
        shap.plots.waterfall(ex, show=True)
except Exception:
    # Fallback: force_plot (legacy)
    for i in range(min(3, sv.shape[0])):
        shap.force_plot(base_value, sv[i], X_shap[i], matplotlib=True, show=True)




'''
# ================ COST CALCULATOR (what-if) ================
MEAN_DELAY = float(y_test_reg[y_test >= 1].mean())
MEDIAN_DELAY = float(y_test_reg[y_test >= 1].median())
print("Mean delay (>=15m):", MEAN_DELAY, " | Median:", MEDIAN_DELAY)

# --- tham số chi phí (điều chỉnh cho kịch bản của bạn) ---
C_DELAY   = 80.0    # USD / phút trễ
DELTA_MIN = 10.0     # giảm được trung bình 6 phút nếu can thiệp
C_ACTION  = 100.0   # USD / lần can thiệp

# --- dự đoán theo threshold đã chọn (best_thr chẳng hạn) ---
y_pred = (y_proba >= best_thr_f1).astype(int)

# --- mặt nạ 4 ô của confusion matrix ---
TP_mask = (y_test == 1) & (y_pred == 1)
FP_mask = (y_test == 0) & (y_pred == 1)
FN_mask = (y_test == 1) & (y_pred == 0)
TN_mask = (y_test == 0) & (y_pred == 0)

# baseline: nếu KHÔNG can thiệp (mọi chuyến trễ trả đủ chi phí phút trễ)
baseline_cost = (y_test_reg[y_test == 1] * C_DELAY).sum()

# new cost khi ÁP DỤNG mô hình
# TP: giảm phút trễ, nhưng không âm; cộng chi phí action
tp_minutes_after = np.maximum(0.0, y_test_reg[TP_mask] - DELTA_MIN)
cost_tp = (tp_minutes_after * C_DELAY).sum() + C_ACTION * TP_mask.sum()

# FP: không trễ nhưng vẫn làm hành động
cost_fp = C_ACTION * FP_mask.sum()

# FN: bỏ sót trễ, trả nguyên phút trễ thật
cost_fn = (y_test_reg[FN_mask] * C_DELAY).sum()

# TN: 0
cost_tn = 0.0

new_cost   = cost_tp + cost_fp + cost_fn + cost_tn
savings    = baseline_cost - new_cost
n_flights  = len(y_test)
rate_apply = (TP_mask.sum() + FP_mask.sum()) / n_flights

print("\n[COST from CM + true minutes]")
print(f"TP={TP_mask.sum()}, FP={FP_mask.sum()}, FN={FN_mask.sum()}, TN={TN_mask.sum()}")
print(f"Baseline cost: {baseline_cost:,.0f} USD")
print(f"New cost:      {new_cost:,.0f} USD")
print(f"Total savings: {savings:,.0f} USD")
print(f"Savings/flight: {savings / n_flights:,.2f} USD")
print(f"Intervention rate: {rate_apply:.2%}")
'''


###COST CALCULATOR ###
import numpy as np

# ---- params (chỉnh theo kịch bản) ----
MCT = 45
r_misconn = 0.15
C_rebook, C_hotel, C_voucher = 120.0, 80.0, 20.0

alpha_crew, T_buffer, C_overtime = 1.0, 15.0, 30.0
beta_rot, C_rot_per_min = 0.4, 50.0
T_free, C_gate_per_min = 10.0, 10.0

N_pax = 150
C_30, C_60 = 3.0, 8.0  # goodwill/pax

delay = y_test_reg.values.astype(float)  # minutes

# --- components ---
misconn = (delay > MCT) * (N_pax*r_misconn*(C_rebook + C_hotel + C_voucher))
crew    = alpha_crew * np.clip(delay - T_buffer, 0, None) * C_overtime
rot     = beta_rot * delay * C_rot_per_min
ground  = np.clip(delay - T_free, 0, None) * C_gate_per_min
goodwil = np.where(delay<30, 0,
          np.where(delay<60, N_pax*C_30, N_pax*C_60))

cost_total = misconn + crew + rot + ground + goodwil
print(f"[COST/GT] Mean per-flight: ${cost_total.mean():.2f}, Total: ${cost_total.sum():,.0f}")

p = y_proba  # xác suất delay từ classifier
E_delay = y_pred_minutes  # dự đoán phút trễ từ regressor

misconn_E = (E_delay > MCT) * (N_pax*r_misconn*(C_rebook + C_hotel + C_voucher)) * p
crew_E    = alpha_crew * np.clip(E_delay - T_buffer, 0, None) * C_overtime
rot_E     = beta_rot * E_delay * C_rot_per_min
ground_E  = np.clip(E_delay - T_free, 0, None) * C_gate_per_min
goodwil_E = np.where(E_delay<30, 0,
             np.where(E_delay<60, N_pax*C_30, N_pax*C_60)) * p

cost_expect = misconn_E + crew_E + rot_E + ground_E + goodwil_E
print(f"[COST/EXP] Mean per-flight: ${cost_expect.mean():.2f}, Total: ${cost_expect.sum():,.0f}")

TAU = 0.35         # policy threshold
DELTA_MIN = 6.0    # phút trễ giảm nếu can thiệp
C_action = 100.0   # USD mỗi can thiệp

apply = (p >= TAU).astype(int)

# baseline = cost_total (tính theo ground-truth)
new_delay = np.maximum(0.0, delay - DELTA_MIN*apply)
misconn_new = (new_delay > MCT) * (N_pax*r_misconn*(C_rebook + C_hotel + C_voucher))
crew_new    = alpha_crew * np.clip(new_delay - T_buffer, 0, None) * C_overtime
rot_new     = beta_rot * new_delay * C_rot_per_min
ground_new  = np.clip(new_delay - T_free, 0, None) * C_gate_per_min
goodwil_new = np.where(new_delay<30, 0,
                np.where(new_delay<60, N_pax*C_30, N_pax*C_60))

new_cost = misconn_new + crew_new + rot_new + ground_new + goodwil_new + C_action*apply
savings = cost_total - new_cost

print(f"[POLICY] Apply rate: {apply.mean():.2%}")
print(f"[POLICY] Total savings: ${savings.sum():,.0f} | Per-flight: ${savings.mean():.2f}")



