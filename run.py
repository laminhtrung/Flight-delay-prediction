import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
import os

data_path = "/root/trunglm8/BA_midterm_capstone/data/delayed_2024.csv"
df = pd.read_csv(data_path)

### Time of day ###
df['hour_of_day'] = df['crs_dep_time']//100
df['hour_of_day'] = df['hour_of_day'].clip(upper=23)

# Keep delay by minutes for calculate MAE minutes
df['dep_delay_minutes'] = df['dep_delay'].clip(lower=0)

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
    X, y_cls, y_reg, test_size=0.2, random_state=64, stratify=y_cls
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

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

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

##################### CLASSIFICATION (RandomForest) #######################
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    recall_score, precision_score, f1_score
)

n_trees_cls = 100
rf_clf_model = RandomForestClassifier(
    n_estimators=n_trees_cls,
    random_state=64,
    n_jobs= -1,
    class_weight={0:1, 1:6},   # Tăng trọng số class 1 để nâng Recall
    verbose=1
)

print("[i] Training RandomForestClassifier...")
rf_clf_model.fit(X_train_processed, y_train)

# Xác suất dự đoán class 1 (delay) của RF
rf_y_proba = rf_clf_model.predict_proba(X_test_processed)[:, 1]

# Duyệt nhiều ngưỡng threshold để tìm F1 tốt nhất
thresholds = np.arange(0.20, 0.51, 0.05)
rf_results = []

print("\n================= THRESHOLD SCAN (RandomForest) =================")
for thr in thresholds:
    y_pred_thr = (rf_y_proba >= thr).astype(int)
    rec = recall_score(y_test, y_pred_thr)
    pre = precision_score(y_test, y_pred_thr)
    f1  = f1_score(y_test, y_pred_thr)
    rf_results.append({"Threshold": thr, "Recall": rec, "Precision": pre, "F1": f1})
    print(f"Threshold={thr:.2f} | Recall={rec:.3f} | Precision={pre:.3f} | F1={f1:.3f}")

rf_scan_df = pd.DataFrame(rf_results)
print("\n=== BẢNG KẾT QUẢ THEO TỪNG NGƯỠNG (RandomForest) ===")
print(rf_scan_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

best_rf = rf_scan_df.loc[rf_scan_df["F1"].idxmax()]
best_thr = best_rf["Threshold"]
best_rec = best_rf["Recall"]
best_pre = best_rf["Precision"]
best_f1  = best_rf["F1"]

print("\n================= BEST THRESHOLD (RandomForest) =================")
print(f"✅ Best threshold = {best_thr:.2f}")
print(f"Recall = {best_rec:.3f}, Precision = {best_pre:.3f}, F1 = {best_f1:.3f}")

y_pred_best = (rf_y_proba >= best_thr).astype(int)
rf_cm = confusion_matrix(y_test, y_pred_best)

print("\nConfusion Matrix (RandomForest, threshold={:.2f}):".format(best_thr))
print(rf_cm)
print("\nClassification Report (RandomForest):")
print(classification_report(y_test, y_pred_best, digits=3))


##################### REGRESSION (RandomForest, MAE minutes) #######################
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

n_trees_reg = 100
rf_reg_model = RandomForestRegressor(
    n_estimators=n_trees_reg,
    random_state=64,
    n_jobs=-1,
    verbose=1
)

print("[i] Training RandomForestRegressor...")
rf_reg_model.fit(X_train_processed, y_train_reg)

rf_y_pred_minutes = rf_reg_model.predict(X_test_processed)
mae_rf_minutes = mean_absolute_error(y_test_reg, rf_y_pred_minutes)
print("MAE (minutes) - RF:", mae_rf_minutes)



# -------------------------------------------------- STRETCH -------------------------------- #

# =================== LIGHTGBM (STRETCH) ===================
from sklearn.metrics import (
    roc_auc_score, r2_score
)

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
lgbm_clf = None
for dev_key in ['device', 'device_type', None]:
    try:
        if dev_key == 'device':
            lgbm_clf = LGBMClassifier(**clf_params_gpu, device='gpu')
        elif dev_key == 'device_type':
            lgbm_clf = LGBMClassifier(**clf_params_gpu, device_type='gpu')
        else:
            raise TypeError("try CPU")
        break
    except TypeError:
        lgbm_clf = None
        continue
if lgbm_clf is None:
    lgbm_clf = LGBMClassifier(**{**clf_params_gpu, 'n_estimators':1500, 'learning_rate':0.05})  # CPU

print("[i] Training LGBMClassifier (Stretch)...")
if lgbm_early:
    lgbm_clf.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
else:
    lgbm_clf.fit(X_tr, y_tr)

# predict proba on test (LightGBM)
y_proba = lgbm_clf.predict_proba(X_test_processed)[:, 1]

# scan thresholds to maximize Recall (or F1)
thresholds = np.arange(0.20, 0.51, 0.05)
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

print("\n=== THRESHOLD SCAN (LightGBM) ===")
print(scan_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

best_f1_row = scan_df.iloc[scan_df['f1'].idxmax()]
best_thr_f1 = float(best_f1_row["threshold"])

best_rec_row = scan_df.iloc[scan_df['recall'].idxmax()]
best_thr_rec = float(best_rec_row["threshold"])

y_pred_best_lgbm = (y_proba >= best_thr_f1).astype(int)

print("\n=== LightGBM CLASSIFICATION (Stretch) ===")
print("AUC:", roc_auc_score(y_test, y_proba))
print(f"Best threshold by F1 = {best_thr_f1:.2f} | F1={best_f1_row['f1']:.3f} | "
      f"Recall={best_f1_row['recall']:.3f} | Precision={best_f1_row['precision']:.3f} | Acc={best_f1_row['accuracy']:.3f}")
print(f"(Ref) Best threshold by Recall = {best_thr_rec:.2f} | Recall={best_rec_row['recall']:.3f} | "
      f"Precision={best_rec_row['precision']:.3f} | F1={best_rec_row['f1']:.3f}")

lgbm_cm = confusion_matrix(y_test, y_pred_best_lgbm)
print("Confusion Matrix (LightGBM, best F1):\n", lgbm_cm)
print("Classification Report (LightGBM, best F1):\n", classification_report(y_test, y_pred_best_lgbm, digits=3))

# ---- 2) Regression: minutes of delay (LightGBM) ----
try:
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    lgbm_early_reg = True
except Exception:
    from lightgbm import LGBMRegressor
    lgbm_early_reg = False

X_tr_r, X_val_r, y_tr_r, y_val_r = train_test_split(
    X_train_processed, y_train_reg, test_size=0.1, random_state=64
)
reg_params = dict(
    boosting_type='gbdt', n_estimators=3000, learning_rate=0.03,
    num_leaves=64, max_depth=-1, subsample=0.8, colsample_bytree=0.8,
    random_state=64
)
lgbm_reg = None
for dev_key in ['device', 'device_type', None]:
    try:
        if dev_key == 'device':
            lgbm_reg = LGBMRegressor(**reg_params, device='gpu')
        elif dev_key == 'device_type':
            lgbm_reg = LGBMRegressor(**reg_params, device_type='gpu')
        else:
            raise TypeError("try CPU")
        break
    except TypeError:
        lgbm_reg = None
        continue
if lgbm_reg is None:
    lgbm_reg = LGBMRegressor(**{**reg_params, 'n_estimators':1500, 'learning_rate':0.05})  # CPU

print("[i] Training LGBMRegressor (Stretch)...")
if lgbm_early_reg:
    lgbm_reg.fit(
        X_tr_r, y_tr_r,
        eval_set=[(X_val_r, y_val_r)],
        eval_metric='l1',  # MAE
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=100)]
    )
else:
    lgbm_reg.fit(X_tr_r, y_tr_r)

y_pred_minutes = lgbm_reg.predict(X_test_processed)
mae_lgbm_minutes = mean_absolute_error(y_test_reg, y_pred_minutes)
r2 = r2_score(y_test_reg, y_pred_minutes)
print("\n=== LightGBM REGRESSION (Stretch) ===")
print("MAE (minutes) - LGBM:", mae_lgbm_minutes)
print("R2:", r2)


# ============ SAVE MODELS & PREPROCESSOR ============
from joblib import dump
model_dir = "/root/trunglm8/BA_midterm_capstone/models"
os.makedirs(model_dir, exist_ok=True)

# Lưu preprocessor
dump(preprocessor, os.path.join(model_dir, "preprocessor.pkl"))

# Lưu RandomForest
dump(rf_clf_model, os.path.join(model_dir, "rf_classifier.pkl"))
dump(rf_reg_model, os.path.join(model_dir, "rf_regressor.pkl"))

# Lưu LightGBM
dump(lgbm_clf, os.path.join(model_dir, "lgbm_classifier.pkl"))
dump(lgbm_reg, os.path.join(model_dir, "lgbm_regressor.pkl"))

# Lưu threshold RF & LGBM
with open(os.path.join(model_dir, "thresholds.txt"), "w") as f:
    f.write(f"rf_best_threshold_F1={float(best_thr):.4f}\n")
    f.write(f"lgbm_best_threshold_F1={float(best_thr_f1):.4f}\n")
    
    
# ================ SHAP EXPLAINABILITY ================
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

idx = np.random.choice(X_test_processed.shape[0], size=min(3000, X_test_processed.shape[0]), replace=False)
X_shap = X_test_processed[idx]

try:
    import scipy.sparse as sp
    if sp.issparse(X_shap):
        X_shap = X_shap.toarray()
except Exception:
    pass

feature_names = None
try:
    feature_names = list(getattr(X_train, "columns", []))
    if not feature_names:
        feature_names = list(getattr(X_train_processed, "columns", []))
except Exception:
    feature_names = None

sv_full = lgbm_clf.predict(X_shap, pred_contrib=True)
sv = sv_full[:, :-1]
base_value = float(sv_full[:, -1].mean())

shap_dir = "/root/trunglm8/BA_midterm_capstone/outputs/shap"
os.makedirs(shap_dir, exist_ok=True)

def save_current_fig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

shap.summary_plot(sv, X_shap, feature_names=feature_names, show=False)
save_current_fig(os.path.join(shap_dir, "summary_lightgbm_cls.png"))

try:
    for i in range(min(3, sv.shape[0])):
        ex = shap.Explanation(values=sv[i],
                              base_values=base_value,
                              data=X_shap[i],
                              feature_names=feature_names)
        shap.plots.waterfall(ex, show=False)
        save_current_fig(os.path.join(shap_dir, f"waterfall_lightgbm_cls_{i}.png"))
except Exception:
    for i in range(min(3, sv.shape[0])):
        shap.force_plot(base_value, sv[i], X_shap[i], matplotlib=True, show=False)
        save_current_fig(os.path.join(shap_dir, f"force_lightgbm_cls_{i}.png"))


### COST CALCULATOR & POLICY OPTIMIZATION ###

# ================== 1. THAM SỐ COST MODEL (GIỮ CỐ ĐỊNH) ==================
MCT = 45
r_misconn = 0.15
C_rebook, C_hotel, C_voucher = 120.0, 80.0, 20.0

alpha_crew, T_buffer, C_overtime = 1.0, 15.0, 30.0
beta_rot, C_rot_per_min = 0.4, 50.0
T_free, C_gate_per_min = 10.0, 10.0

N_pax = 150
C_30, C_60 = 3.0, 8.0  # goodwill/pax

DELTA_MIN = 6.0    # phút trễ giảm nếu can thiệp (kịch bản cố định)
C_action  = 100.0  # USD mỗi can thiệp

# ================== 2. DỮ LIỆU ĐẦU VÀO ==================
delay = y_test_reg.values.astype(float)  # delay thực tế (phút)
p = y_proba  # xác suất trễ từ LGBM classifier

# ================== 3a. COST GROUND-TRUTH (BASELINE) ==================
misconn = (delay > MCT) * (N_pax * r_misconn * (C_rebook + C_hotel + C_voucher))
crew    = alpha_crew * np.clip(delay - T_buffer, 0, None) * C_overtime
rot     = beta_rot * delay * C_rot_per_min
ground  = np.clip(delay - T_free, 0, None) * C_gate_per_min
goodwil = np.where(
    delay < 30,
    0,
    np.where(delay < 60, N_pax * C_30, N_pax * C_60)
)

cost_total = misconn + crew + rot + ground + goodwil

print(f"[BASELINE COST/GT] Mean per-flight: ${cost_total.mean():.2f}, "
      f"Total: ${cost_total.sum():,.0f}")

# ================== 3b. EXPECTED COST (dựa trên mô hình LGBM) ==================
E_delay = y_pred_minutes.astype(float)  # từ LGBM reg

misconn_E = (E_delay > MCT) * (N_pax * r_misconn * (C_rebook + C_hotel + C_voucher)) * p
crew_E    = alpha_crew * np.clip(E_delay - T_buffer, 0, None) * C_overtime
rot_E     = beta_rot * E_delay * C_rot_per_min
ground_E  = np.clip(E_delay - T_free, 0, None) * C_gate_per_min
goodwil_E = np.where(
    E_delay < 30,
    0,
    np.where(E_delay < 60, N_pax * C_30, N_pax * C_60)
) * p

cost_expect = misconn_E + crew_E + rot_E + ground_E + goodwil_E

print(f"[COST/EXP] Mean per-flight: ${cost_expect.mean():.2f}, "
      f"Total: ${cost_expect.sum():,.0f}")


# ================== 4. HÀM TÍNH COST SAU CAN THIỆP VỚI 1 TAU ==================
def evaluate_policy_for_tau(tau_value: float):
    apply = (p >= tau_value).astype(int)

    new_delay = np.maximum(0.0, delay - DELTA_MIN * apply)

    misconn_new = (new_delay > MCT) * (N_pax * r_misconn * (C_rebook + C_hotel + C_voucher))
    crew_new    = alpha_crew * np.clip(new_delay - T_buffer, 0, None) * C_overtime
    rot_new     = beta_rot * new_delay * C_rot_per_min
    ground_new  = np.clip(new_delay - T_free, 0, None) * C_gate_per_min
    goodwil_new = np.where(
        new_delay < 30,
        0,
        np.where(new_delay < 60, N_pax * C_30, N_pax * C_60)
    )

    new_cost = misconn_new + crew_new + rot_new + ground_new + goodwil_new + C_action * apply
    savings  = cost_total - new_cost

    result = {
        "TAU": tau_value,
        "apply_rate": apply.mean(),
        "total_cost": new_cost.sum(),
        "mean_cost_per_flight": new_cost.mean(),
        "total_savings": savings.sum(),
        "mean_savings_per_flight": savings.mean(),
    }
    return result

# ================== 5. GRID-SEARCH TỐI ƯU TAU ==================
taus = np.arange(0.05, 0.96, 0.05)
policy_results = []

for tau in taus:
    res = evaluate_policy_for_tau(tau)
    policy_results.append(res)
    print(f"[TAU={tau:.2f}] Apply rate={res['apply_rate']:.2%} | "
          f"Mean savings/flight=${res['mean_savings_per_flight']:.2f}")

df_res = pd.DataFrame(policy_results)

best_by_savings = df_res.sort_values("total_savings", ascending=False).iloc[0]
best_TAU = float(best_by_savings["TAU"])

print("\n========== BEST POLICY (MAX TOTAL SAVINGS) ==========")
print(best_by_savings)


# ============ SAVE METRICS TO JSON ============
import json
from pathlib import Path

out_dir = Path("/root/trunglm8/BA_midterm_capstone/outputs")
out_dir.mkdir(parents=True, exist_ok=True)
metrics_path = out_dir / "metrics.json"

def to_py(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x

results_dict = {
    "random_forest": {
        "classification": {
            "threshold_scan": rf_scan_df.to_dict(orient="records"),
            "best_by_F1": {
                "threshold": to_py(best_thr),
                "recall": to_py(best_rec),
                "precision": to_py(best_pre),
                "f1": to_py(best_f1),
                "confusion_matrix": rf_cm.tolist()
            }
        },
        "regression": {
            "MAE_minutes": to_py(mae_rf_minutes)
        }
    },
    "lightgbm": {
        "classification": {
            "AUC": to_py(roc_auc_score(y_test, y_proba)),
            "threshold_scan": scan_df.to_dict(orient="records"),
            "best_by_F1": {
                "threshold": to_py(best_thr_f1),
                "recall": to_py(best_f1_row['recall']),
                "precision": to_py(best_f1_row['precision']),
                "f1": to_py(best_f1_row['f1']),
                "accuracy": to_py(best_f1_row['accuracy']),
                "confusion_matrix": lgbm_cm.tolist()
            },
            "best_by_Recall_ref": {
                "threshold": to_py(best_thr_rec),
                "recall": to_py(best_rec_row['recall']),
                "precision": to_py(best_rec_row['precision']),
                "f1": to_py(best_rec_row['f1']),
                "accuracy": to_py(best_rec_row['accuracy'])
            }
        },
        "regression": {
            "MAE_minutes": to_py(mae_lgbm_minutes),
            "R2": to_py(r2)
        }
    },
    "cost": {
        "ground_truth": {
            "mean_per_flight": to_py(cost_total.mean()),
            "total": to_py(cost_total.sum())
        },
        "expected": {
            "mean_per_flight": to_py(cost_expect.mean()),
            "total": to_py(cost_expect.sum())
        },
        "policy": {
            "apply_rate": to_py(best_by_savings["apply_rate"]),
            "total_cost": to_py(best_by_savings["total_cost"]),
            "mean_cost_per_flight": to_py(best_by_savings["mean_cost_per_flight"]),
            "total_savings": to_py(best_by_savings["total_savings"]),
            "mean_savings_per_flight": to_py(best_by_savings["mean_savings_per_flight"]),
            "params": {
                "TAU": to_py(best_TAU),
                "DELTA_MIN": to_py(DELTA_MIN),
                "C_action": to_py(C_action)
            }
        }
    },
    "artifacts": {
        "models_dir": str(model_dir),
        "shap_dir": str(shap_dir),
        "shap_images": sorted([p.name for p in Path(shap_dir).glob("*.png")])
    }
}

with open(metrics_path, "w") as f:
    json.dump(results_dict, f, indent=2)
print(f"[i] Saved metrics JSON -> {metrics_path}")
