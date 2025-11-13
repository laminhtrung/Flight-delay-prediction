#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Full EDA cho bài toán delay >=15 phút.

Gồm:
1. Thống kê Data
2. Target & Sanity
3. Patterns theo thời gian + không gian
4. Correlation + MI + WOE
5. VẼ BIỂU ĐỒ PNG đầy đủ
"""

# ============================ IMPORT ============================
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif


# ============================ TIỆN ÍCH ============================

def pick_col(df, candidates, required=False, default=None, desc=""):
    """Chọn 1 cột phù hợp."""
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Không tìm thấy cột {desc} trong list: {candidates}")
    return default


# ============================ CHUẨN HÓA CỘT ============================

def prepare_common_columns(df):
    """Chuẩn hóa các cột chính."""

    # dep_delay
    dep_delay_col = pick_col(
        df, ["dep_delay", "DepDelay", "dep_delay_minutes"], True, desc="dep_delay"
    )
    df[dep_delay_col] = pd.to_numeric(df[dep_delay_col], errors="coerce")

    # target
    df["dep_del15"] = (df[dep_delay_col] >= 15).astype(int)

    # cancelled
    cancel_col = pick_col(df, ["cancelled", "Cancelled", "cancel"], False)
    if cancel_col is None:
        df["cancelled_bin"] = 0
        cancel_col = "cancelled_bin"
    df[cancel_col] = df[cancel_col].fillna(0).astype(int)

    # diverted
    divert_col = pick_col(df, ["diverted", "Diverted"], False)
    if divert_col is None:
        df["diverted_bin"] = 0
        divert_col = "diverted_bin"
    df[divert_col] = df[divert_col].fillna(0).astype(int)

    # carrier
    carrier_col = pick_col(
        df,
        ["op_unique_carrier", "Reporting_Airline", "carrier"],
        True, desc="carrier"
    )
    df["carrier_std"] = df[carrier_col].astype(str)

    # origin, dest
    origin_col = pick_col(df, ["origin", "Origin"], True, desc="origin")
    dest_col = pick_col(df, ["dest", "Dest"], True, desc="dest")

    df["origin_std"] = df[origin_col].astype(str)
    df["dest_std"] = df[dest_col].astype(str)
    df["route_std"] = df["origin_std"] + "-" + df["dest_std"]

    # month
    mcol = pick_col(df, ["month", "Month"], False)
    df["month_std"] = pd.to_numeric(df[mcol], errors="coerce") if mcol else pd.NA

    # day_of_week
    dow_col = pick_col(df, ["day_of_week", "DayOfWeek"], False)
    df["dow_std"] = pd.to_numeric(df[dow_col], errors="coerce") if dow_col else pd.NA

    # hour_of_day
    tcol = pick_col(df, ["crs_dep_time", "CRSDepTime"], False)
    if tcol:
        t = pd.to_numeric(df[tcol], errors="coerce")
        df["hour_of_day"] = (t // 100).clip(0, 23)
    else:
        df["hour_of_day"] = pd.NA

    # distance
    dcol = pick_col(df, ["distance", "Distance"], False)
    df["distance_std"] = pd.to_numeric(df[dcol], errors="coerce") if dcol else np.nan

    # elapsed time
    ecol = pick_col(df, ["crs_elapsed_time", "CRSElapsedTime"], False)
    df["elapsed_std"] = pd.to_numeric(df[ecol], errors="coerce") if ecol else np.nan

    return {
        "dep_delay_col": dep_delay_col,
        "dep_del15_col": "dep_del15",
        "cancel_col": cancel_col,
        "divert_col": divert_col,
        "carrier_col": "carrier_std",
        "origin_col": "origin_std",
        "dest_col": "dest_std",
        "route_col": "route_std",
        "month_col": "month_std",
        "dow_col": "dow_std",
        "hour_col": "hour_of_day",
        "distance_col": "distance_std",
        "elapsed_col": "elapsed_std",
    }


# ============================ BẢNG THỐNG KÊ ============================

def table_basic_info(df, m, outdir):
    dep_delay = m["dep_delay_col"]
    dep_del15 = m["dep_del15_col"]
    carrier = m["carrier_col"]
    cancel_col = m["cancel_col"]

    # shape
    pd.DataFrame({
        "metric": ["rows", "columns"],
        "value": [df.shape[0], df.shape[1]]
    }).to_csv(f"{outdir}/01_shape.csv", index=False)

    # flights by carrier
    g = df.groupby(carrier)
    tbl = pd.DataFrame({
        "total_flights": g.size(),
        "delay15": g[dep_del15].sum(),
        "cancelled": g[cancel_col].sum(),
        "avg_dep_delay": g[dep_delay].mean(),
    }).reset_index().rename(columns={carrier: "carrier"})
    tbl.to_csv(f"{outdir}/02_flights_by_carrier.csv", index=False)


def table_sanity_target(df, m, outdir):
    dep_del15 = m["dep_del15_col"]
    cancel_col = m["cancel_col"]
    divert_col = m["divert_col"]

    pd.DataFrame({
        "metric": ["cancelled", "diverted"],
        "value": [df[cancel_col].sum(), df[divert_col].sum()]
    }).to_csv(f"{outdir}/03_cancel_divert.csv", index=False)

    vc = df[dep_del15].value_counts().reset_index()
    vc.columns = ["dep_del15", "count"]
    vc["ratio"] = vc["count"] / vc["count"].sum()
    vc.to_csv(f"{outdir}/04_target_imbalance.csv", index=False)


def table_patterns(df, m, outdir):
    dep_del15 = m["dep_del15_col"]
    hour = m["hour_col"]
    dow = m["dow_col"]
    month = m["month_col"]
    origin = m["origin_col"]
    dest = m["dest_col"]
    route = m["route_col"]
    carrier = m["carrier_col"]

    def agg(x): return pd.Series({
        "n": len(x),
        "delay15": x[dep_del15].sum(),
        "rate": x[dep_del15].mean(),
    })

    # time
    if hour in df.columns:
        df.groupby(hour).apply(agg).reset_index().to_csv(f"{outdir}/05_hour.csv", index=False)
    if dow in df.columns:
        df.groupby(dow).apply(agg).reset_index().to_csv(f"{outdir}/06_dow.csv", index=False)
    if month in df.columns:
        df.groupby(month).apply(agg).reset_index().to_csv(f"{outdir}/07_month.csv", index=False)

    # space
    df.groupby(origin).apply(agg).reset_index().to_csv(f"{outdir}/08_origin.csv", index=False)
    df.groupby(dest).apply(agg).reset_index().to_csv(f"{outdir}/09_dest.csv", index=False)
    df.groupby(route).apply(agg).reset_index().to_csv(f"{outdir}/10_route.csv", index=False)
    df.groupby(carrier).apply(agg).reset_index().to_csv(f"{outdir}/11_carrier.csv", index=False)

    # effects: distance & elapsed
    if m["distance_col"] in df.columns:
        df2 = df.copy()
        df2["dist_bin"] = pd.qcut(df2[m["distance_col"]], 5, duplicates="drop")
        df2.groupby("dist_bin").apply(agg).reset_index().to_csv(f"{outdir}/12_distance_bins.csv", index=False)

    if m["elapsed_col"] in df.columns:
        df2 = df.copy()
        df2["elap_bin"] = pd.qcut(df2[m["elapsed_col"]], 5, duplicates="drop")
        df2.groupby("elap_bin").apply(agg).reset_index().to_csv(f"{outdir}/13_elapsed_bins.csv", index=False)


def table_numeric_corr(df, m, outdir):
    dep_delay = m["dep_delay_col"]

    num_cols = df.select_dtypes(include=[np.number]).columns
    out = []
    for c in num_cols:
        if c == dep_delay:
            continue
        sub = df[[c, dep_delay]].dropna()
        if len(sub) == 0:
            corr = np.nan
        else:
            corr = np.corrcoef(sub[c], sub[dep_delay])[0, 1]
        out.append((c, corr, len(sub)))
    corr_df = pd.DataFrame(out, columns=["feature", "corr", "n"])
    corr_df.sort_values("corr", key=lambda x: np.abs(x), ascending=False, inplace=True)
    corr_df.to_csv(f"{outdir}/14_numeric_corr.csv", index=False)


def table_mutual_info_woe(df, m, outdir):
    dep_del15 = m["dep_del15_col"]

    cat_cols = [m["carrier_col"], m["origin_col"], m["dest_col"],
                m["route_col"], m["hour_col"], m["dow_col"], m["month_col"]]

    cat_cols = [c for c in cat_cols if c in df.columns]

    y = df[dep_del15].values

    # mutual information
    mi_out = []
    for col in cat_cols:
        codes = df[col].astype("category").cat.codes.values
        codes = codes + 1
        codes[codes < 0] = 0
        mi = mutual_info_classif(codes.reshape(-1, 1), y, discrete_features=True)[0]
        mi_out.append((col, mi))
    pd.DataFrame(mi_out, columns=["feature", "MI"]).to_csv(f"{outdir}/15_mutual_info.csv", index=False)

    # WOE
    eps = 0.5
    global_bad = y.sum()
    global_good = len(y) - global_bad
    res = []

    for col in cat_cols:
        g = df.groupby(col)[dep_del15]
        count = g.size()
        bad = g.sum()
        good = count - bad

        p_bad = (bad + eps) / (global_bad + 2 * eps)
        p_good = (good + eps) / (global_good + 2 * eps)
        woe = np.log(p_good / p_bad)

        odds_group = (bad + eps) / (good + eps)
        odds_global = (global_bad + eps) / (global_good + eps)
        odds_ratio = odds_group / odds_global

        tmp = pd.DataFrame({
            "feature": col,
            "category": count.index,
            "n": count.values,
            "delay_rate": bad.values / count.values,
            "WOE": woe.values,
            "odds_ratio": odds_ratio.values
        })
        res.append(tmp)

    if res:
        pd.concat(res).to_csv(f"{outdir}/16_woe.csv", index=False)


# ============================ VẼ BIỂU ĐỒ ============================

def save_plot(df, x, y, kind, title, outpath, rotation=0, topn=None):
    plt.figure(figsize=(10, 6))

    if topn: df = df.sort_values(by=y, ascending=False).head(topn)

    if kind == "bar":
        sns.barplot(data=df, x=x, y=y)
    elif kind == "line":
        sns.lineplot(data=df, x=x, y=y, marker="o")
    elif kind == "scatter":
        sns.scatterplot(data=df, x=x, y=y, s=12, alpha=0.4)
    else:
        raise ValueError("invalid chart type")

    plt.title(title)
    plt.xticks(rotation=rotation)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def generate_plots(df, m, outdir):
    plotdir = f"{outdir}/plots"
    os.makedirs(plotdir, exist_ok=True)

    dep_del15 = m["dep_del15_col"]

    # Hour
    if "hour_of_day" in df.columns:
        t = df.groupby("hour_of_day")[dep_del15].mean().reset_index()
        save_plot(t, "hour_of_day", dep_del15, "line",
                  "Delay >=15 theo giờ", f"{plotdir}/delay_by_hour.png")

    # DOW
    if "dow_std" in df.columns:
        t = df.groupby("dow_std")[dep_del15].mean().reset_index()
        save_plot(t, "dow_std", dep_del15, "line",
                  "Delay >=15 theo ngày trong tuần", f"{plotdir}/delay_by_dow.png")

    # Month
    if "month_std" in df.columns:
        t = df.groupby("month_std")[dep_del15].mean().reset_index()
        save_plot(t, "month_std", dep_del15, "line",
                  "Delay >=15 theo tháng", f"{plotdir}/delay_by_month.png")

    # Carrier
    t = df.groupby(m["carrier_col"])[dep_del15].mean().reset_index()
    save_plot(t, m["carrier_col"], dep_del15, "bar",
              "Delay theo hãng bay", f"{plotdir}/delay_by_carrier.png", rotation=45)

    # Origin
    t = df.groupby(m["origin_col"])[dep_del15].mean().reset_index()
    save_plot(t, m["origin_col"], dep_del15, "bar",
              "Delay theo Origin", f"{plotdir}/delay_by_origin.png", rotation=90)

    # Dest
    t = df.groupby(m["dest_col"])[dep_del15].mean().reset_index()
    save_plot(t, m["dest_col"], dep_del15, "bar",
              "Delay theo Dest", f"{plotdir}/delay_by_dest.png", rotation=90)

    # Route top 30
    route = m["route_col"]
    top_routes = df[route].value_counts().head(30).index
    t = df[df[route].isin(top_routes)].groupby(route)[dep_del15].mean().reset_index()
    save_plot(t, route, dep_del15, "bar",
              "Delay theo top 30 route", f"{plotdir}/delay_by_route.png", rotation=90)

    # Numeric correlation
    corrpath = f"{outdir}/14_numeric_corr.csv"
    if os.path.exists(corrpath):
        corr_df = pd.read_csv(corrpath).head(20)
        save_plot(corr_df, "feature", "corr", "bar",
                  "Top 20 tương quan numeric", f"{plotdir}/corr_numeric.png", rotation=90)

    # Scatter distance
    if "distance_std" in df.columns:
        s = df.sample(min(30000, len(df)))
        save_plot(s, "distance_std", m["dep_delay_col"], "scatter",
                  "Distance vs Delay", f"{plotdir}/scatter_distance.png")

    # Scatter elapsed
    if "elapsed_std" in df.columns:
        s = df.sample(min(30000, len(df)))
        save_plot(s, "elapsed_std", m["dep_delay_col"], "scatter",
                  "Elapsed time vs Delay", f"{plotdir}/scatter_elapsed.png")


# ============================ MAIN ============================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="eda_outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("📥 Đọc dữ liệu…")
    df = pd.read_csv(args.input)

    print("🔧 Chuẩn hóa cột…")
    m = prepare_common_columns(df)

    print("📊 Sinh bảng thống kê…")
    table_basic_info(df, m, args.output_dir)
    table_sanity_target(df, m, args.output_dir)
    table_patterns(df, m, args.output_dir)
    table_numeric_corr(df, m, args.output_dir)
    table_mutual_info_woe(df, m, args.output_dir)

    print("🎨 Vẽ biểu đồ PNG…")
    generate_plots(df, m, args.output_dir)

    print(f"✅ Hoàn thành! Mọi kết quả nằm trong thư mục: {args.output_dir}")


if __name__ == "__main__":
    main()
