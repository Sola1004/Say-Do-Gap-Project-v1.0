import os
import pandas as pd
import numpy as np

RAW_WIND_DIR = "data/raw/wind_exports"
OUT_DIR = "data/processed/wind_clean"
os.makedirs(OUT_DIR, exist_ok=True)


def clean_stock_industry_map():
    print("=" * 65)
    print("1️⃣ 清洗全市场 A 股（含已摘牌退市股）行业映射总表")
    print("=" * 65)

    dfs = []
    for fname, status in [("全部A股票行业分类.xlsx", "存续"), ("已摘牌股票行业分类.xlsx", "已摘牌")]:
        fp = os.path.join(RAW_WIND_DIR, fname)
        df = pd.read_excel(fp, engine="calamine")
        df = df.dropna(subset=[df.columns[0]]).copy()
        df = df[~df[df.columns[0]].astype(str).str.contains("数据来源", na=False)]
        df["stock_status"] = status
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)

    # 标准化列名
    rename_map = {}
    for c in df_all.columns:
        if "申万行业名称(2021)" in c:
            rename_map[c] = "sw2021_l1"
        elif "申万行业代码(2021)" in c:
            rename_map[c] = "sw2021_l1_code"
        elif "中信行业名称" in c:
            rename_map[c] = "citic_l1"
        elif "中信行业代码" in c:
            rename_map[c] = "citic_l1_code"
        elif "证监会行业名称" in c:
            rename_map[c] = "csrc_l1"
        elif "证监会行业代码" in c:
            rename_map[c] = "csrc_l1_code"

    df_all = df_all.rename(columns=rename_map)
    df_all["stock_code"] = df_all["证券代码"].astype(str).str.split(".").str[0].str.strip().str.zfill(6)
    df_all = df_all[df_all["stock_code"].str.match(r"^\d{6}$")].drop_duplicates(subset=["stock_code"], keep="first")

    keep_cols = [
        "stock_code", "证券代码", "证券简称", "stock_status", "上市日期", "摘牌日期",
        "sw2021_l1", "sw2021_l1_code", "citic_l1", "citic_l1_code", "csrc_l1", "csrc_l1_code"
    ]
    df_clean = df_all[[c for c in keep_cols if c in df_all.columns]].copy()

    sw_uniq = sorted(df_clean["sw2021_l1"].dropna().unique())
    citic_uniq = sorted(df_clean["citic_l1"].dropna().unique())
    print(f"✅ 股票映射总表完成：共 {len(df_clean):,} 只股票")
    print(f"📌 申万2021一级行业 ({len(sw_uniq)} 个): {sw_uniq}")
    print(f"📌 中信一级行业 ({len(citic_uniq)} 个): {citic_uniq}")

    out_fp = os.path.join(OUT_DIR, "stock_industry_map_all.csv")
    df_clean.to_csv(out_fp, index=False, encoding="utf-8-sig")
    return set(sw_uniq), set(citic_uniq)


def clean_industry_index_wide(filename: str, suffix_tag: str, out_name: str, expected_industries: set):
    print("\n" + "=" * 65)
    print(f"2️⃣ 清洗行业月度指标宽表 -> 长表: {filename}")
    print("=" * 65)

    fp = os.path.join(RAW_WIND_DIR, filename)
    raw = pd.read_excel(fp, engine="calamine")

    # 第 0 行是行业名称列表，第 1 行起是月度日期与数据
    ind_row = raw.iloc[0]
    data_df = raw.iloc[1:].copy()
    data_df = data_df.dropna(subset=[raw.columns[0]])
    data_df = data_df[~data_df[raw.columns[0]].astype(str).str.contains("数据来源", na=False)]

    dates = pd.to_datetime(data_df[raw.columns[0]], errors="coerce")
    valid_mask = dates.notna()
    data_df = data_df[valid_mask].copy()
    dates = dates[valid_mask]

    # 按列位置解析三大指标块（每块 31 个申万或 30 个中信行业）
    n_ind = len(expected_industries)
    # 兼容中信表里多出的“综合金融(中信)”（如果个股表没有综合金融则自动识别列宽）
    total_data_cols = raw.shape[1] - 1
    block_size = total_data_cols // 3

    records = []
    for i in range(block_size):
        raw_ind_name = str(ind_row.iloc[1 + i]).replace(suffix_tag, "").strip()
        ret_series = pd.to_numeric(data_df.iloc[:, 1 + i], errors="coerce") / 100.0  # 百分比转小数
        amt_series = pd.to_numeric(data_df.iloc[:, 1 + block_size + i], errors="coerce")
        turn_series = pd.to_numeric(data_df.iloc[:, 1 + 2 * block_size + i], errors="coerce") / 100.0

        tmp = pd.DataFrame({
            "trade_date": dates.dt.strftime("%Y-%m-%d"),
            "year_month": dates.dt.strftime("%Y-%m"),
            "industry_name": raw_ind_name,
            "ind_ret_m": ret_series.values,
            "ind_amount_m": amt_series.values,
            "ind_turnover_m": turn_series.values,
        })
        records.append(tmp)

    long_df = pd.concat(records, ignore_index=True)
    idx_inds = set(long_df["industry_name"].unique())
    diff = expected_industries - idx_inds
    print(f"✅ 转换为标准长表完成：共 {len(long_df):,} 行 | 覆盖 {len(idx_inds)} 个行业")
    print(f"🔍 个股映射表与指数表行业名称核对差异: {diff if diff else '完全一致（0 差异）！'}")

    out_fp = os.path.join(OUT_DIR, out_name)
    long_df.to_csv(out_fp, index=False, encoding="utf-8-sig")


def clean_benchmark_and_macro():
    print("\n" + "=" * 65)
    print("3️⃣ 清洗市场基准指数与宏观利率/PMI 控制变量")
    print("=" * 65)

    # 3.1 市场基准指数（沪深300、中证偏股、中证800）
    fp_bench = os.path.join(RAW_WIND_DIR, "宏观指数收益率-沪深300-偏股指数-800.xlsx")
    df_b = pd.read_excel(fp_bench, engine="calamine")
    df_b = df_b.dropna(subset=[df_b.columns[0], df_b.columns[1]]).copy()
    df_b = df_b[~df_b[df_b.columns[0]].astype(str).str.contains("数据来源", na=False)]
    df_b.columns = ["index_name", "trade_date", "mkt_ret_m", "mkt_turnover_m", "mkt_amount_m", "mkt_vol_m"]
    df_b["trade_date"] = pd.to_datetime(df_b["trade_date"]).dt.strftime("%Y-%m-%d")
    df_b["year_month"] = df_b["trade_date"].str[:7]
    df_b["mkt_ret_m"] = pd.to_numeric(df_b["mkt_ret_m"], errors="coerce") / 100.0
    df_b["mkt_turnover_m"] = pd.to_numeric(df_b["mkt_turnover_m"], errors="coerce") / 100.0

    out_b = os.path.join(OUT_DIR, "market_benchmark_monthly.csv")
    df_b.to_csv(out_b, index=False, encoding="utf-8-sig")
    print(f"✅ 市场基准指数清洗完成: {df_b['index_name'].unique().tolist()} -> {out_b}")

    # 3.2 宏观利率与 PMI（跳过前两行单位与区间元数据，按月末重采样对齐）
    fp_macro = os.path.join(RAW_WIND_DIR, "中债国债到期收益率10年-SHIBOR-PMI.csv")
    df_m = pd.read_csv(fp_macro, encoding="gbk", skiprows=[1, 2])
    df_m.columns = ["date", "treasury_10y", "shibor_3m", "pmi"]
    df_m["date"] = pd.to_datetime(df_m["date"], errors="coerce")
    df_m = df_m.dropna(subset=["date"]).sort_values("date").set_index("date")

    for c in ["treasury_10y", "shibor_3m", "pmi"]:
        df_m[c] = pd.to_numeric(df_m[c], errors="coerce")

    # 利率转为小数，按月末重采样取当月最后一个有效交易日数值
    df_m["treasury_10y"] = df_m["treasury_10y"] / 100.0
    df_m["shibor_3m"] = df_m["shibor_3m"] / 100.0
    df_m_monthly = df_m.resample("ME").last().reset_index()
    df_m_monthly["year_month"] = df_m_monthly["date"].dt.strftime("%Y-%m")
    df_m_monthly = df_m_monthly[df_m_monthly["year_month"] >= "2014-12"].copy()

    out_m = os.path.join(OUT_DIR, "macro_controls_monthly.csv")
    df_m_monthly.to_csv(out_m, index=False, encoding="utf-8-sig")
    print(f"✅ 宏观利率与 PMI 月度表清洗完成 ({len(df_m_monthly)} 个月) -> {out_m}")


if __name__ == "__main__":
    sw_set, citic_set = clean_stock_industry_map()
    clean_industry_index_wide("申万一级行业指数 月收益率 成交额 换手率.xlsx", "(申万)", "sw2021_industry_monthly.csv", sw_set)
    clean_industry_index_wide("中信一级行业指数 月收益率 成交额 换手率.xlsx", "(中信)", "citic_industry_monthly.csv", citic_set)
    clean_benchmark_and_macro()
    print("\n🎉 全部 Wind 外部结构化数据清洗完毕！")
