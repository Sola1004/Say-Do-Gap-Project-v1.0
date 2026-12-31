import os
import glob
import pandas as pd
import numpy as np

# ================= 1. 路径配置 =================
STOCK_HOLDING_DIRS = [
    "data/raw/quantitative_market/股票投资明细表153859298",
    "data/raw/quantitative_market/股票投资明细表154204622",
]
STOCK_IND_MAP_CSV = "data/processed/wind_clean/stock_industry_map_all.csv"
SW_MONTHLY_CSV = "data/processed/wind_clean/sw2021_industry_monthly.csv"
ACTIVE_EQUITY_UNIVERSE_XLSX = "data/external/target_active_equity_funds_clean.xlsx"

OUT_DO_DIR = "data/intermediate/do_factors_3d"
os.makedirs(OUT_DO_DIR, exist_ok=True)
OUT_DO_CSV = os.path.join(OUT_DO_DIR, "factor_do_turnover_3d.csv")

MIN_END_DATE = "2019-01-01"
MAX_END_DATE = "2026-06-30"
# ===============================================

def load_active_equity_universe() -> set[str]:
    """加载全市场主动权益基金全集主代码（用于剔除被动指数、债券型等非目标基金）"""
    if not os.path.exists(ACTIVE_EQUITY_UNIVERSE_XLSX):
        return set()
    df = pd.read_excel(ACTIVE_EQUITY_UNIVERSE_XLSX, dtype=str)
    codes = df["master_code"].dropna().astype(str).str.strip().str.zfill(6).unique()
    print(f"🎯 加载全市场主动权益基金全集: {len(codes):,} 只")
    return set(codes)

def compute_quarterly_industry_returns(sw_monthly_csv: str) -> pd.DataFrame:
    """将申万31个一级行业月度收益率复利合成为标准季度末 (03-31/06-30/09-30/12-31) 季度收益率"""
    df_m = pd.read_csv(sw_monthly_csv)
    df_m["dt"] = pd.to_datetime(df_m["trade_date"])
    df_m["year"] = df_m["dt"].dt.year
    df_m["quarter"] = df_m["dt"].dt.quarter

    q_end_map = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
    df_m["EndDate"] = df_m["year"].astype(str) + "-" + df_m["quarter"].map(q_end_map)

    df_q = (
        df_m.groupby(["industry_name", "EndDate"], as_index=False)["ind_ret_m"]
        .apply(lambda s: (1.0 + s.fillna(0.0)).prod() - 1.0)
        .rename(columns={"ind_ret_m": "ind_ret_q"})
    )
    print(f"📈 申万一级行业季度收益率合成完成: {len(df_q):,} 条行业-季度记录")
    return df_q

def main():
    print("=" * 65)
    print("🚀 启动个股持仓汇总申万31一级行业引擎（含被动市值漂移剥离）")
    print("=" * 65)

    active_universe = load_active_equity_universe()

    df_map = pd.read_csv(STOCK_IND_MAP_CSV, dtype={"stock_code": str})
    df_map["stock_code"] = df_map["stock_code"].str.strip().str.zfill(6)
    stock_to_sw = df_map.dropna(subset=["sw2021_l1"]).set_index("stock_code")["sw2021_l1"].to_dict()
    all_sw_industries = sorted(df_map["sw2021_l1"].dropna().unique())
    print(f"🗺️ 加载股票行业映射字典: {len(stock_to_sw):,} 只股票 -> {len(all_sw_industries)} 个申万一级行业")

    holding_chunks = []
    for folder in STOCK_HOLDING_DIRS:
        if not os.path.exists(folder):
            print(f"⚠️ 目录不存在，跳过: {folder}")
            continue
        for fp in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            df = pd.read_csv(
                fp,
                usecols=["MasterFundCode", "ReportTypeID", "EndDate", "Symbol", "MarketValue"],
                dtype={"MasterFundCode": str, "Symbol": str, "EndDate": str},
            )
            df["EndDate"] = df["EndDate"].str.strip().str[:10]
            df = df[(df["EndDate"] >= MIN_END_DATE) & (df["EndDate"] <= MAX_END_DATE)].copy()
            df = df[df["EndDate"].str[5:].isin(["03-31", "06-30", "09-30", "12-31"])].copy()

            df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)
            if active_universe:
                df = df[df["MasterFundCode"].isin(active_universe)].copy()

            df["stock_code"] = df["Symbol"].str.strip().str.zfill(6)
            df["MarketValue"] = pd.to_numeric(df["MarketValue"], errors="coerce").fillna(0.0)
            df = df[df["MarketValue"] > 0].copy()

            df["IndustryName"] = df["stock_code"].map(stock_to_sw)
            df = df.dropna(subset=["IndustryName"]).copy()

            df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce").fillna(0)
            holding_chunks.append(df)

    raw_holdings = pd.concat(holding_chunks, ignore_index=True)

    # 同一基金同一截止日优先保留全持仓报告（5中报/6年报 > 1一季/3三季），防止重复累加
    max_rtype = raw_holdings.groupby(["MasterFundCode", "EndDate"])["ReportTypeID"].transform("max")
    raw_holdings = raw_holdings[raw_holdings["ReportTypeID"] == max_rtype].copy()

    raw_holdings = raw_holdings.drop_duplicates(
        subset=["MasterFundCode", "EndDate", "stock_code"], keep="first"
    )
    print(f"📊 有效主动权益基金 A 股持仓明细加载完成: {len(raw_holdings):,} 条个股持仓记录")

    ind_agg = (
        raw_holdings.groupby(["MasterFundCode", "EndDate", "IndustryName"], as_index=False)["MarketValue"]
        .sum()
        .rename(columns={"MarketValue": "ind_mv"})
    )
    total_mv = ind_agg.groupby(["MasterFundCode", "EndDate"])["ind_mv"].transform("sum")
    ind_agg["ind_weight"] = np.where(total_mv > 0, ind_agg["ind_mv"] / total_mv, 0.0)

    fund_periods = ind_agg[["MasterFundCode", "EndDate"]].drop_duplicates().sort_values(["MasterFundCode", "EndDate"])
    grid = fund_periods.merge(pd.DataFrame({"IndustryName": all_sw_industries}), how="cross")

    panel_3d = grid.merge(
        ind_agg[["MasterFundCode", "EndDate", "IndustryName", "ind_weight"]],
        on=["MasterFundCode", "EndDate", "IndustryName"],
        how="left",
    )
    panel_3d["ind_weight"] = panel_3d["ind_weight"].fillna(0.0)

    df_ind_ret = compute_quarterly_industry_returns(SW_MONTHLY_CSV)
    panel_3d = panel_3d.merge(
        df_ind_ret, left_on=["IndustryName", "EndDate"], right_on=["industry_name", "EndDate"], how="left"
    ).drop(columns=["industry_name"])
    panel_3d["ind_ret_q"] = panel_3d["ind_ret_q"].fillna(0.0)

    panel_3d = panel_3d.sort_values(["MasterFundCode", "IndustryName", "EndDate"]).reset_index(drop=True)
    panel_3d["prev_ind_weight"] = panel_3d.groupby(["MasterFundCode", "IndustryName"])["ind_weight"].shift(1)

    panel_3d["dt"] = pd.to_datetime(panel_3d["EndDate"])
    panel_3d["prev_dt"] = panel_3d.groupby(["MasterFundCode", "IndustryName"])["dt"].shift(1)
    days_gap = (panel_3d["dt"] - panel_3d["prev_dt"]).dt.days
    valid_lag = (days_gap >= 80) & (days_gap <= 105)

    panel_3d["raw_weight_change"] = np.where(
        valid_lag, panel_3d["ind_weight"] - panel_3d["prev_ind_weight"], np.nan
    )

    panel_3d["gross_val"] = panel_3d["prev_ind_weight"] * (1.0 + panel_3d["ind_ret_q"])
    port_gross_sum = panel_3d.groupby(["MasterFundCode", "EndDate"])["gross_val"].transform("sum")
    panel_3d["passive_weight"] = np.where(port_gross_sum > 0, panel_3d["gross_val"] / port_gross_sum, 0.0)

    panel_3d["active_weight_change"] = np.where(
        valid_lag, panel_3d["ind_weight"] - panel_3d["passive_weight"], np.nan
    )

    panel_3d = panel_3d.drop(columns=["dt", "prev_dt", "gross_val", "passive_weight"])
    panel_3d.to_csv(OUT_DO_CSV, index=False, encoding="utf-8-sig")

    print(f"\n🎉 个股持仓汇总申万31一级行业 Do 端 3D 主动调仓因子计算完成！")
    print(f"   输出文件: {OUT_DO_CSV}")
    print(f"   覆盖基金数: {panel_3d['MasterFundCode'].nunique():,} 只 | 总行数: {len(panel_3d):,} 行")
    print("   前 5 行样本预览:")
    print(panel_3d.dropna(subset=["active_weight_change"]).head(5).to_string())

if __name__ == "__main__":
    main()
