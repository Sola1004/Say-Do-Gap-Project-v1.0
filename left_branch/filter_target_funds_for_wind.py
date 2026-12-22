import glob
import os
import pandas as pd

BASE_RAW_DIR = "data/raw/quantitative_market"
OUT_EXCEL_PATH = "data/processed/target_funds/target_active_equity_funds_wind.xlsx"
OUT_TXT_PATH = "data/processed/target_funds/target_active_equity_funds_wind.txt"

def read_all_csvs(folder_path: str, usecols: list[str] | None = None) -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    dfs = []
    for fp in csv_files:
        for enc in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
            try:
                dfs.append(pd.read_csv(fp, usecols=usecols, encoding=enc, low_memory=False))
                break
            except Exception:
                continue
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def clean_code(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )

def build_wind_target_fund_list(
    min_avg_tna_million: float = 100.0,  # 剔除平均规模小于 1 亿元（100 百万）的迷你基金，设为 0 则不限规模
    start_year: int = 2016,
):
    print("⏳ 正在从 CSMAR 底表筛选全市场主动权益类公募基金清单...")

    # 1. 读取基金主体信息表
    main_dir = os.path.join(BASE_RAW_DIR, "基金主体信息表154404889")
    df_main = read_all_csvs(
        main_dir,
        usecols=[
            "MasterFundCode", "FullName", "InceptionDate", "Category",
            "IsActiveOrPassive", "IsIndexFund", "IsETF", "IsQDII", "InvestmentStyle"
        ],
    )
    df_main = df_main.dropna(subset=["MasterFundCode"]).copy()
    df_main["MasterFundCode"] = clean_code(df_main["MasterFundCode"])
    df_main = df_main.drop_duplicates(subset=["MasterFundCode"])

    # 强制转为数值型，解决带引号 CSV 读成字符串导致比较失败的问题
    for col in ["IsActiveOrPassive", "IsIndexFund", "IsETF", "IsQDII"]:
        df_main[col] = pd.to_numeric(df_main[col], errors="coerce")

    df_main["Category"] = df_main["Category"].astype(str).str.strip()

    # 学术标准主动权益基金过滤条件
    cond_cat = df_main["Category"].isin(["股票型基金", "混合型基金"])
    cond_active = (df_main["IsActiveOrPassive"] == 1) | (df_main["IsActiveOrPassive"].isna())
    cond_not_index = (df_main["IsIndexFund"] != 1)
    cond_not_etf = (df_main["IsETF"] != 1)
    cond_not_qdii = (df_main["IsQDII"] != 1)
    exclude_kw = "债券|偏债|保本|指数|ETF|联接|货币|FOF|养老|同业存单"
    cond_name = ~df_main["FullName"].astype(str).str.contains(exclude_kw, regex=True, na=False)

    df_active = df_main[cond_cat & cond_active & cond_not_index & cond_not_etf & cond_not_qdii & cond_name].copy()
    print(f"   1. 主体信息表初步筛选出主动偏股型基金: {len(df_active):,} 只")

    # 2. 联动本地已有的行业持仓底表，确保筛出的基金在本地 Do 端面板中真实存在持仓记录
    clean_holdings_csv = "data/processed/clean_all_fund_holdings.csv"
    if os.path.exists(clean_holdings_csv):
        df_hold = pd.read_csv(clean_holdings_csv, usecols=["MasterFundCode", "EndDate"], dtype={"MasterFundCode": str})
        df_hold["MasterFundCode"] = clean_code(df_hold["MasterFundCode"])
        df_hold = df_hold[df_hold["EndDate"] >= f"{start_year}-01-01"]
        valid_hold_codes = set(df_hold["MasterFundCode"].unique())
        df_active = df_active[df_active["MasterFundCode"].isin(valid_hold_codes)].copy()
        print(f"   2. 与本地持仓面板交叉对齐后保留: {len(df_active):,} 只")

    # 3. 联动财务指标表计算样本期内平均基金资产净值（TotalTNA），剔除迷你壳基金
    fin_dir = os.path.join(BASE_RAW_DIR, "基金财务指标表154120377")
    df_fin = read_all_csvs(fin_dir, usecols=["MasterFundCode", "EndDate", "TotalTNA"])
    if not df_fin.empty:
        df_fin = df_fin.dropna(subset=["MasterFundCode", "TotalTNA"]).copy()
        df_fin["MasterFundCode"] = clean_code(df_fin["MasterFundCode"])
        df_fin = df_fin[df_fin["EndDate"] >= f"{start_year}-01-01"]
        df_fin["TotalTNA"] = pd.to_numeric(df_fin["TotalTNA"], errors="coerce")
        avg_tna = (
            df_fin.groupby("MasterFundCode", as_index=False)["TotalTNA"]
            .mean()
            .rename(columns={"TotalTNA": "Avg_TNA_Yuan"})
        )
        avg_tna["Avg_TNA_Million"] = (avg_tna["Avg_TNA_Yuan"] / 1e6).round(2)
        df_active = df_active.merge(avg_tna[["MasterFundCode", "Avg_TNA_Million"]], on="MasterFundCode", how="left")

        if min_avg_tna_million > 0:
            df_active = df_active[df_active["Avg_TNA_Million"] >= min_avg_tna_million].copy()
            print(f"   3. 剔除平均规模小于 {min_avg_tna_million} 百万元的迷你基金后剩余: {len(df_active):,} 只")

    # 4. 生成 Wind 终端标准代码列（如 000001.OF）并导出
    df_active = df_active.sort_values("MasterFundCode").reset_index(drop=True)
    df_active.insert(0, "Wind_Code", df_active["MasterFundCode"] + ".OF")

    output_cols = [
        "Wind_Code", "MasterFundCode", "FullName", "Category",
        "InvestmentStyle", "InceptionDate", "Avg_TNA_Million"
    ]
    output_cols = [c for c in output_cols if c in df_active.columns]
    df_out = df_active[output_cols]
    # 清除 CSMAR 文本中可能夹带的不可见控制字符（如 \x1e），防止 openpyxl 报错
    df_out = df_out.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", regex=True)

    os.makedirs(os.path.dirname(OUT_EXCEL_PATH), exist_ok=True)
    df_out.to_excel(OUT_EXCEL_PATH, index=False)

    with open(OUT_TXT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(df_out["Wind_Code"].tolist()))

    print("\n🎉 全市场主动权益基金目标清单生成完毕！")
    print(f"   - Excel 详细清单（发给代下载或留档） -> {OUT_EXCEL_PATH} (共 {len(df_out):,} 只)")
    print(f"   - TXT 纯代码表（直接粘贴进 Wind 导入框）-> {OUT_TXT_PATH}")
    print("\n--- 前 10 只基金预览 ---")
    print(df_out.head(10).to_string(index=False))

if __name__ == "__main__":
    build_wind_target_fund_list(
        min_avg_tna_million=100.0,  # 100 百万元 = 1 亿元门槛；如果想包含所有主动权益基金可改为 0
        start_year=2015,
    )
