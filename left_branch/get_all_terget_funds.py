import os
import pandas as pd

INPUT_DIR = "data/raw/wind_exports"
OUTPUT_EXCEL = "data/external/target_active_equity_funds_clean.xlsx"
OUTPUT_TXT = "data/external/fund_codes_for_seller.txt"

FUND_FILES = [
    "普通股票型基金.xlsx",
    "偏股混合型基金.xlsx",
    "灵活配置型基金.xlsx",
    "清算基金.xlsx",
    "已摘牌基金.xlsx",
    "已封转开基金.xlsx",
]

TARGET_L2_TYPES = ["普通股票型", "偏股混合型", "灵活配置型"]
TARGET_L1_TYPES = ["股票型", "混合型"]

os.makedirs(os.path.dirname(OUTPUT_EXCEL), exist_ok=True)

df_list = []
for fname in FUND_FILES:
    fpath = os.path.join(INPUT_DIR, fname)
    if not os.path.exists(fpath):
        continue
    df = pd.read_excel(fpath)
    df = df.dropna(subset=[df.columns[0]]).copy()
    df = df[~df[df.columns[0]].astype(str).str.contains("数据来源", na=False)]
    df["来源文件"] = fname
    df_list.append(df)

raw_all = pd.concat(df_list, ignore_index=True)

col_l2 = "投资类型\n[基金分类] 投资类型(二级分类)"
col_l1 = "投资类型\n[基金分类] 投资类型(一级分类)"

is_active_file = raw_all["来源文件"].isin(
    ["普通股票型基金.xlsx", "偏股混合型基金.xlsx", "灵活配置型基金.xlsx"]
)

s_l2 = raw_all[col_l2].fillna("").astype(str)
s_l1 = raw_all[col_l1].fillna("").astype(str)

match_l2 = s_l2.str.contains("|".join(TARGET_L2_TYPES), na=False)
match_l1_fallback = (s_l2 == "") & s_l1.str.contains("|".join(TARGET_L1_TYPES), na=False)
is_not_passive = ~raw_all["证券简称"].fillna("").astype(str).str.contains(
    "指数|ETF|LOF|债券|货币|定开债|纯债|联接|分级|进取|稳健|优先|劣后", case=False, na=False
)

filtered = raw_all[is_active_file | match_l2 | (match_l1_fallback & is_not_passive)].copy()

# 直接使用零缺失的 '基金初始代码' 提取 6 位主代码（自动合并 A/C/E 类与封转开前后代码）
filtered["master_code"] = (
    filtered["基金初始代码"]
    .astype(str)
    .str.split(".")
    .str[0]
    .str.strip()
)

filtered = filtered[filtered["master_code"].str.match(r"^\d{6}$")].copy()
# 剔除纯权证(580xxx)
filtered = filtered[~filtered["master_code"].str.startswith("580")]

# 优先保留证券代码本身就是 master_code 的主份额行，再按 master_code 去重
filtered["is_master_row"] = (
    filtered["证券代码"].astype(str).str.split(".").str[0].str.strip() == filtered["master_code"]
)
filtered = filtered.sort_values(by=["is_master_row", "master_code"], ascending=[False, True])
filtered = filtered.drop_duplicates(subset=["master_code"], keep="first")

print(f"=== 终极清洗完成 ===")
print(f"合并原始总行数: {len(raw_all)} -> 最终唯一主代码数量: {len(filtered)} 只")
print("\n各来源文件保留数量统计：")
print(filtered["来源文件"].value_counts())

filtered.drop(columns=["is_master_row"]).to_excel(OUTPUT_EXCEL, index=False)
filtered["master_code"].to_csv(OUTPUT_TXT, index=False, header=False)
print(f"\n已保存最终留底表: {OUTPUT_EXCEL}")
print(f"已更新卖家报价清单: {OUTPUT_TXT}")

import os
import pandas as pd

INPUT_DIR = "data/raw/wind_exports"
FUND_FILES = [
    "普通股票型基金.xlsx",
    "偏股混合型基金.xlsx",
    "灵活配置型基金.xlsx",
    "清算基金.xlsx",
    "已摘牌基金.xlsx",
    "已封转开基金.xlsx",
]

for fname in FUND_FILES:
    fpath = os.path.join(INPUT_DIR, fname)
    if not os.path.exists(fpath):
        continue
    df = pd.read_excel(fpath)
    df = df.dropna(subset=[df.columns[0]]).copy()
    df = df[~df[df.columns[0]].astype(str).str.contains("数据来源", na=False)]
    
    print(f"\n{'='*20} {fname} (共 {len(df)} 行) {'='*20}")
    print("--- 前 3 行预览 ---")
    print(df.head(3).to_string())
    print("\n--- 各列缺失值 (NaN) 数量 ---")
    print(df.isna().sum()[df.isna().sum() > 0])
