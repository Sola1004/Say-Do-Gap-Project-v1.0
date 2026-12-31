import pandas as pd

FILE_PATH = "data/external/2019-2026基金-第一季度-中期报告-第三季度-年度报告.xlsx"
df = pd.read_excel(FILE_PATH, dtype={"fund_code": str})

print(f"原始总行数: {len(df)}")

# 1. 剔除完全重复的报告（同一只基金 + 同一年份 + 同一种报告类型）
df_dedup = df.drop_duplicates(subset=["fund_code", "report_year", "report_type_name"], keep="first").copy()
print(f"去重后真实独立报告数: {len(df_dedup)} (共剔除 {len(df) - len(df_dedup)} 条重复记录！)")

# 2. 按年份和报告类型交叉统计
print("\n=== 按年份 × 报告类型真实分布 ===")
print(pd.crosstab(df_dedup["report_year"], df_dedup["report_type_name"], margins=True))

# 3. 导出一个干净无重复的采集清单（可再按需过滤年份后发回给卖家）
df_dedup.to_excel("data/external/cleaned_report_list_for_seller.xlsx", index=False)


# (.venv) solaartemis@192 Say-Do-Gap-Project-V1.0 % .venv/bin/python -c '
# import os, requests, pandas as pd
# df = pd.read_excel("data/external/2019-2026基金-第一季度-中期报告-第三季度-年度报告.xlsx", dtype=str)
# df = df.loc[:, ~df.columns.duplicated()]
# df = df[df["report_year"] == "2026"].drop_duplicates(subset=["fund_code", "report_year", "report_type_name"])
# rmap = {"FB010010":"FY","FB020010":"H1","FB030010":"Q1","FB030030":"Q3"}
# for _, r in df.iterrows():
#     tag = rmap.get(r.report_code, "UNK")
#     p = f"data/raw/wind_pdfs/2026/{str(r.fund_code).zfill(6)}_2026{tag}_{r.ext_id}.pdf"
#     if not (os.path.exists(p) and os.path.getsize(p) > 1024):
#         resp = requests.get(r.link_url, headers={"User-Agent":"Mozilla/5.0"}, timeout=10)
#         print(r.fund_code, r.title, "| 状态码:", resp.status_code, "| 字节:", len(resp.content))
# '

# 000993 华宝稳健回报灵活配置混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 001324 华宝新价值灵活配置混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 004335 华宝新飞跃灵活配置混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 006227 华宝科技先锋混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 009989 华宝研究精选混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 010114 华宝新兴成长混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 010335 华宝竞争优势混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 012262 华宝可持续发展主题混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 017142 华宝远见回报混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 240002 华宝宝康灵活配置证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 240008 华宝收益增长混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0
# 240017 华宝新兴产业混合型证券投资基金2026年中期报告 | 状态码: 200 | 字节: 0