import glob
import os
import pandas as pd

# 仅读取核心业务列，大幅降低内存占用，6个文件合并秒级完成
CORE_COLS = [
    "MasterFundCode",
    "EndDate",
    "ReportTypeID",
    "IndustryCode",
    "IndustryName",
    "FairValue",
    "FairValueToNAV",
]

def load_and_clean_single_csv(
    file_path: str,
    target_funds: list | None = None,
    min_end_date: str = "2020-01-01",
    valid_report_types: list | None = None,
) -> pd.DataFrame:
  """单文件流式清洗：只读必要列、强转类型、剔除合计行与过早历史数据"""
  try:
    base_dtype = {
        "MasterFundCode": str,
        "ReportTypeID": str,
        "EndDate": str,
        "IndustryCode": str,
        "IndustryName": str,
    }

    # 动态检测表头，兼容不同分表列顺序
    header_cols = pd.read_csv(file_path, nrows=0).columns.tolist()
    cols_to_read = [c for c in CORE_COLS if c in header_cols]

    df = pd.read_csv(
        file_path,
        usecols=cols_to_read,
        dtype=base_dtype,
        on_bad_lines="skip",
    )

    # 1. 基础格式清洗
    df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)
    df["EndDate"] = df["EndDate"].str.strip()
    df["ReportTypeID"] = df["ReportTypeID"].str.strip()

    # 2. 剔除系统自带的“合计”行
    df = df[df["IndustryName"] != "合计"]

    # 3. 时间窗口过滤（避免拉取过早的历史数据）
    if min_end_date:
      df = df[df["EndDate"] >= min_end_date]

    # 4. 报告类型过滤（常规季报/半年报/年报：1~6）
    if valid_report_types:
      types_str = [str(x).strip() for x in valid_report_types]
      df = df[df["ReportTypeID"].isin(types_str)]

    # 5. 若指定了特定基金列表则过滤；若为 None 则保留全市场样本
    if target_funds:
      funds_str = [str(x).strip().zfill(6) for x in target_funds]
      df = df[df["MasterFundCode"].isin(funds_str)]

    return df

  except Exception as e:
    print(f"  ❌ 读取文件 [{os.path.basename(file_path)}] 失败: {e}，已跳过。")
    return pd.DataFrame()

def merge_and_clean_holdings(
    input_folder: str,
    output_folder: str = "data/processed",
    output_filename: str = "clean_all_fund_holdings.csv",
    target_funds: list | None = None,
    min_end_date: str = "2020-01-01",
    valid_report_types: list | None = None,
) -> pd.DataFrame:
  """【v2.0 全样本合并引擎】扫描并合并 CSMAR 分卷 CSV，输出干净的持仓底表"""
  if valid_report_types is None:
    valid_report_types = ["1", "2", "3", "4", "5", "6"]

  os.makedirs(output_folder, exist_ok=True)
  csv_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))

  if not csv_files:
    print(f"⚠️ 路径 {input_folder} 下未找到 CSV 文件！")
    return pd.DataFrame()

  mode_label = (
      f"指定 {len(target_funds)} 只基金" if target_funds else "全市场全样本"
  )
  print(f"🚀 发现 {len(csv_files)} 个持仓分卷，启动 [{mode_label}] 合并清洗...")

  df_list = []
  for fp in csv_files:
    fname = os.path.basename(fp)
    sub_df = load_and_clean_single_csv(
        file_path=fp,
        target_funds=target_funds,
        min_end_date=min_end_date,
        valid_report_types=valid_report_types,
    )
    if not sub_df.empty:
      df_list.append(sub_df)
      print(f"  ✅ [{fname}] 提取 {len(sub_df):,} 条有效持仓记录")
    else:
      print(f"  ⚪ [{fname}] 无符合条件记录")

  if not df_list:
    print("❌ 未提取到任何有效数据。")
    return pd.DataFrame()

  final_df = pd.concat(df_list, ignore_index=True)

  # 强转数值列并去除完全重复的脏行
  final_df["FairValue"] = pd.to_numeric(
      final_df["FairValue"], errors="coerce"
  ).fillna(0.0)
  final_df["FairValueToNAV"] = pd.to_numeric(
      final_df["FairValueToNAV"], errors="coerce"
  ).fillna(0.0)
  final_df = final_df.drop_duplicates(
      subset=["MasterFundCode", "EndDate", "ReportTypeID", "IndustryName"]
  ).reset_index(drop=True)

  out_path = os.path.join(output_folder, output_filename)
  final_df.to_csv(out_path, index=False, encoding="utf-8-sig")
  print(
      f"\n🎉 合并完成！共沉淀 {len(final_df):,} 条干净行业持仓记录（覆盖"
      f" {final_df['MasterFundCode'].nunique()} 只基金）。"
  )
  print(f"💾 已保存至: {out_path}")

  return final_df

if __name__ == "__main__":
  # 示例：直接全量合并（传入 target_funds=None）
  merge_and_clean_holdings(
      input_folder="data/raw/quantitative_market/按行业分类的股票投资组合文件154250256",
      output_folder="data/processed",
      output_filename="clean_all_fund_holdings.csv",
      target_funds=None,
      min_end_date="2025-01-01",  # 可按你实际文本覆盖的最早年份调整
  )
