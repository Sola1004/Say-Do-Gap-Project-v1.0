import glob
import json
import os
import numpy as np
import pandas as pd


class SayPanelBuilder:
  """v2.0 右侧文本信号 4D 中间表构建器（放置于 right_branch/say_panel_builder.py）：

  1. 向量化读取 alignment_details 下的 oper_*.json 与 view_*.json。
  2. 保留 4 维主键 [MasterFundCode, EndDate, ReportTypeID, Industry]：
     - ReportTypeID 严格对齐数据库编码：1=一季报, 2=二季报, 3=三季报, 4=四季报, 5=半年报, 6=年报, 7=其他。
     - 同一份报告的 oper（运作分析）与 view（未来展望）在此合并，但绝不提前混合不同报告期（如 Q2 与 HY）。
  3. 输出两张 4D 原子因子表（保留 NaN），供下游时间对齐模块匹配真实公告日（DeclareDate）并做 decay 降维至 3D。
  """

  # 报告类型字符串 -> 数据库 ReportTypeID 编码
  REPORT_TYPE_MAP = {
      "Q1": 1,
      "Q2": 2,
      "Q3": 3,
      "Q4": 4,
      "HY": 5,
      "FY": 6,
      "OTHER": 7,
  }

  def __init__(self, details_json_dir: str = "data/intermediate/alignment_details"):
    self.details_json_dir = details_json_dir

  def load_raw_jsons(self) -> pd.DataFrame:
    """向量化扫描并展平所有 v2.0 规范的 oper_*.json 和 view_*.json 文件"""
    pattern = os.path.join(self.details_json_dir, "*.json")
    all_files = sorted(glob.glob(pattern))

    records = []
    for fp in all_files:
      fname = os.path.basename(fp)
      if not (fname.startswith("oper_") or fname.startswith("view_")):
        continue

      try:
        with open(fp, "r", encoding="utf-8") as f:
          data = json.load(f)
      except Exception as e:
        print(f"⚠️ 读取 JSON 失败 [{fname}]: {e}")
        continue

      say_json = data.get("right_say_json", {})
      weights = say_json.get("industry_sentiment_weights", [])

      records.append({
          "source_branch": data.get("source_branch", ""),
          "MasterFundCode": str(data.get("fund_code", "")).zfill(6),
          "EndDate": data.get("end_date", ""),
          "report_type": data.get("report_type", ""),
          "macro_sentiment_score": say_json.get("macro_sentiment_score", np.nan),
          "confidence_score": say_json.get("confidence_score", np.nan),
          "weights": weights if isinstance(weights, list) else [],
      })

    if not records:
      print(f"⚠️ 目录 [{self.details_json_dir}] 下未找到有效的 oper_*.json 或 view_*.json 文件。")
      return pd.DataFrame()

    df_meta = pd.DataFrame(records)
    df_meta["ReportTypeID"] = df_meta["report_type"].map(self.REPORT_TYPE_MAP).fillna(7).astype(int)

    # 向量化 explode 展开行业数组，丢弃空数组行
    df_exploded = df_meta.explode("weights").dropna(subset=["weights"]).reset_index(drop=True)

    if df_exploded.empty:
      print("⚠️ 已扫描全部 JSON，但有效行业观点列表均为空。")
      return pd.DataFrame()

    # 向量化解析嵌套字典列
    df_weights = pd.json_normalize(df_exploded["weights"])
    df_flat = pd.concat(
        [
            df_exploded[[
                "MasterFundCode",
                "EndDate",
                "ReportTypeID",
                "source_branch",
                "macro_sentiment_score",
            ]],
            df_weights[["industry_name", "say_past_score", "say_forward_score"]],
        ],
        axis=1,
    ).rename(columns={"industry_name": "Industry"})

    # 强制转换为浮点型，确保 null 严格成为 np.nan
    df_flat["say_past_score"] = pd.to_numeric(df_flat["say_past_score"], errors="coerce")
    df_flat["say_forward_score"] = pd.to_numeric(df_flat["say_forward_score"], errors="coerce")

    return df_flat

  def build_4d_factors(
      self,
      save_dir: str | None = "data/intermediate/say_factors_4d",
  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按 4 维主键 [MasterFundCode, EndDate, ReportTypeID, Industry] 合并同报告的 oper 与 view，

    并拆分为两张独立的 4D 因子表输出。
    """
    keys_4d = ["MasterFundCode", "EndDate", "ReportTypeID", "Industry"]
    df_flat = self.load_raw_jsons()

    if df_flat.empty:
      empty_past = pd.DataFrame(columns=keys_4d + ["say_past_score"])
      empty_fwd = pd.DataFrame(columns=keys_4d + ["say_forward_score"])
      return empty_past, empty_fwd

    # 同一份报告的 oper 与 view 按 4D 主键合并（pandas mean 默认 skipna=True，全 NaN 仍保留 NaN）
    df_merged_4d = df_flat.groupby(keys_4d, as_index=False).agg({
        "say_past_score": "mean",
        "say_forward_score": "mean",
    })

    # 严格切分为两张独立的 4D 因子表（各自剔除自身为 NaN 的行）
    df_say_past_4d = (
        df_merged_4d[keys_4d + ["say_past_score"]]
        .dropna(subset=["say_past_score"])
        .sort_values(keys_4d)
        .reset_index(drop=True)
    )
    df_say_forward_4d = (
        df_merged_4d[keys_4d + ["say_forward_score"]]
        .dropna(subset=["say_forward_score"])
        .sort_values(keys_4d)
        .reset_index(drop=True)
    )

    if save_dir:
      os.makedirs(save_dir, exist_ok=True)
      past_path = os.path.join(save_dir, "factor_say_past_4d.csv")
      fwd_path = os.path.join(save_dir, "factor_say_forward_4d.csv")
      df_say_past_4d.to_csv(past_path, index=False, encoding="utf-8-sig")
      df_say_forward_4d.to_csv(fwd_path, index=False, encoding="utf-8-sig")
      print("✅ 4D 原子因子表已生成并保存（保留 ReportTypeID，等待匹配公告日做 decay 降维）：")
      print(f"   1. 事后归因因子 (Say_Past_4D)   -> {past_path} (有效样本数: {len(df_say_past_4d)})")
      print(f"   2. 事前展望因子 (Say_Forward_4D)-> {fwd_path} (有效样本数: {len(df_say_forward_4d)})")

    return df_say_past_4d, df_say_forward_4d


if __name__ == "__main__":
  builder = SayPanelBuilder(details_json_dir="data/intermediate/alignment_details")
  df_past_4d, df_fwd_4d = builder.build_4d_factors(save_dir="data/intermediate/say_factors_4d")
  print("\n--- 4D 事后归因因子预览 ---")
  print(df_past_4d.head(10))
  print("\n--- 4D 事前展望因子预览 ---")
  print(df_fwd_4d.head(10))
