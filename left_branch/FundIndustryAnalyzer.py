import os
import numpy as np
import pandas as pd
# from filter import merge_and_clean_holdings
from left_branch.filter import merge_and_clean_holdings

class FundIndustryAnalyzer:
  """全市场解耦矩阵化——基金全仓行业持仓分析类 (v2.0 面板对齐版)

  1. 支持直接传入内存中的 DataFrame，或调用 from_raw_folder() 直接联动 filter.py
  无缝加载。
  2. 修复 12-31 年报(6)与四季报(4)同优先级导致的重复累加隐患（全周期统一优先级：年报 > 半年报 > 季报）。
  3. 新增 export_do_3d_panel()，直接输出主键为 [MasterFundCode, EndDate, Industry] 的标准 Do 端 3D 面板，
     并自动挂载基金层控制变量（HHI、总股仓占比、行业总换手率）及主动净调仓（Active_Weight_Change）接口。
  """

  # 全周期报告优先级：6(年报) > 5(半年报) > 1,2,3,4(季报)
  REPORT_PRIORITY_MAP = {6: 4, 5: 3, 4: 2, 2: 2, 1: 1, 3: 1}

  def __init__(self, df: pd.DataFrame):
    """全量加载并执行强类型清洗"""
    if df is None or df.empty:
      self.clean_df = pd.DataFrame()
      return

    temp_df = df.copy()
    temp_df["MasterFundCode"] = (
        temp_df["MasterFundCode"].astype(str).str.strip().str.zfill(6)
    )
    temp_df["EndDate"] = temp_df["EndDate"].astype(str).str.strip()
    temp_df["ReportTypeID"] = pd.to_numeric(
        temp_df["ReportTypeID"], errors="coerce"
    ).astype("Int64")

    # 彻底剔除系统自带的“合计”行
    self.clean_df = temp_df[temp_df["IndustryName"] != "合计"].copy()

    # 数值类型强转
    self.clean_df["FairValue"] = pd.to_numeric(
        self.clean_df["FairValue"], errors="coerce"
    ).fillna(0.0)
    self.clean_df["FairValueToNAV"] = pd.to_numeric(
        self.clean_df["FairValueToNAV"], errors="coerce"
    ).fillna(0.0)

  @classmethod
  def from_raw_folder(
      cls,
      input_folder: str = "data/raw/quantitative_market/按行业分类的股票投资组合文件154250256",
      output_folder: str = "data/processed",
      output_filename: str = "clean_all_fund_holdings.csv",
      target_funds: list | None = None,
      min_end_date: str = "2024-01-01",
  ) -> "FundIndustryAnalyzer":
    """类工厂方法：直接调用 filter.py 的 merge_and_clean_holdings 合并原始分卷并初始化分析器（免去二次读盘）"""
    merged_df = merge_and_clean_holdings(
        input_folder=input_folder,
        output_folder=output_folder,
        output_filename=output_filename,
        target_funds=target_funds,
        min_end_date=min_end_date,
    )
    return cls(merged_df)

  def _deduplicate_by_report_priority(self, df: pd.DataFrame) -> pd.DataFrame:
    """内部核心去重：同一基金在同一截止日若同时存在季报与半年报/年报，按优先级保留全仓明细"""
    res = df.copy()
    res["Type_Priority"] = (
        res["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
    )
    res["Max_Priority"] = res.groupby(["MasterFundCode", "EndDate"])[
        "Type_Priority"
    ].transform("max")
    res = res[res["Type_Priority"] == res["Max_Priority"]].copy()

    # 同一基金-截止日-行业若仍有跨系统(如境内外)拆分行，向量化聚合其市值与占净值比
    agg_cols = {
        "FairValue": "sum",
        "FairValueToNAV": "sum",
    }
    if "IndustryCode" in res.columns:
      agg_cols["IndustryCode"] = "first"

    res = (
        res.groupby(
            ["MasterFundCode", "EndDate", "ReportTypeID", "IndustryName"],
            as_index=False,
        )
        .agg(agg_cols)
        .sort_values(["MasterFundCode", "EndDate", "IndustryName"])
        .reset_index(drop=True)
    )
    return res

  def calc_all_metrics_vectorized(self) -> pd.DataFrame:
    """基金层面静态结构指标计算（HHI 分散度、行业集中度、真实总股仓）"""
    if self.clean_df.empty:
      return pd.DataFrame()

    df = self._deduplicate_by_report_priority(self.clean_df)
    group_keys = ["MasterFundCode", "EndDate", "ReportTypeID"]

    # 1. 全仓 HHI 分散度指数
    df["Total_Stock_Value"] = df.groupby(group_keys)["FairValue"].transform("sum")
    df["Stock_Weight"] = np.where(
        df["Total_Stock_Value"] > 0,
        df["FairValue"] / df["Total_Stock_Value"],
        0.0,
    )
    df["Weight_Sq"] = df["Stock_Weight"] ** 2
    hhi_df = df.groupby(group_keys)["Weight_Sq"].sum().reset_index(name="HHI分散度指数")

    # 2. 行业集中度与真实总股仓
    df["Rank"] = df.groupby(group_keys)["FairValueToNAV"].rank(
        method="first", ascending=False
    )
    df["Value_Top3"] = np.where(df["Rank"] <= 3, df["FairValueToNAV"], 0.0)
    df["Value_Top5"] = np.where(df["Rank"] <= 5, df["FairValueToNAV"], 0.0)

    conc_df = (
        df.groupby(group_keys)
        .agg(
            Top3行业集中度=("Value_Top3", "sum"),
            Top5行业集中度=("Value_Top5", "sum"),
            真实总股仓NAV占比=("FairValueToNAV", "sum"),
        )
        .reset_index()
    )

    # 3. 第一重仓行业
    top1_df = (
        df[df["Rank"] == 1][group_keys + ["IndustryName", "FairValueToNAV"]]
        .rename(
            columns={
                "IndustryName": "第一重仓行业",
                "FairValueToNAV": "第一重仓占比",
            }
        )
        .copy()
    )

    summary_df = top1_df.merge(conc_df, on=group_keys, how="left").merge(
        hhi_df, on=group_keys, how="left"
    )
    return summary_df.sort_values(by=group_keys).reset_index(drop=True)

  def _get_raw_turnover_diff_df(self) -> pd.DataFrame:
    """内部核心时序差分引擎：计算相邻报告期的行业持仓环比变动"""
    if self.clean_df.empty:
      return pd.DataFrame()

    df = self._deduplicate_by_report_priority(self.clean_df)
    group_keys = ["MasterFundCode", "EndDate", "ReportTypeID"]

    # 构建每只基金的报告期序列号
    timeline = (
        df[group_keys]
        .drop_duplicates()
        .sort_values(by=["MasterFundCode", "EndDate"])
        .copy()
    )
    timeline["Time_Seq"] = timeline.groupby("MasterFundCode").cumcount() + 1
    df = df.merge(timeline[group_keys + ["Time_Seq"]], on=group_keys, how="left")

    # 当期快照
    curr_cols = [
        "MasterFundCode",
        "EndDate",
        "ReportTypeID",
        "IndustryName",
        "FairValueToNAV",
        "Time_Seq",
    ]
    if "IndustryCode" in df.columns:
      curr_cols.append("IndustryCode")
    df_curr = df[curr_cols].rename(
        columns={"FairValueToNAV": "Curr_Weight_NAV"}
    )

    # 上期快照平移对齐（外连接确保清仓的行业也能算出负调仓）
    df_prev = df[
        ["MasterFundCode", "IndustryName", "FairValueToNAV", "Time_Seq"]
    ].copy()
    df_prev["Time_Seq"] = df_prev["Time_Seq"] + 1
    df_prev = df_prev.rename(columns={"FairValueToNAV": "Prev_Weight_NAV"})

    df_diff = df_curr.merge(
        df_prev, on=["MasterFundCode", "IndustryName", "Time_Seq"], how="outer"
    )
    df_diff = df_diff.sort_values(by=["MasterFundCode", "Time_Seq"])

    # 补全因清仓行业产生的外连接缺失元数据
    df_diff["EndDate"] = df_diff.groupby(["MasterFundCode", "Time_Seq"])[
        "EndDate"
    ].transform(lambda x: x.ffill().bfill())
    df_diff["ReportTypeID"] = df_diff.groupby(["MasterFundCode", "Time_Seq"])[
        "ReportTypeID"
    ].transform(lambda x: x.ffill().bfill())
    if "IndustryCode" in df_diff.columns:
      df_diff["IndustryCode"] = df_diff.groupby("IndustryName")[
          "IndustryCode"
      ].transform(lambda x: x.ffill().bfill())

    df_diff["Curr_Weight_NAV"] = df_diff["Curr_Weight_NAV"].fillna(0.0)
    df_diff["Prev_Weight_NAV"] = df_diff["Prev_Weight_NAV"].fillna(0.0)

    # 名义权重变动（百分比点）
    df_diff["Weight_Change_Pct"] = (
        df_diff["Curr_Weight_NAV"] - df_diff["Prev_Weight_NAV"]
    )
    df_diff["Abs_Change"] = df_diff["Weight_Change_Pct"].abs()

    # 标记首期（首期无上期对比，不计入调仓变动）
    df_diff["Is_First_Period"] = (
        df_diff.groupby("MasterFundCode")["Time_Seq"].transform("min")
        == df_diff["Time_Seq"]
    )

    non_first_mask = ~df_diff["Is_First_Period"]
    if non_first_mask.any():
      df_diff.loc[non_first_mask, "Change_Rank"] = (
          df_diff[non_first_mask]
          .groupby(group_keys)["Abs_Change"]
          .rank(method="first", ascending=False)
      )

    return df_diff.dropna(subset=["EndDate"]).copy()

  def calc_industry_turnover_detail(
      self, top_change_n: int | None = None
  ) -> pd.DataFrame:
    """输出行业调仓环比变动明细表（剔除首期）"""
    df_diff = self._get_raw_turnover_diff_df()
    if df_diff.empty:
      return pd.DataFrame()

    df_diff = df_diff[~df_diff["Is_First_Period"]].copy()
    if top_change_n is not None:
      df_diff = df_diff[df_diff["Change_Rank"] <= top_change_n].copy()

    df_diff["ReportTypeID"] = df_diff["ReportTypeID"].astype("Int64")
    df_diff["Change_Rank"] = df_diff["Change_Rank"].astype("Int64")

    output_cols = [
        "MasterFundCode",
        "EndDate",
        "ReportTypeID",
        "IndustryName",
        "Prev_Weight_NAV",
        "Curr_Weight_NAV",
        "Weight_Change_Pct",
        "Change_Rank",
    ]
    if "IndustryCode" in df_diff.columns:
      output_cols.insert(3, "IndustryCode")

    return (
        df_diff[output_cols]
        .sort_values(by=["MasterFundCode", "EndDate", "Change_Rank"])
        .reset_index(drop=True)
    )

  def export_do_factors(
      self,
      save_dir: str = "data/intermediate/do_factors_3d",
      ind_return_df: pd.DataFrame | None = None,
      fund_return_df: pd.DataFrame | None = None,
  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """🌟 [v2.0 核心方法] 将左侧 Do 端持仓指标拆分为两张标准因子表并存入 data/intermediate/do_factors_3d：

    1. factor_do_turnover_3d.csv（3D 主键：[MasterFundCode, EndDate, Industry]）
       -> 存放核心被解释变量：Weight_Change_Pct（名义行业权重变动）、Active_Weight_Change（主动净调仓）
    2. factor_fund_controls_2d.csv（2D 主键：[MasterFundCode, EndDate]）
       -> 存放基金层面控制变量：HHI分散度指数、集中度、真实总股仓NAV占比、Fund_Ind_Turnover（行业总换手率）
    """
    df_turnover = self.calc_industry_turnover_detail(top_change_n=None)
    if df_turnover.empty:
      print("⚠️ 有效调仓面板为空（可能是仅包含单期数据，无法计算环比变动）。")
      return pd.DataFrame(), pd.DataFrame()

    # =========================================================
    # 表 1：3D 行业调仓因子表 [MasterFundCode, EndDate, Industry]
    # =========================================================
    df_do_3d = df_turnover.rename(columns={"IndustryName": "Industry"}).copy()

    # 可选：剔除市场行情被动涨跌漂移，计算主动净调仓 Active_Weight_Change
    if (
        ind_return_df is not None
        and fund_return_df is not None
        and not ind_return_df.empty
        and not fund_return_df.empty
    ):
      df_do_3d = df_do_3d.merge(
          ind_return_df[["EndDate", "Industry", "Ind_Quarter_Return"]],
          on=["EndDate", "Industry"],
          how="left",
      ).merge(
          fund_return_df[["MasterFundCode", "EndDate", "Fund_Quarter_Return"]],
          on=["MasterFundCode", "EndDate"],
          how="left",
      )
      drift_factor = (1.0 + df_do_3d["Ind_Quarter_Return"].fillna(0.0)) / (
          1.0 + df_do_3d["Fund_Quarter_Return"].fillna(0.0)
      )
      df_do_3d["Active_Weight_Change"] = (
          df_do_3d["Curr_Weight_NAV"]
          - df_do_3d["Prev_Weight_NAV"] * drift_factor
      )
    else:
      df_do_3d["Active_Weight_Change"] = np.nan

    keys_3d = ["MasterFundCode", "EndDate", "Industry"]
    cols_3d = keys_3d + [
        "ReportTypeID",
        "Prev_Weight_NAV",
        "Curr_Weight_NAV",
        "Weight_Change_Pct",
        "Active_Weight_Change",
    ]
    df_do_3d = df_do_3d[cols_3d].sort_values(by=keys_3d).reset_index(drop=True)

    # =========================================================
    # 表 2：2D 基金层面控制变量表 [MasterFundCode, EndDate]
    # =========================================================
    keys_2d = ["MasterFundCode", "EndDate"]
    # 计算基金当期行业整体换手率：0.5 * sum(|ΔW|)
    df_turnover_rate = (
        df_do_3d.groupby(keys_2d)["Weight_Change_Pct"]
        .agg(Fund_Ind_Turnover=lambda s: 0.5 * s.abs().sum())
        .reset_index()
    )

    df_static = self.calc_all_metrics_vectorized()
    if not df_static.empty:
      static_cols = keys_2d + [
          "HHI分散度指数",
          "Top3行业集中度",
          "Top5行业集中度",
          "真实总股仓NAV占比",
      ]
      df_controls_2d = df_static[static_cols].merge(
          df_turnover_rate, on=keys_2d, how="left"
      )
    else:
      df_controls_2d = df_turnover_rate

    df_controls_2d = (
        df_controls_2d.sort_values(by=keys_2d).reset_index(drop=True)
    )

    # =========================================================
    # 独立落盘至 data/intermediate/do_factors_3d
    # =========================================================
    if save_dir:
      os.makedirs(save_dir, exist_ok=True)
      path_3d = os.path.join(save_dir, "factor_do_turnover_3d.csv")
      path_2d = os.path.join(save_dir, "factor_fund_controls_2d.csv")

      df_do_3d.to_csv(path_3d, index=False, encoding="utf-8-sig")
      df_controls_2d.to_csv(path_2d, index=False, encoding="utf-8-sig")

      print(f"✅ 左侧 Do 端因子已拆分并保存至目录 [{save_dir}]：")
      print(
          f"   1. 3D 行业调仓因子表 -> {path_3d} (观测量: {len(df_do_3d):,} 条)"
      )
      print(
          f"   2. 2D 基金控制变量表 -> {path_2d} (观测量:"
          f" {len(df_controls_2d):,} 条)"
      )

    return df_do_3d, df_controls_2d

    
  def get_global_unique_industries(self) -> list:
        """
        🌐 【全局视角】直接提取整张表去重后的所有行业名称，作为全局候选集
        """
        df = self.clean_df.copy()
        if df.empty:
            return []
        
        # 排除空值，直接全局 unique
        return df["IndustryName"].dropna().unique().tolist()

  def get_global_unique_industries_str(self) -> str:
        """
        🌐 【全局视角】直接提取整张表去重后的所有行业名称，并直接拼接为带单引号的字符串，
        专为大模型 Prompt 注入设计。
        """
        df = self.clean_df.copy()
        if df.empty:
            return ""
        
        # 1. 提取全局去重列表
        unique_list = df["IndustryName"].dropna().unique().tolist()
        
        # 2. 直接在内部拼接好带单引号的字符串
        formatted_str = ", ".join([f"'{ind}'" for ind in unique_list])
        
        return formatted_str
    

if __name__ == "__main__":
  # 1. 合并原始持仓底表（存放在 data/processed 作为清洗后的基础数据）
  analyzer = FundIndustryAnalyzer.from_raw_folder(
      input_folder="data/raw/quantitative_market/按行业分类的股票投资组合文件154250256",
      output_folder="data/processed",
      output_filename="clean_all_fund_holdings.csv",
      target_funds=None,
      min_end_date="2025-01-01",
  )

  # 2. 导出拆分后的左侧 Do 端独立因子表到 data/intermediate/do_factors_3d
  df_do_3d, df_ctrl_2d = analyzer.export_do_factors(
      save_dir="data/intermediate/do_factors_3d"
  )

  print("\n--- 1. 3D 行业调仓因子预览 ---")
  print(df_do_3d.head(8))
  print("\n--- 2. 2D 基金控制变量预览 ---")
  print(df_ctrl_2d.head(8))
