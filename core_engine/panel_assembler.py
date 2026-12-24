import os
import numpy as np
import pandas as pd

class PanelAssembler:
  """v2.0 核心长面板组装器（放置于 core_engine/panel_assembler.py）：

  1. 向量化合并四张核心中间表（左侧 3D 调仓主表 + 左侧 2D 基金控制表 + 右侧两张 3D 情绪因子表）。
  2. 预留 extra_controls_2d 接口：未来任何独立类生成的 [MasterFundCode, EndDate] 2D 控制变量表可直接无缝接入。
  3. 样本筛选机制：默认仅保留“至少有一次有效文本解析记录的基金”全周期持仓（避免把完全没跑文本的 9000 多只基金当成沉默噪声）。
  4. 自动生成双轨回归特征：
     - 子样本原值：say_past_score / say_forward_score（未提及保持 NaN）
     - 全样本哑变量组：past_mentioned / say_past_filled、fwd_mentioned / say_fwd_filled
  5. 严格按 [MasterFundCode, Industry] 时序对齐生成跨期变量（校验相邻季度连续性，防跳期错位）：
     - say_forward_lag1 (t-1 期事前展望)
     - weight_change_lead1 (t+1 期实际调仓，用于检验承诺兑现)
     - Gap_Expectation = say_past_t - say_forward_{t-1} (跨期预期偏差)
  """

  def __init__(
      self,
      do_3d_path: str = "data/intermediate/do_factors_3d/factor_do_turnover_3d.csv",
      ctrl_2d_path: str = "data/intermediate/do_factors_3d/factor_fund_controls_2d.csv",
      say_past_3d_path: str = "data/intermediate/say_factors_3d/factor_say_past_3d_decay_weighted.csv",
      say_fwd_3d_path: str = "data/intermediate/say_factors_3d/factor_say_forward_3d_decay_weighted.csv",
  ):
    self.do_3d_path = do_3d_path
    self.ctrl_2d_path = ctrl_2d_path
    self.say_past_3d_path = say_past_3d_path
    self.say_fwd_3d_path = say_fwd_3d_path

  @staticmethod
  def _quarter_index(end_date_series: pd.Series) -> pd.Series:
    """将标准季末日期 (YYYY-MM-DD) 转换为连续季度整数序号（year * 4 + quarter），用于严格校验是否相邻季度"""
    dt = pd.to_datetime(end_date_series)
    return dt.dt.year * 4 + dt.dt.quarter

  def assemble(
      self,
      extra_controls_2d: pd.DataFrame | None = None,
      restrict_to_covered_funds: bool = True,
      save_path: str | None = "data/processed/final_regression_panel_3d.csv",
  ) -> pd.DataFrame:
    """执行四表合并与跨期面板特征构造。

    Args:
        extra_controls_2d: 预留外部 2D 控制变量表接口（必须包含主键 ['MasterFundCode', 'EndDate']）
        restrict_to_covered_funds: 是否仅保留右侧文本已覆盖的基金样本（强烈建议 True，避免未跑文本的基金混入当成“沉默”）
        save_path: 最终长面板导出路径
    """
    keys_3d = ["MasterFundCode", "EndDate", "Industry"]
    keys_2d = ["MasterFundCode", "EndDate"]

    # 1. 读取四张中间表（强制保持前导零）
    df_do = pd.read_csv(self.do_3d_path, dtype={"MasterFundCode": str})
    df_ctrl = pd.read_csv(self.ctrl_2d_path, dtype={"MasterFundCode": str})
    df_past = pd.read_csv(self.say_past_3d_path, dtype={"MasterFundCode": str})
    df_fwd = pd.read_csv(self.say_fwd_3d_path, dtype={"MasterFundCode": str})

    for df in [df_do, df_ctrl, df_past, df_fwd]:
      df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)
      df["EndDate"] = df["EndDate"].str.strip()
      if "Industry" in df.columns:
        df["Industry"] = df["Industry"].str.strip()

    # 2. 样本作用域锁定：只保留右侧文本覆盖到的基金（防止把未采集文本的基金误判为未提及行业）
    if restrict_to_covered_funds:
      covered_funds = set(df_past["MasterFundCode"]).union(
          set(df_fwd["MasterFundCode"])
      )
      df_do = df_do[df_do["MasterFundCode"].isin(covered_funds)].copy()
      print(
          f"🎯 已锁定文本覆盖基金池：共 {len(covered_funds)} 只基金，过滤后持仓主表"
          f" {len(df_do):,} 条观测。"
      )

    # 3. 向量化 Left Join：以左侧 3D 持仓变动表为主轴，依次挂载 2D 控制变量与右侧两张 3D 因子表
    panel = (
        df_do.merge(df_ctrl, on=keys_2d, how="left")
        .merge(df_past[keys_3d + ["say_past_score"]], on=keys_3d, how="left")
        .merge(df_fwd[keys_3d + ["say_forward_score"]], on=keys_3d, how="left")
    )

    # 4. 预留接口：若传入外部 2D 控制变量表（如基金规模、业绩、费率等），无缝左连接挂载
    if extra_controls_2d is not None and not extra_controls_2d.empty:
      ext = extra_controls_2d.copy()
      ext["MasterFundCode"] = ext["MasterFundCode"].astype(str).str.strip().str.zfill(6)
      ext["EndDate"] = ext["EndDate"].astype(str).str.strip()
      ext = ext.drop_duplicates(subset=keys_2d)
      panel = panel.merge(ext, on=keys_2d, how="left")
      print(f"🔌 已成功接入外部 2D 控制变量表（新增 {len(ext.columns) - 2} 个控制变量）。")

    # 5. 生成全样本哑变量与零填充特征（与保留 NaN 的子样本原列双轨并存）
    panel["past_mentioned"] = panel["say_past_score"].notna().astype(int)
    panel["say_past_filled"] = panel["say_past_score"].fillna(0.0)

    panel["fwd_mentioned"] = panel["say_forward_score"].notna().astype(int)
    panel["say_fwd_filled"] = panel["say_forward_score"].fillna(0.0)

    # 6. 严格按 [MasterFundCode, Industry] 时序排序，构造跨期滞后/前置及一阶差分变量（校验连续季度）
    panel = panel.sort_values(by=["MasterFundCode", "Industry", "EndDate"]).reset_index(drop=True)
    panel["q_idx"] = self._quarter_index(panel["EndDate"])

    grp = panel.groupby(["MasterFundCode", "Industry"])

    # (a) 滞后一期事前展望 Say_Forward_{t-1}（必须满足 q_idx - prev_q_idx == 1）
    prev_q_idx = grp["q_idx"].shift(1)
    is_consecutive_prev = (panel["q_idx"] - prev_q_idx) == 1
    panel["say_forward_lag1"] = np.where(
        is_consecutive_prev, grp["say_forward_score"].shift(1), np.nan
    )
    panel["fwd_mentioned_lag1"] = np.where(
        is_consecutive_prev, grp["fwd_mentioned"].shift(1), np.nan
    )
    panel["say_fwd_filled_lag1"] = np.where(
        is_consecutive_prev, grp["say_fwd_filled"].shift(1), np.nan
    )

    # (b) 连续季度情绪边际一阶差分 Delta Say_t（校验连续季度防断档跨期）
    panel["Delta_Say_Past"] = np.where(
        is_consecutive_prev, grp["say_past_filled"].diff(1), np.nan
    )
    panel["Delta_Say_Forward"] = np.where(
        is_consecutive_prev, grp["say_fwd_filled"].diff(1), np.nan
    )


    # (b) 下一期实际调仓 Weight_Change_{t+1}（用于检验 t 期展望对 t+1 期调仓的预测力，必须满足 next_q_idx - q_idx == 1）
    next_q_idx = grp["q_idx"].shift(-1)
    is_consecutive_next = (next_q_idx - panel["q_idx"]) == 1
    panel["weight_change_lead1"] = np.where(
        is_consecutive_next, grp["Weight_Change_Pct"].shift(-1), np.nan
    )
    panel["active_change_lead1"] = np.where(
        is_consecutive_next, grp["Active_Weight_Change"].shift(-1), np.nan
    )

    # (c) 跨期预期偏差：Gap_Expectation = Say_Past_t - Say_Forward_{t-1}
    # 衡量“本期事后复盘说法”与“上期事前展望承诺”之间的背离程度
    panel["Gap_Expectation"] = panel["say_past_score"] - panel["say_forward_lag1"]

    # 清理辅助序号列并规范列顺序
    panel = panel.drop(columns=["q_idx"]).sort_values(by=keys_3d).reset_index(drop=True)

    if save_path:
      os.makedirs(os.path.dirname(save_path), exist_ok=True)
      panel.to_csv(save_path, index=False, encoding="utf-8-sig")
      print(f"\n🎉 最终 3D 回归长面板组装完成 -> {save_path}")
      print(f"   - 总观测行数: {len(panel):,} 行（覆盖 {panel['MasterFundCode'].nunique()} 只基金）")
      print(f"   - 事后归因有效样本 (say_past_score 非空): {panel['say_past_score'].notna().sum()} 条")
      print(f"   - 事前展望有效样本 (say_forward_score 非空): {panel['say_forward_score'].notna().sum()} 条")
      print(f"   - 跨期预测有效样本 (say_forward_lag1 与 当期调仓均非空): {panel['say_forward_lag1'].notna().sum()} 条")

    return panel

if __name__ == "__main__":
  assembler = PanelAssembler()
  df_final = assembler.assemble(
      extra_controls_2d=None,  # 未来写好外部控制变量类后，直接把 DataFrame 传给这里即可
      restrict_to_covered_funds=True,
      save_path="data/processed/final_regression_panel_3d.csv",
  )
  print("\n--- 最终回归长面板有效 Say 样本预览 ---")
  valid_preview = df_final[
      df_final["say_past_score"].notna() | df_final["say_forward_score"].notna()
  ]
  cols_to_show = [
      "MasterFundCode",
      "EndDate",
      "Industry",
      "Weight_Change_Pct",
      "say_past_score",
      "say_forward_score",
      "say_forward_lag1",
      "Gap_Expectation",
  ]
  print(valid_preview[cols_to_show].head(15).to_string(index=False))
