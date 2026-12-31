import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from config.variables_registry import COLUMN_RENAME_MAP, get_active_control_cols

warnings.filterwarnings("ignore")

class SayDoRegressionRunner:
  """v2.0 面板回归运行器（放置于 core_engine/regression_runner.py）：

  内置 4 个核心实证模型：
  1. Model 1 [事后言行一致 - 子样本]: Weight_Change_t ~ say_past_score + Controls + FE
  2. Model 2 [事前承诺兑现 - 子样本]: Weight_Change_t ~ say_forward_lag1 + Controls + FE
  3. Model 3 [跨期预期偏差 - 子样本]: Weight_Change_t ~ Gap_Expectation + Controls + FE
  4. Model 4 [选择性披露检验 - 全样本哑变量]: Weight_Change_t ~ say_past_filled + past_mentioned + Controls + FE

  特性：
  - 自适应自由度保护：小样本测试期自动降级为基础 OLS（防固定效应哑变量耗尽自由度）；全量样本期自动启用高维固定效应（Fund FE + Industry FE + Time FE）。
  - 统一使用基金层面聚类稳健标准误（Cluster-Robust SE at MasterFundCode level）。
  """

  def __init__(
      self,
      panel_path: str = "data/processed/final_regression_panel_3d.csv",
      output_dir: str = "data/processed/regression_results",
  ):
    self.panel_path = panel_path
    self.output_dir = output_dir

  @staticmethod
  def _format_stars(pval: float) -> str:
    if pd.isna(pval):
      return ""
    if pval < 0.01:
      return "***"
    elif pval < 0.05:
      return "**"
    elif pval < 0.10:
      return "*"
    return ""

  def _fit_single_model(
      self,
      df: pd.DataFrame,
      model_name: str,
      y_col: str,
      x_vars: list[str],
      control_vars: list[str],
      min_obs_for_fe: int = 60,
  ) -> dict:
    """运行单个面板模型并提取核心变量系数、t 值与显著性星号"""
    required_cols = (
        [y_col] + x_vars + control_vars + ["MasterFundCode", "EndDate", "Industry"]
    )
    sub = df.dropna(subset=required_cols).copy()
    n_obs = len(sub)
    n_funds = sub["MasterFundCode"].nunique()

    if n_obs < len(x_vars) + 3:
      print(f"⚠️ [{model_name}] 有效样本量过少 (N={n_obs})，跳过拟合。")
      return {
          "Model": model_name,
          "N_Obs": n_obs,
          "N_Funds": n_funds,
          "FE_Mode": "Skipped",
          "R2": np.nan,
      }

    # 判断是否启用控制变量与固定效应（小样本 Dry Run 自动降级防共线性报错）
    use_fe = (n_obs >= min_obs_for_fe) and (n_funds >= 5)
    rhs_terms = list(x_vars)

    if use_fe:
      rhs_terms.extend(control_vars)
      rhs_terms.extend(
          ["C(MasterFundCode)", "C(Industry)", "C(EndDate)"]
      )
      fe_label = "Fund + Ind + Time FE + Controls"
    else:
      fe_label = "Baseline OLS (Dry Run 小样本模式)"

    formula = f"{y_col} ~ " + " + ".join(rhs_terms)

    # 若基金数量 >= 2，使用基金聚类稳健标准误；否则使用 HC1 异方差稳健标准误
    if n_funds >= 2:
      res = smf.ols(formula=formula, data=sub).fit(
          cov_type="cluster", cov_kwds={"groups": sub["MasterFundCode"]}
      )
    else:
      res = smf.ols(formula=formula, data=sub).fit(cov_type="HC1")

    # record = {
    #     "Model": model_name,
    #     "Dep_Var": y_col,
    #     "N_Obs": n_obs,
    #     "N_Funds": n_funds,
    #     "FE_Mode": fe_label,
    #     "R2": round(res.rsquared, 4),
    # }

    record = {
        "Model": model_name,
        "Dep_Var": y_col,
        "N_Obs": n_obs,
        "N_Funds": n_funds,
        "FE_Mode": fe_label,
        "R2": round(res.rsquared, 4),
        "Adj_R2": round(res.rsquared_adj, 4),  # 👈 新增这一行
    }


    for x in x_vars:
      coef = res.params.get(x, np.nan)
      tstat = res.tvalues.get(x, np.nan)
      pval = res.pvalues.get(x, np.nan)
      stars = self._format_stars(pval)
      record[f"{x}_Coef"] = f"{coef:.4f}{stars}" if pd.notna(coef) else "NaN"
      record[f"{x}_t"] = f"({tstat:.2f})" if pd.notna(tstat) else ""

    return record

  def run_all_models(self, save_summary: bool = True) -> pd.DataFrame:
    """一键运行四大核心实证模型并输出论文标准对比表"""
    if not os.path.exists(self.panel_path):
      raise FileNotFoundError(f"❌ 找不到最终回归面板文件: {self.panel_path}")

    df = pd.read_csv(self.panel_path, dtype={"MasterFundCode": str})
    df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)

    df = df.rename(columns=COLUMN_RENAME_MAP)

    if "FundAge" in df.columns and df["FundAge"].isna().any():
      df["FundAge"] = df["FundAge"].fillna(df["FundAge"].median())

    # 全自动读取注册表中已启用的控制变量（以后加新变量完全不用改这里！）
    available_controls = get_active_control_cols(df.columns)
    print(f"📌 自动加载注册控制变量 ({len(available_controls)} 个): {available_controls}")


    # # 常规 2D 控制变量列表（列名清洗为合法 Python 标识符以适配 patsy 公式）
    # rename_map = {
    #     "HHI分散度指数": "HHI_Index",
    #     "真实总股仓NAV占比": "Total_Stock_NAV",
    # }
    # df = df.rename(columns=rename_map)

    # # 兜底填补个别老基金（如 260101）主体信息表未覆盖导致的 FundAge 缺失，避免 dropna 损失样本
    # if "FundAge" in df.columns and df["FundAge"].isna().any():
    #   df["FundAge"] = df["FundAge"].fillna(df["FundAge"].median())

    # controls = [
    #     "HHI_Index",
    #     "Total_Stock_NAV",
    #     "Fund_Ind_Turnover",
    #     "FundSize",
    #     "Lag_Return",
    #     "Fund_Quarter_Vol",
    #     "Net_Flow",
    #     "Inst_Hold",
    #     "FundAge",
    # ]
    # available_controls = [c for c in controls if c in df.columns]
    # print(f"📌 本次回归启用的完整控制变量 ({len(available_controls)} 个): {available_controls}")

    print("==================================================")
    print("📈 启动 v2.0 Say-Do Gap 面板回归检验流水线")
    print("==================================================")

    results = []

    # 1. Model 1：当期言行一致检验（子样本：仅保留事后归因非空行）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M1_事后言行一致(子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["say_past_score"],
            control_vars=available_controls,
        )
    )

    # 2. Model 2：跨期承诺兑现检验（子样本：用 t-1 期展望预测 t 期调仓）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M2_事前承诺兑现(跨期子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["say_forward_lag1"],
            control_vars=available_controls,
        )
    )

    # 3. Model 3：跨期预期偏差检验（子样本：Say_Past_t - Say_Forward_{t-1}）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M3_跨期预期偏差(子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["Gap_Expectation"],
            control_vars=available_controls,
        )
    )

    # 4. Model 4：全样本 + 哑变量检验（选择性披露效应：是否提及 vs 情绪力度）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M4_选择性披露(全样本哑变量)",
            y_col="Weight_Change_Pct",
            x_vars=["say_past_filled", "past_mentioned"],
            control_vars=available_controls,
        )
    )

    # 5. Model 5：剥离被动市值漂移后的纯主动事后言行一致检验
    if "Active_Weight_Change" in df.columns:
      results.append(
          self._fit_single_model(
              df=df,
              model_name="M5_纯主动事后一致(剔除被动漂移)",
              y_col="Active_Weight_Change",
              x_vars=["say_past_score"],
              control_vars=available_controls,
          )
      )

      # 6. Model 6：剥离被动市值漂移后的纯主动事前承诺兑现检验
      results.append(
          self._fit_single_model(
              df=df,
              model_name="M6_纯主动事前承诺(剔除被动漂移)",
              y_col="Active_Weight_Change",
              x_vars=["say_forward_lag1"],
              control_vars=available_controls,
          )
      )

    summary_df = pd.DataFrame(results)
    print("\n📊 回归结果汇总表（*** p<0.01, ** p<0.05, * p<0.10）：")
    print("-" * 90)
    print(summary_df.to_string(index=False))
    print("-" * 90)

    if save_summary:
      os.makedirs(self.output_dir, exist_ok=True)
      out_csv = os.path.join(self.output_dir, "regression_results_summary.csv")
      summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
      print(f"💾 回归汇总表已保存至: {out_csv}")

    return summary_df

if __name__ == "__main__":
  runner = SayDoRegressionRunner(
      panel_path="data/processed/final_regression_panel_3d.csv",
      output_dir="data/processed/regression_results",
  )
  runner.run_all_models(save_summary=True)
