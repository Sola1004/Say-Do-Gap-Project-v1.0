import os
import warnings
import numpy as np
import pandas as pd
import pyfixest as pf
from config.variables_registry import COLUMN_RENAME_MAP, get_active_control_cols

warnings.filterwarnings("ignore")


class SayDoRegressionRunner:
  """v2.6 高性能面板回归运行器（基于 pyfixest 稀疏固定效应投影，260万行秒级出结果）"""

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
    required_cols = (
        [y_col] + x_vars + control_vars + ["MasterFundCode", "EndDate", "Industry"]
    )
    sub = df.dropna(subset=[c for c in required_cols if c in df.columns]).copy()
    n_obs = len(sub)
    n_funds = sub["MasterFundCode"].nunique()

    if n_obs < len(x_vars) + 3:
      print(f"⚠️ [{model_name}] 有效样本量过少 (N={n_obs})，跳过拟合。")
      return {
          "Model": model_name,
          "Dep_Var": y_col,
          "N_Obs": n_obs,
          "N_Funds": n_funds,
          "FE_Mode": "Skipped",
          "R2": np.nan,
          "Adj_R2": np.nan,
      }

    use_fe = (n_obs >= min_obs_for_fe) and (n_funds >= 5)
    valid_ctrls = [
        c for c in control_vars if c in sub.columns and sub[c].nunique() > 1
    ]
    rhs_terms = list(x_vars)

    if use_fe:
      rhs_terms.extend(valid_ctrls)
      formula = f"{y_col} ~ {' + '.join(rhs_terms)} | MasterFundCode + Industry + EndDate"
      fe_label = "Fund + Ind + Time FE + Controls"
    else:
      formula = f"{y_col} ~ {' + '.join(rhs_terms)}"
      fe_label = "Baseline OLS (Dry Run 小样本模式)"

    vcov_arg = {"CRV1": "MasterFundCode"} if n_funds >= 2 else "HC1"
    fit = pf.feols(fml=formula, data=sub, vcov=vcov_arg)

    record = {
        "Model": model_name,
        "Dep_Var": y_col,
        "N_Obs": n_obs,
        "N_Funds": n_funds,
        "FE_Mode": fe_label,
        "R2": round(float(fit._r2), 4),
        "Adj_R2": round(float(fit._adj_r2), 4),
    }

    coef_s = fit.coef()
    tstat_s = fit.tstat()
    pval_s = fit.pvalue()

    for x in x_vars:
      coef = coef_s.get(x, np.nan)
      tstat = tstat_s.get(x, np.nan)
      pval = pval_s.get(x, np.nan)
      stars = self._format_stars(pval)
      record[f"{x}_Coef"] = f"{coef:.4f}{stars}" if pd.notna(coef) else "NaN"
      record[f"{x}_t"] = f"({tstat:.2f})" if pd.notna(tstat) else ""

    return record

  def run_all_models(self, save_summary: bool = True) -> pd.DataFrame:
    """一键运行六大核心实证模型并输出论文标准对比表"""
    if not os.path.exists(self.panel_path):
      raise FileNotFoundError(f"❌ 找不到最终回归面板文件: {self.panel_path}")

    df = pd.read_csv(self.panel_path, dtype={"MasterFundCode": str})
    df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)
    df = df.rename(columns=COLUMN_RENAME_MAP)

    if "FundAge" in df.columns and df["FundAge"].isna().any():
      df["FundAge"] = df["FundAge"].fillna(df["FundAge"].median())

    available_controls = get_active_control_cols(df.columns)
    print(f"📌 自动加载注册控制变量 ({len(available_controls)} 个): {available_controls}")

    print("==================================================")
    print("📈 启动 v2.6 Say-Do Gap 面板回归检验流水线 (pyfixest 加速版)")
    print("==================================================")

    results = []

    # 1. Model 1：当期言行一致检验（子样本）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M1_事后言行一致(子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["say_past_score"],
            control_vars=available_controls,
        )
    )

    # 2. Model 2：跨期承诺兑现检验（子样本）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M2_事前承诺兑现(跨期子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["say_forward_lag1"],
            control_vars=available_controls,
        )
    )

    # 3. Model 3：跨期预期偏差检验（子样本）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M3_跨期预期偏差(子样本)",
            y_col="Weight_Change_Pct",
            x_vars=["Gap_Expectation"],
            control_vars=available_controls,
        )
    )

    # 4. Model 4：全样本 + 哑变量检验（选择性披露效应）
    results.append(
        self._fit_single_model(
            df=df,
            model_name="M4_选择性披露(全样本哑变量)",
            y_col="Weight_Change_Pct",
            x_vars=["say_past_filled", "past_mentioned"],
            control_vars=available_controls,
        )
    )

    # 5 & 6. 剥离被动市值漂移后的纯主动检验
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
