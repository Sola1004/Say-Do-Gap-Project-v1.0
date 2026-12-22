import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config.variables_registry import (
    COLUMN_RENAME_MAP,
    HETEROGENEITY_SPLIT_REGISTRY,
    get_active_control_cols,
)

warnings.filterwarnings("ignore")


class HeterogeneityMechanismRunner:
    """v2.2 元数据驱动的异质性与战略性披露机制检验运行器（放置于 core_engine/heterogeneity_runner.py）：

    1. 机制检验 E1 [事前展望战略性误导]: Weight_Change_t ~ say_forward_filled + fwd_mentioned + Controls + FE
       - 自动识别基金经理在未来展望中是“诚实预告”(+)、“唱多出货”(-) 还是“烟雾弹”(0)。
    2. 异质性分组检验 [自动读取 HETEROGENEITY_SPLIT_REGISTRY]:
       - 遍历注册表中所有已存在的分组变量（如 Inst_Hold 机构监督、Lag_Return 业绩压力，以及未来新增的经理任期等），
         自动按样本中位数切分为高/低两组并拟合聚类稳健固定效应回归。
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

    def _fit_ols_cluster(
        self,
        df: pd.DataFrame,
        model_label: str,
        y_col: str,
        x_vars: list[str],
        control_vars: list[str],
        min_obs_for_fe: int = 80,
    ) -> dict:
        required_cols = [y_col] + x_vars + control_vars + ["MasterFundCode", "EndDate", "Industry"]
        sub = df.dropna(subset=required_cols).copy()
        n_obs = len(sub)
        n_funds = sub["MasterFundCode"].nunique()

        if n_obs < len(x_vars) + 5:
            return {
                "Specification": model_label,
                "Dep_Var": y_col,
                "N_Obs": n_obs,
                "N_Funds": n_funds,
                "FE_Mode": "Skipped (样本不足)",
                "R2": np.nan,
            }

        use_fe = (n_obs >= min_obs_for_fe) and (n_funds >= 4)
        rhs_terms = list(x_vars)
        if use_fe:
            rhs_terms.extend(control_vars)
            rhs_terms.extend(["C(MasterFundCode)", "C(Industry)", "C(EndDate)"])
            fe_mode = "Full FE + Controls"
        else:
            fe_mode = "Baseline OLS"

        formula = f"{y_col} ~ " + " + ".join(rhs_terms)
        if n_funds >= 2:
            res = smf.ols(formula=formula, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["MasterFundCode"]}
            )
        else:
            res = smf.ols(formula=formula, data=sub).fit(cov_type="HC1")

        rec = {
            "Specification": model_label,
            "Dep_Var": y_col,
            "N_Obs": n_obs,
            "N_Funds": n_funds,
            "FE_Mode": fe_mode,
            "R2": round(res.rsquared, 4),
        }
        for x in x_vars:
            coef = res.params.get(x, np.nan)
            tstat = res.tvalues.get(x, np.nan)
            pval = res.pvalues.get(x, np.nan)
            stars = self._format_stars(pval)
            rec[f"{x}_Coef"] = f"{coef:.4f}{stars}" if pd.notna(coef) else "NaN"
            rec[f"{x}_t"] = f"({tstat:.2f})" if pd.notna(tstat) else ""
        return rec

    def run_all_extensions(self, y_col: str = "Weight_Change_Pct", save: bool = True) -> pd.DataFrame:
        if not os.path.exists(self.panel_path):
            raise FileNotFoundError(f"❌ 找不到面板文件: {self.panel_path}")

        df = pd.read_csv(self.panel_path, dtype={"MasterFundCode": str})
        df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)
        df = df.rename(columns=COLUMN_RENAME_MAP)

        if "FundAge" in df.columns and df["FundAge"].isna().any():
            df["FundAge"] = df["FundAge"].fillna(df["FundAge"].median())

        # 自动补齐全样本零填充事前展望与提及哑变量
        if "say_forward_filled" not in df.columns and "say_forward_score" in df.columns:
            df["say_forward_filled"] = df["say_forward_score"].fillna(0.0)
        if "fwd_mentioned" not in df.columns and "say_forward_score" in df.columns:
            df["fwd_mentioned"] = df["say_forward_score"].notna().astype(int)

        # 全自动读取注册表控制变量
        avail_ctrl = get_active_control_cols(df.columns)

        print("\n==================================================")
        print("🔬 启动 v2.2 异质性与战略性披露机制扩展检验")
        print("==================================================")

        ext_results = []

        # 1. 事前展望战略性隐蔽误导检验 (Fwd_Mentioned + Say_Forward_Filled)
        if "say_forward_filled" in df.columns and "fwd_mentioned" in df.columns:
            ext_results.append(
                self._fit_ols_cluster(
                    df=df,
                    model_label="E1_事前展望战略披露(全样本)",
                    y_col=y_col,
                    x_vars=["say_forward_filled", "fwd_mentioned"],
                    control_vars=avail_ctrl,
                )
            )

        # 2. 遍历全局注册表中的所有异质性分组变量（自动跳过尚未清洗的列）
        for split_col, (prefix, high_label, low_label) in HETEROGENEITY_SPLIT_REGISTRY.items():
            if split_col not in df.columns:
                continue
            valid_series = pd.to_numeric(df[split_col], errors="coerce").dropna()
            if len(valid_series) < 20:
                continue

            med_val = valid_series.median()
            df_high = df[pd.to_numeric(df[split_col], errors="coerce") >= med_val]
            df_low = df[pd.to_numeric(df[split_col], errors="coerce") < med_val]

            ext_results.append(
                self._fit_ols_cluster(
                    df=df_high,
                    model_label=f"{prefix}a_{high_label}",
                    y_col=y_col,
                    x_vars=["say_past_filled", "past_mentioned"],
                    control_vars=avail_ctrl,
                )
            )
            ext_results.append(
                self._fit_ols_cluster(
                    df=df_low,
                    model_label=f"{prefix}b_{low_label}",
                    y_col=y_col,
                    x_vars=["say_past_filled", "past_mentioned"],
                    control_vars=avail_ctrl,
                )
            )

        ext_df = pd.DataFrame(ext_results)
        print("\n📊 机制与异质性扩展检验汇总表：")
        print("-" * 95)
        print(ext_df.to_string(index=False))
        print("-" * 95)

        if save:
            os.makedirs(self.output_dir, exist_ok=True)
            out_csv = os.path.join(self.output_dir, "heterogeneity_mechanism_summary.csv")
            ext_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
            print(f"💾 扩展检验结果已保存至: {out_csv}")

        return ext_df


if __name__ == "__main__":
    ext_runner = HeterogeneityMechanismRunner(
        panel_path="data/processed/final_regression_panel_3d.csv",
        output_dir="data/processed/regression_results",
    )
    ext_runner.run_all_extensions()
