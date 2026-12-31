import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.variables_registry import (
    COLUMN_RENAME_MAP,
    ROBUSTNESS_MODES_REGISTRY,
    get_active_control_cols,
)
from core_engine.panel_assembler import PanelAssembler
from right_branch.time_decay_aligner import TimeDecayAligner


class RobustnessAndConsequenceRunner:
    """v2.4 稳健性与经济后果检验引擎（放置于 core_engine/robustness_runner.py）：

    自动执行三大类稳健性检验并输出汇总表（Table 5）：
    1. 时间聚合口径替换（R1: 仅保留季报 quarterly_only; R2: 最新报告覆盖 latest_wins）
    2. 交乘固定效应强化（R3: 基金 + 行业×时间 交互固定效应，吸收行业轮动冲击）
    3. 经济后果检验（R4: 预测下一季度基金净资金流入 Net_Flow_{t+1}; R5: 预测下一季度超额业绩 Alpha_{t+1}）
    """

    def __init__(
        self,
        panel_csv: str = "data/processed/final_regression_panel_3d.csv",
        do_3d_path: str = "data/intermediate/do_factors_3d/factor_do_turnover_3d.csv",
        ctrl_2d_path: str = "data/intermediate/do_factors_3d/factor_fund_controls_2d.csv",
        extra_ctrl_2d_path: str = "data/intermediate/fund_controls_2d/factor_fund_extra_controls_2d.csv",
        declare_date_path: str = "data/intermediate/fund_controls_2d/factor_declare_dates.csv",
        output_dir: str = "data/processed/regression_results",
    ):

        self.panel_csv = panel_csv
        self.do_3d_path = do_3d_path
        self.ctrl_2d_path = ctrl_2d_path
        self.extra_ctrl_2d_path = extra_ctrl_2d_path
        self.declare_date_path = declare_date_path
        self.output_dir = output_dir

    @staticmethod
    def _quarter_index(end_dates: pd.Series) -> pd.Series:
        dt = pd.to_datetime(end_dates)
        return dt.dt.year * 4 + (dt.dt.month - 1) // 3

    @staticmethod
    def _format_stars(pval: float) -> str:
        if pd.isna(pval):
            return ""
        if pval < 0.01:
            return "***"
        if pval < 0.05:
            return "**"
        if pval < 0.10:
            return "*"
        return ""

    def _fit_panel_ols(
        self,
        df: pd.DataFrame,
        model_label: str,
        y_col: str,
        x_vars: list[str],
        control_vars: list[str],
        fe_terms: list[str] | None = None,
        fe_desc: str = "Fund + Ind + Time FE + Controls",
    ) -> dict:
        if fe_terms is None:
            fe_terms = ["C(MasterFundCode)", "C(Industry)", "C(EndDate)"]

        needed = ["MasterFundCode", "EndDate", "Industry", y_col] + x_vars + control_vars
        sub = df.dropna(subset=[c for c in needed if c in df.columns]).copy()

        res = {
            "Specification": model_label,
            "Dep_Var": y_col,
            "N_Obs": len(sub),
            "N_Funds": sub["MasterFundCode"].nunique() if not sub.empty else 0,
            "FE_Mode": fe_desc,
            "R2": np.nan,
        }
        for xv in x_vars:
            res[f"{xv}_Coef"] = np.nan
            res[f"{xv}_t"] = np.nan

        if len(sub) < 15:
            return res

        valid_ctrls = [c for c in control_vars if c in sub.columns and sub[c].nunique() > 1]
        rhs = " + ".join(x_vars + valid_ctrls + fe_terms)
        formula = f"{y_col} ~ {rhs}"

        try:
            fit = smf.ols(formula=formula, data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["MasterFundCode"]}
            )
            res["R2"] = round(float(fit.rsquared), 4)
            for xv in x_vars:
                if xv in fit.params:
                    coef = float(fit.params[xv])
                    tval = float(fit.tvalues[xv])
                    pval = float(fit.pvalues[xv])
                    res[f"{xv}_Coef"] = f"{coef:.4f}{self._format_stars(pval)}"
                    res[f"{xv}_t"] = f"({tval:.2f})"
        except Exception as e:
            res["FE_Mode"] = f"Error: {e}"

        return res

    def _build_alt_mode_panel(self, mode: str) -> pd.DataFrame:
        """动态生成替代时间聚合口径（quarterly_only / latest_wins）的临时 3D 面板"""
        declare_df = None
        if os.path.exists(self.declare_date_path):
            declare_df = pd.read_csv(self.declare_date_path, dtype={"MasterFundCode": str})

        aligner = TimeDecayAligner()
        aligner.run_alignment(mode=mode, declare_date_df=declare_df, save=True)

        extra_df = None
        if os.path.exists(self.extra_ctrl_2d_path):
            extra_df = pd.read_csv(self.extra_ctrl_2d_path, dtype={"MasterFundCode": str})

        assembler = PanelAssembler(
            do_3d_path=self.do_3d_path,
            ctrl_2d_path=self.ctrl_2d_path,
            say_past_3d_path=f"data/intermediate/say_factors_3d/factor_say_past_3d_{mode}.csv",
            say_fwd_3d_path=f"data/intermediate/say_factors_3d/factor_say_forward_3d_{mode}.csv",
        )
        return assembler.assemble(extra_controls_2d=extra_df, restrict_to_covered_funds=True, save_path=None)

    def run_all_robustness(self, save: bool = True) -> pd.DataFrame:
        print("\n" + "=" * 50)
        print("🛡️ 启动 v2.4 稳健性与经济后果检验流水线 (Table 5)")
        print("=" * 50)

        df_main = pd.read_csv(self.panel_csv, dtype={"MasterFundCode": str})
        df_main = df_main.rename(columns={k: v for k, v in COLUMN_RENAME_MAP.items() if k in df_main.columns})
        y_col = "Active_Weight_Change" if "Active_Weight_Change" in df_main.columns and df_main["Active_Weight_Change"].notna().sum() > 20 else "Weight_Change_Pct"
        avail_ctrl = get_active_control_cols(list(df_main.columns))

        rob_results = []

        # 1. 时间聚合口径替换稳健性 (R1: quarterly_only, R2: latest_wins)
        for mode, label in ROBUSTNESS_MODES_REGISTRY.items():
            df_alt = self._build_alt_mode_panel(mode)
            df_alt = df_alt.rename(columns={k: v for k, v in COLUMN_RENAME_MAP.items() if k in df_alt.columns})
            rob_results.append(
                self._fit_panel_ols(
                    df=df_alt,
                    model_label=label,
                    y_col=y_col,
                    x_vars=["say_past_filled", "past_mentioned"],
                    control_vars=avail_ctrl,
                )
            )

        # 2. 高维交互固定效应稳健性 (R3: 基金FE + 行业×时间交互FE，吸收所有行业周期beta冲击)
        df_main["Ind_Time_FE"] = df_main["Industry"].astype(str) + "_" + df_main["EndDate"].astype(str)
        rob_results.append(
            self._fit_panel_ols(
                df=df_main,
                model_label="R3_行业×时间交互固定效应",
                y_col=y_col,
                x_vars=["say_past_filled", "past_mentioned"],
                control_vars=avail_ctrl,
                fe_terms=["C(MasterFundCode)", "C(Ind_Time_FE)"],
                fe_desc="Fund FE + Ind×Time FE + Controls",
            )
        )

        # 3. 经济后果检验（基金层面 2D 聚合：检验报告吹捧/背离是否吸引下期申购并影响下期业绩）
        df_2d = (
            df_main.groupby(["MasterFundCode", "EndDate"], as_index=False)
            .agg(
                Avg_Say_Past=("say_past_filled", "mean"),
                Mentioned_Count=("past_mentioned", "sum"),
                Abs_Say_Do_Gap=("Weight_Change_Pct", lambda s: np.nanmean(np.abs(s))),
                **{c: (c, "first") for c in avail_ctrl if c in df_main.columns},
                **({ "Fund_Quarter_Return": ("Fund_Quarter_Return", "first") } if "Fund_Quarter_Return" in df_main.columns else {}),
                **({ "Lag_Benchmark_Alpha": ("Lag_Benchmark_Alpha", "first") } if "Lag_Benchmark_Alpha" in df_main.columns else {}),
            )
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        df_2d["q_idx"] = self._quarter_index(df_2d["EndDate"])
        grp_2d = df_2d.groupby("MasterFundCode")
        is_next_q = (grp_2d["q_idx"].shift(-1) - df_2d["q_idx"]) == 1

        if "Net_Flow" in df_2d.columns:
            df_2d["Net_Flow_Lead1"] = np.where(is_next_q, grp_2d["Net_Flow"].shift(-1), np.nan)
            df_2d["Industry"] = "ALL"
            rob_results.append(
                self._fit_panel_ols(
                    df=df_2d,
                    model_label="R4_经济后果_下期资金净流入(Flow_t+1)",
                    y_col="Net_Flow_Lead1",
                    x_vars=["Avg_Say_Past", "Mentioned_Count"],
                    control_vars=avail_ctrl,
                    fe_terms=["C(MasterFundCode)", "C(EndDate)"],
                    fe_desc="Fund + Time FE + Controls (2D)",
                )
            )

        if "Fund_Quarter_Return" in df_2d.columns:
            df_2d["Return_Lead1"] = np.where(is_next_q, grp_2d["Fund_Quarter_Return"].shift(-1), np.nan)
            df_2d["Industry"] = "ALL"
            rob_results.append(
                self._fit_panel_ols(
                    df=df_2d,
                    model_label="R5_经济后果_下期基金收益率(Ret_t+1)",
                    y_col="Return_Lead1",
                    x_vars=["Avg_Say_Past", "Mentioned_Count"],
                    control_vars=avail_ctrl,
                    fe_terms=["C(MasterFundCode)", "C(EndDate)"],
                    fe_desc="Fund + Time FE + Controls (2D)",
                )
            )

        # R6：倒 U 型非线性检验（检验“适度战略保留提升阿尔法、过度言行背离损害业绩”的最优边界假说）
        gap_col = "say_do_gap_promise" if "say_do_gap_promise" in df_main.columns else "say_do_gap"
        if gap_col in df_main.columns:
            df_gap = df_main.dropna(subset=[gap_col]).copy()
            w_c = pd.to_numeric(df_gap.get("Weight_Pct", 0.0), errors="coerce").fillna(0.0)
            w_p = pd.to_numeric(df_gap.get("Prev_Weight_Pct", 0.0), errors="coerce").fillna(0.0)
            df_gap["fw"] = w_c + w_p + 5.0
            df_gap["w_gap"] = df_gap[gap_col] * df_gap["fw"]

            fund_2d = df_gap.groupby(["MasterFundCode", "EndDate"], as_index=False).agg(
                w_gap_sum=("w_gap", "sum"),
                fw_sum=("fw", "sum"),
            )
            fund_2d["Fund_Say_Do_Gap"] = fund_2d["w_gap_sum"] / fund_2d["fw_sum"]
            fund_2d["Fund_Say_Do_Gap_Sq"] = fund_2d["Fund_Say_Do_Gap"] ** 2

            ctrl_cols_2d = [
                c for c in ["Lead_Excess_Ret_PG", "Lead_Return", "FundSize", "Lag_Return", "Fund_Quarter_Vol", "Net_Flow", "Inst_Hold", "FundAge"]
                if c in df_main.columns
            ]
            base_2d = df_main[["MasterFundCode", "EndDate"] + ctrl_cols_2d].drop_duplicates(subset=["MasterFundCode", "EndDate"])
            panel_u = fund_2d.merge(base_2d, on=["MasterFundCode", "EndDate"], how="inner")
            panel_u["Industry"] = "ALL"

            y_target = "Lead_Excess_Ret_PG" if "Lead_Excess_Ret_PG" in panel_u.columns else "Lead_Return"
            if y_target in panel_u.columns:
                rob_results.append(
                    self._fit_panel_ols(
                        df=panel_u,
                        model_label="R6_倒U型非线性检验(最优战略保留边界)",
                        y_col=y_target,
                        x_vars=["Fund_Say_Do_Gap", "Fund_Say_Do_Gap_Sq"],
                        control_vars=avail_ctrl,
                        fe_terms=["C(MasterFundCode)", "C(EndDate)"],
                        fe_desc="Fund + Time FE + Controls (2D)",
                    )
                )


        rob_df = pd.DataFrame(rob_results)
        print("\n📊 稳健性与经济后果检验汇总表 (Table 5)：")
        print("-" * 95)
        print(rob_df.to_string(index=False))
        print("-" * 95)

        if save:
            os.makedirs(self.output_dir, exist_ok=True)
            out_csv = os.path.join(self.output_dir, "robustness_consequence_summary.csv")
            rob_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
            print(f"💾 稳健性检验汇总表已保存至: {out_csv}")

        return rob_df


if __name__ == "__main__":
    RobustnessAndConsequenceRunner().run_all_robustness(save=True)
