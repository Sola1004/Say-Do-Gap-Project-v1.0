import os
import numpy as np
import pandas as pd


class PanelAssembler:
    """v2.6 核心长面板组装器（core_engine/panel_assembler.py）：
    1. 自动兼容申万31行业新表与旧版列名（Weight_Pct / Prev_Weight_Pct / Weight_Change_Pct / Active_Weight_Change）；
    2. 智能防重名列冲突：若 ctrl_2d_path 与 extra_controls_2d 存在同名列，自动去重，绝不产生 _x / _y 脏列名；
    3. 仅保留右侧文本已覆盖的基金全周期持仓，构造全样本哑变量与子样本原值双轨回归特征；
    4. 严格按 [MasterFundCode, Industry] 时序连续性校验构造跨期前置/滞后与预期偏离指标。
    """

    def __init__(
        self,
        do_3d_path: str = "data/intermediate/do_factors_3d/factor_do_turnover_3d.csv",
        ctrl_2d_path: str = "data/intermediate/fund_controls_2d/factor_fund_extra_controls_2d.csv",
        say_past_3d_path: str = "data/intermediate/say_factors_3d/factor_say_past_3d_decay_weighted.csv",
        say_fwd_3d_path: str = "data/intermediate/say_factors_3d/factor_say_forward_3d_decay_weighted.csv",
    ):
        self.do_3d_path = do_3d_path
        self.ctrl_2d_path = ctrl_2d_path
        self.say_past_3d_path = say_past_3d_path
        self.say_fwd_3d_path = say_fwd_3d_path

    @staticmethod
    def _quarter_index(end_date_series: pd.Series) -> pd.Series:
        dt = pd.to_datetime(end_date_series)
        return dt.dt.year * 4 + dt.dt.quarter

    @staticmethod
    def _standardize_do_columns(df_do: pd.DataFrame) -> pd.DataFrame:
        """统一映射 Do 端 3D 表的标准列名（兼容申万新表与原管线驼峰列名，并转为百分比尺度）"""
        df = df_do.copy()
        if "IndustryName" in df.columns and "Industry" not in df.columns:
            df = df.rename(columns={"IndustryName": "Industry"})

        # 若为新版小数权重列，映射并转化为百分比尺度（0.05 -> 5.00），保持与原回归系数 量级一致
        if "ind_weight" in df.columns and "Weight_Pct" not in df.columns:
            df["Weight_Pct"] = pd.to_numeric(df["ind_weight"], errors="coerce") * 100.0
        if "prev_ind_weight" in df.columns and "Prev_Weight_Pct" not in df.columns:
            df["Prev_Weight_Pct"] = pd.to_numeric(df["prev_ind_weight"], errors="coerce") * 100.0
        if "raw_weight_change" in df.columns and "Weight_Change_Pct" not in df.columns:
            df["Weight_Change_Pct"] = pd.to_numeric(df["raw_weight_change"], errors="coerce") * 100.0
        if "active_weight_change" in df.columns and "Active_Weight_Change" not in df.columns:
            df["Active_Weight_Change"] = pd.to_numeric(df["active_weight_change"], errors="coerce") * 100.0

        # 兜底确保两列均存在
        if "Weight_Change_Pct" not in df.columns and "Active_Weight_Change" in df.columns:
            df["Weight_Change_Pct"] = df["Active_Weight_Change"]
        if "Active_Weight_Change" not in df.columns and "Weight_Change_Pct" in df.columns:
            df["Active_Weight_Change"] = df["Weight_Change_Pct"]
        return df

    def assemble(
        self,
        extra_controls_2d: pd.DataFrame | None = None,
        restrict_to_covered_funds: bool = True,
        save_path: str | None = "data/processed/final_regression_panel_3d.csv",
    ) -> pd.DataFrame:
        keys_3d = ["MasterFundCode", "EndDate", "Industry"]
        keys_2d = ["MasterFundCode", "EndDate"]

        df_do = pd.read_csv(self.do_3d_path, dtype={"MasterFundCode": str})
        df_do = self._standardize_do_columns(df_do)

        df_past = pd.read_csv(self.say_past_3d_path, dtype={"MasterFundCode": str})
        df_fwd = pd.read_csv(self.say_fwd_3d_path, dtype={"MasterFundCode": str})

        df_ctrl = pd.DataFrame(columns=keys_2d)
        if self.ctrl_2d_path and os.path.exists(self.ctrl_2d_path):
            df_ctrl = pd.read_csv(self.ctrl_2d_path, dtype={"MasterFundCode": str})

        for df in [df_do, df_ctrl, df_past, df_fwd]:
            if not df.empty:
                df["MasterFundCode"] = df["MasterFundCode"].astype(str).str.strip().str.zfill(6)
                df["EndDate"] = df["EndDate"].astype(str).str.strip().str[:10]
                if "Industry" in df.columns:
                    df["Industry"] = df["Industry"].astype(str).str.strip()

        # 1. 样本作用域锁定：仅保留右侧文本已覆盖的基金全周期持仓
        if restrict_to_covered_funds:
            covered_funds = set(df_past["MasterFundCode"]).union(set(df_fwd["MasterFundCode"]))
            df_do = df_do[df_do["MasterFundCode"].isin(covered_funds)].copy()
            print(
                f"🎯 已锁定文本覆盖基金池：共 {len(covered_funds):,} 只基金，过滤后持仓主表 {len(df_do):,} 条观测。"
            )

        # 2. 向量化 Left Join（智能剔除同名列避免产生 _x / _y 后缀）
        panel = df_do.copy()
        if not df_ctrl.empty and len(df_ctrl.columns) > 2:
            df_ctrl = df_ctrl.drop_duplicates(subset=keys_2d)
            overlap_ctrl = [c for c in df_ctrl.columns if c in panel.columns and c not in keys_2d]
            if overlap_ctrl:
                df_ctrl = df_ctrl.drop(columns=overlap_ctrl)
            panel = panel.merge(df_ctrl, on=keys_2d, how="left")

        panel = (
            panel.merge(df_past[keys_3d + ["say_past_score"]], on=keys_3d, how="left")
            .merge(df_fwd[keys_3d + ["say_forward_score"]], on=keys_3d, how="left")
        )

        # 3. 挂载外部 2D 控制变量表（自动跳过已存在列名，防止重复合并出 _x/_y）
        if extra_controls_2d is not None and not extra_controls_2d.empty:
            ext = extra_controls_2d.copy()
            ext["MasterFundCode"] = ext["MasterFundCode"].astype(str).str.strip().str.zfill(6)
            ext["EndDate"] = ext["EndDate"].astype(str).str.strip().str[:10]
            ext = ext.drop_duplicates(subset=keys_2d)
            new_cols = [c for c in ext.columns if c not in panel.columns]
            if new_cols:
                panel = panel.merge(ext[keys_2d + new_cols], on=keys_2d, how="left")
                print(f"🔌 已成功接入外部 2D 控制变量表（新增 {len(new_cols)} 个控制变量）。")

        # 4. 生成双轨回归特征（保留 NaN 的子样本原列 + 零填充与提及哑变量）
        panel["past_mentioned"] = panel["say_past_score"].notna().astype(int)
        panel["say_past_filled"] = panel["say_past_score"].fillna(0.0)

        panel["fwd_mentioned"] = panel["say_forward_score"].notna().astype(int)
        panel["say_fwd_filled"] = panel["say_forward_score"].fillna(0.0)

        # 5. 严格按 [MasterFundCode, Industry] 排序并校验季度连续性
        panel = panel.sort_values(by=keys_3d).reset_index(drop=True)
        panel["q_idx"] = self._quarter_index(panel["EndDate"])
        grp = panel.groupby(["MasterFundCode", "Industry"])

        prev_q_idx = grp["q_idx"].shift(1)
        is_consecutive_prev = (panel["q_idx"] - prev_q_idx) == 1

        panel["say_forward_lag1"] = np.where(is_consecutive_prev, grp["say_forward_score"].shift(1), np.nan)
        panel["fwd_mentioned_lag1"] = np.where(is_consecutive_prev, grp["fwd_mentioned"].shift(1), np.nan)
        panel["say_fwd_filled_lag1"] = np.where(is_consecutive_prev, grp["say_fwd_filled"].shift(1), np.nan)

        panel["Delta_Say_Past"] = np.where(is_consecutive_prev, grp["say_past_filled"].diff(1), np.nan)
        panel["Delta_Say_Forward"] = np.where(is_consecutive_prev, grp["say_fwd_filled"].diff(1), np.nan)

        next_q_idx = grp["q_idx"].shift(-1)
        is_consecutive_next = (next_q_idx - panel["q_idx"]) == 1

        panel["weight_change_lead1"] = np.where(is_consecutive_next, grp["Weight_Change_Pct"].shift(-1), np.nan)
        panel["active_change_lead1"] = np.where(is_consecutive_next, grp["Active_Weight_Change"].shift(-1), np.nan)

        # # 6. 跨期预期偏差 & 行业层言行背离度 (Say-Do Gap)
        # panel["Gap_Expectation"] = panel["say_past_score"] - panel["say_forward_lag1"]

        # # 标准化后的事前展望 vs 下期主动调仓偏离度（供回测与经济后果回归使用）
        # s_std = panel.groupby("EndDate")["say_fwd_filled"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
        # d_std = panel.groupby("EndDate")["active_change_lead1"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
        # panel["say_do_gap"] = np.where(panel["active_change_lead1"].notna(), np.abs(s_std - d_std), np.nan)



        # 6. 跨期预期偏差 & 双轨无前视偏差言行背离度 (Say-Do Gap)
        panel["Gap_Expectation"] = panel["say_past_score"] - panel["say_forward_lag1"]

        # 标准化当期实际主动调仓 Active_Weight_Change_t
        do_t_std = panel.groupby("EndDate")["Active_Weight_Change"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        # (a) 事后归因背离度 (Past Gap_t): |Z(Say_Past_t) - Z(Active_Do_t)| —— 在 t 期财报披露日即可实时计算
        say_past_std = panel.groupby("EndDate")["say_past_filled"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        panel["say_do_gap_past"] = np.where(
            panel["Active_Weight_Change"].notna(), np.abs(say_past_std - do_t_std), np.nan
        )

        # (b) 事前承诺背离度 (Promise Gap_t): |Z(Say_Forward_{t-1}) - Z(Active_Do_t)| —— 检验上期承诺在本期是否兑现（在 t 期披露日 100% 已知无未来函数）
        say_fwd_lag_std = panel.groupby("EndDate")["say_fwd_filled_lag1"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        panel["say_do_gap_promise"] = np.where(
            panel["say_fwd_filled_lag1"].notna() & panel["Active_Weight_Change"].notna(),
            np.abs(say_fwd_lag_std - do_t_std),
            np.nan,
        )

        # 默认主回测信号锁定为最具核心故事辨识度的【事前承诺背离度】
        panel["say_do_gap"] = panel["say_do_gap_promise"]


        panel = panel.drop(columns=["q_idx"]).sort_values(by=keys_3d).reset_index(drop=True)

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            panel.to_csv(save_path, index=False, encoding="utf-8-sig")
            print(f"\n🎉 最终 3D 回归长面板组装完成 -> {save_path}")
            print(f"   - 总观测行数: {len(panel):,} 行（覆盖 {panel['MasterFundCode'].nunique():,} 只基金）")
            print(f"   - 事后归因有效样本 (say_past_score 非空): {panel['say_past_score'].notna().sum():,} 条")
            print(f"   - 事前展望有效样本 (say_forward_score 非空): {panel['say_forward_score'].notna().sum():,} 条")
            print(f"   - 跨期预测有效样本 (say_forward_lag1 非空): {panel['say_forward_lag1'].notna().sum():,} 条")

        return panel


if __name__ == "__main__":
    assembler = PanelAssembler()
    df_final = assembler.assemble(
        extra_controls_2d=None,
        restrict_to_covered_funds=True,
        save_path="data/processed/final_regression_panel_3d.csv",
    )
    valid_preview = df_final[df_final["say_past_score"].notna() | df_final["say_forward_score"].notna()]
    cols_to_show = [
        "MasterFundCode", "EndDate", "Industry", "Weight_Change_Pct",
        "Active_Weight_Change", "say_past_score", "say_forward_score", "say_do_gap"
    ]
    print("\n--- 最终回归长面板有效 Say 样本预览 ---")
    print(valid_preview[cols_to_show].head(15).to_string(index=False))
