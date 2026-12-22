import os
import numpy as np
import pandas as pd


class TimeDecayAligner:
    """
    v2.0 时间衰减与 4D -> 3D 降维对齐器（放置于 right_branch/time_decay_aligner.py）：
    1. 支持两种滞后天数来源：
       - 默认：依据证监会法定信息披露期限映射典型滞后天数（季报21天、半年报55天、年报85天）。
       - 可选：传入外部真实公告日表（包含 MasterFundCode, EndDate, ReportTypeID, DeclareDate），精确计算自然日差。
    2. 仅在同一报告窗口 [MasterFundCode, EndDate, Industry] 内部进行归一化指数衰减加权（绝不跨季度滚动污染增量回归）。
    3. 严格保留 NaN：未提及的行业/维度绝不填充 0，确保下游 Left Join 持仓主表后可直接做子样本回归。
    """

    # 证监会法定信息披露期限对应的典型滞后自然日（基准参数）
    REGULATORY_LAG_DAYS = {
        1: 21.0,  # 第一季度报告（15个工作日 ≈ 21自然日）
        2: 21.0,  # 第二季度报告（15个工作日 ≈ 21自然日）
        3: 21.0,  # 第三季度报告（15个工作日 ≈ 21自然日）
        4: 21.0,  # 第四季度报告（15个工作日 ≈ 21自然日）
        5: 55.0,  # 半年度报告（2个月内 ≈ 55自然日）
        6: 85.0,  # 年度报告（3个月内 ≈ 85自然日）
        7: 30.0,  # 其他周期默认兜底
    }

    def __init__(
        self,
        input_4d_dir: str = "data/intermediate/say_factors_4d",
        output_3d_dir: str = "data/intermediate/say_factors_3d",
        half_life_days: float = 45.0,
    ):
        self.input_4d_dir = input_4d_dir
        self.output_3d_dir = output_3d_dir
        self.half_life_days = half_life_days

    def _compute_decay_weight(
        self,
        df: pd.DataFrame,
        declare_date_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        """向量化计算每行记录的指数衰减权重 w = exp(-ln(2) / half_life * delta_t)"""
        if declare_date_df is not None and not declare_date_df.empty:
            # 若提供了真实公告日表，按 3-Keys 关联并计算精确自然日差
            df_merged = df.merge(
                declare_date_df[["MasterFundCode", "EndDate", "ReportTypeID", "DeclareDate"]],
                on=["MasterFundCode", "EndDate", "ReportTypeID"],
                how="left",
            )
            delta_t = (
                pd.to_datetime(df_merged["DeclareDate"]) - pd.to_datetime(df_merged["EndDate"])
            ).dt.days
            # 缺失真实公告日的个别行用证监会法定天数兜底
            fallback_t = df_merged["ReportTypeID"].map(self.REGULATORY_LAG_DAYS).fillna(30.0)
            delta_t = delta_t.fillna(fallback_t).clip(lower=0.0)
        else:
            # 直接使用证监会法定披露滞后天数映射
            delta_t = df["ReportTypeID"].map(self.REGULATORY_LAG_DAYS).fillna(30.0)

        decay_lambda = np.log(2) / self.half_life_days
        return np.exp(-decay_lambda * delta_t)

    def _aggregate_4d_to_3d(
        self,
        df_4d: pd.DataFrame,
        score_col: str,
        mode: str = "decay_weighted",
        declare_date_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        核心降维方法：将 4D [MasterFundCode, EndDate, ReportTypeID, Industry] 聚合为 3D [MasterFundCode, EndDate, Industry]
        支持三种稳健性模式：
        - 'decay_weighted': 主回归默认，同一报告期内按公告滞后天数归一化指数衰减加权平均
        - 'quarterly_only': 稳健性检验1，仅保留季报 (ReportTypeID in [1,2,3,4])，剔除半年报和年报
        - 'latest_wins'   : 稳健性检验2，同一报告期内按 ReportTypeID 升序取最新披露（如 HY 覆盖 Q2）
        """
        keys_3d = ["MasterFundCode", "EndDate", "Industry"]
        if df_4d.empty:
            return pd.DataFrame(columns=keys_3d + [score_col])

        df = df_4d.copy()
        df["MasterFundCode"] = df["MasterFundCode"].astype(str).str.zfill(6)
        df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
        df = df.dropna(subset=[score_col]).reset_index(drop=True)

        if mode == "quarterly_only":
            df = df[df["ReportTypeID"].isin([1, 2, 3, 4])].reset_index(drop=True)
            return df[keys_3d + [score_col]]

        if mode == "latest_wins":
            # 同一报告期按 ReportTypeID 升序排列（5 > 2, 6 > 4），保留最后披露的一份
            df_latest = (
                df.sort_values(keys_3d + ["ReportTypeID"])
                .drop_duplicates(subset=keys_3d, keep="last")
                .reset_index(drop=True)
            )
            return df_latest[keys_3d + [score_col]]

        # 默认主回归模式：'decay_weighted'（同窗口归一化指数衰减加权平均）
        df["decay_w"] = self._compute_decay_weight(df, declare_date_df=declare_date_df)
        df["weighted_val"] = df[score_col] * df["decay_w"]

        # 向量化分组求和（min_count=1 确保全缺失时严格保持 NaN 而非 0）
        df_3d = df.groupby(keys_3d, as_index=False).agg(
            num=("weighted_val", lambda s: s.sum(min_count=1)),
            den=("decay_w", lambda s: s.sum(min_count=1)),
        )
        df_3d[score_col] = df_3d["num"] / df_3d["den"]

        return df_3d[keys_3d + [score_col]].sort_values(keys_3d).reset_index(drop=True)

    def run_alignment(
        self,
        mode: str = "decay_weighted",
        declare_date_df: pd.DataFrame | None = None,
        save: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """一键读取 4D 原子因子表，执行时间衰减降维并输出 3D 面板因子表"""
        past_4d_path = os.path.join(self.input_4d_dir, "factor_say_past_4d.csv")
        fwd_4d_path = os.path.join(self.input_4d_dir, "factor_say_forward_4d.csv")

        df_past_4d = pd.read_csv(past_4d_path, dtype={"MasterFundCode": str})
        df_fwd_4d = pd.read_csv(fwd_4d_path, dtype={"MasterFundCode": str})

        df_past_3d = self._aggregate_4d_to_3d(
            df_past_4d, score_col="say_past_score", mode=mode, declare_date_df=declare_date_df
        )
        df_fwd_3d = self._aggregate_4d_to_3d(
            df_fwd_4d, score_col="say_forward_score", mode=mode, declare_date_df=declare_date_df
        )

        if save:
            os.makedirs(self.output_3d_dir, exist_ok=True)
            past_3d_path = os.path.join(self.output_3d_dir, f"factor_say_past_3d_{mode}.csv")
            fwd_3d_path = os.path.join(self.output_3d_dir, f"factor_say_forward_3d_{mode}.csv")
            df_past_3d.to_csv(past_3d_path, index=False, encoding="utf-8-sig")
            df_fwd_3d.to_csv(fwd_3d_path, index=False, encoding="utf-8-sig")
            print(f"✅ 4D -> 3D 时间衰减降维完成 (模式: {mode}, 半衰期: {self.half_life_days}天)：")
            print(f"   1. 事后归因 3D 表 -> {past_3d_path} (样本量: {len(df_past_3d)})")
            print(f"   2. 事前展望 3D 表 -> {fwd_3d_path} (样本量: {len(df_fwd_3d)})")

        return df_past_3d, df_fwd_3d


if __name__ == "__main__":
    aligner = TimeDecayAligner(
        input_4d_dir="data/intermediate/say_factors_4d",
        output_3d_dir="data/intermediate/say_factors_3d",
        half_life_days=45.0,
    )
    df_past_3d, df_fwd_3d = aligner.run_alignment(mode="decay_weighted")
    print("\n--- 3D 事后归因因子预览 ---")
    print(df_past_3d.head(10))
    print("\n--- 3D 事前展望因子预览 ---")
    print(df_fwd_3d.head(10))
