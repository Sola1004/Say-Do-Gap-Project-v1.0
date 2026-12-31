import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

class SayDoPortfolioBacktester:
    """
    v2.6 Say-Do Gap 零前视偏差量化投资组合分层回测引擎：
    1. 支持双轨信号回测：
       - promise: 事前承诺背离度 |Z(Say_Forward_{t-1}) - Z(Active_Do_t)|（检验“言行兑现能力”）
       - past:    事后归因背离度 |Z(Say_Past_t) - Z(Active_Do_t)|（检验“复盘诚实度”）
    2. 在 t 期财报披露截止日后建仓（03-31 -> 5~8月; 06-30 -> 9~10月; 09-30 -> 11~次年3月; 12-31 -> 次年4月），100% 无未来函数；
    3. 自动导出五分位月度净值表、绩效指标三线表及高清累计净值曲线对比图。
    """

    HOLDING_MONTH_SCHEDULE = {
        "03-31": (5, 6, 7, 8),
        "06-30": (9, 10),
        "09-30": (11, 12, 1, 2, 3),
        "12-31": (4,),
    }

    def __init__(
        self,
        panel_path: str = "data/processed/final_regression_panel_3d.csv",
        nav_month_dir: str = "data/raw/quantitative_market/基金月净值文件153204648",
        wind_clean_dir: str = "data/processed/wind_clean",
        output_dir: str = "data/processed/backtest_results",
        fig_dir: str = "visualization/report_v2",
    ):
        self.panel_path = panel_path
        self.nav_month_dir = nav_month_dir
        self.wind_clean_dir = wind_clean_dir
        self.output_dir = output_dir
        self.fig_dir = fig_dir
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.fig_dir, exist_ok=True)

    def _load_monthly_fund_returns(self, valid_funds: set[str]) -> pd.DataFrame:
        dfs = []
        for fp in sorted(glob.glob(os.path.join(self.nav_month_dir, "*.csv"))):
            df_part = pd.read_csv(
                fp,
                usecols=["Symbol", "TradingMonth", "ReturnAccumulativeNAV"],
                dtype={"Symbol": str, "TradingMonth": str},
                low_memory=False,
            )
            df_part["MasterFundCode"] = (
                df_part["Symbol"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
            )
            df_part = df_part[df_part["MasterFundCode"].isin(valid_funds)].copy()
            dfs.append(df_part)

        df_m = pd.concat(dfs, ignore_index=True)
        df_m["TradingMonth"] = df_m["TradingMonth"].str.strip()
        df_m["ret_m"] = pd.to_numeric(df_m["ReturnAccumulativeNAV"], errors="coerce")
        df_m = df_m.dropna(subset=["ret_m"]).drop_duplicates(subset=["MasterFundCode", "TradingMonth"])
        return df_m[["MasterFundCode", "TradingMonth", "ret_m"]]

    def _compute_fund_level_gap_signal(self, signal_mode: str = "promise") -> pd.DataFrame:
        df = pd.read_csv(self.panel_path, dtype={"MasterFundCode": str})
        df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)

        col_map = {
            "promise": "say_do_gap_promise",
            "past": "say_do_gap_past",
        }
        target_col = col_map.get(signal_mode, "say_do_gap")
        if target_col not in df.columns:
            target_col = "say_do_gap"

        # 重点聚焦基金实际配置或提及过的核心行业，过滤双方均为零的无关行业噪音
        active_mask = (
            (df.get("Weight_Pct", 0) > 0)
            | (df.get("Prev_Weight_Pct", 0) > 0)
            | (df.get("fwd_mentioned_lag1", 0) == 1)
            | (df.get("past_mentioned", 0) == 1)
        )
        sub = df[active_mask].dropna(subset=[target_col]).copy()

        # 核心优化：按行业持仓重心加权（当期权重 + 上期权重 + 5%提及基础权重），避免 1% 边缘仓位稀释主战场背离度
        w_curr = pd.to_numeric(sub.get("Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        w_prev = pd.to_numeric(sub.get("Prev_Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        sub["focus_weight"] = w_curr + w_prev + 5.0
        sub["weighted_gap_num"] = sub[target_col] * sub["focus_weight"]

        agg_dict = {"weighted_gap_num": "sum", "focus_weight": "sum"}
        if "TotalTNA" in sub.columns:
            agg_dict["TotalTNA"] = "first"

        signal_2d = sub.groupby(["MasterFundCode", "EndDate"], as_index=False).agg(agg_dict)
        signal_2d["gap_signal"] = signal_2d["weighted_gap_num"] / signal_2d["focus_weight"]
        keep_cols = ["MasterFundCode", "EndDate", "gap_signal"] + (["TotalTNA"] if "TotalTNA" in signal_2d.columns else [])
        return signal_2d[keep_cols]

    def _expand_signal_to_holding_months(self, signal_2d: pd.DataFrame) -> pd.DataFrame:
        records = []
        for end_date, grp in signal_2d.groupby("EndDate"):
            year = int(end_date[:4])
            md = end_date[5:]
            hold_months = self.HOLDING_MONTH_SCHEDULE.get(md, ())
            if not hold_months or len(grp) < 10:
                continue

            grp = grp.copy()
            grp["quintile"] = pd.qcut(
                grp["gap_signal"].rank(method="first"),
                q=5,
                labels=["Q1_言行一致", "Q2", "Q3", "Q4", "Q5_严重背离"],
            )

            for m in hold_months:
                hold_year = year + 1 if (md in ("09-30", "12-31") and m <= 4) else year
                ym = f"{hold_year:04d}-{m:02d}"
                sub = grp[["MasterFundCode", "quintile"]].copy()
                sub["TotalTNA"] = grp["TotalTNA"] if "TotalTNA" in grp.columns else 1.0
                sub["TradingMonth"] = ym
                records.append(sub)

        return pd.concat(records, ignore_index=True)

    @staticmethod
    def _calc_perf_metrics(ret_series: pd.Series, rf_annual: float = 0.02, bench_ret: pd.Series | None = None) -> dict:
        r = ret_series.dropna()
        if len(r) == 0:
            return {}
        n_months = len(r)
        cum_ret = (1.0 + r).prod() - 1.0
        ann_ret = (1.0 + r).prod() ** (12.0 / n_months) - 1.0
        ann_vol = r.std() * np.sqrt(12.0)
        sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 0 else np.nan

        nav = (1.0 + r).cumprod()
        peak = nav.cummax()
        max_dd = ((nav - peak) / peak).min()
        win_rate = (r > 0).mean()

        ir = np.nan
        if bench_ret is not None:
            active_r = (r - bench_ret.reindex(r.index)).dropna()
            if len(active_r) > 1 and active_r.std() > 0:
                ir = (active_r.mean() * 12.0) / (active_r.std() * np.sqrt(12.0))

        return {
            "样本月数": n_months,
            "累计收益率(%)": round(cum_ret * 100, 2),
            "年化收益率(%)": round(ann_ret * 100, 2),
            "年化波动率(%)": round(ann_vol * 100, 2),
            "夏普比率": round(sharpe, 3),
            "最大回撤(%)": round(max_dd * 100, 2),
            "信息比率(IR)": round(ir, 3) if not np.isnan(ir) else np.nan,
            "月度胜率(%)": round(win_rate * 100, 2),
        }

    def _plot_nav_curves(self, nav_df: pd.DataFrame, tag: str):
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=180)
        plot_cols = [
            ("Q1_言行一致", "#D9381E", 2.3, "-"),
            ("Q3", "#7F8C8D", 1.3, "--"),
            ("Q5_严重背离", "#2E86C1", 2.0, "-"),
            ("基准_偏股基金", "#27AE60", 1.8, "-."),
            ("基准_沪深300", "#95A5A6", 1.5, ":"),
        ]
        for col, color, lw, ls in plot_cols:
            if col in nav_df.columns:
                ax.plot(nav_df.index, nav_df[col], label=col, color=color, linewidth=lw, linestyle=ls)

        ax.set_title(f"Say-Do Gap 分层投资组合累计净值曲线 ({tag})", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("累计净值 (初始 = 1.0)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", frameon=True, fontsize=9.5)

        step = max(1, len(nav_df) // 12)
        ax.set_xticks(range(0, len(nav_df), step))
        ax.set_xticklabels(nav_df.index[::step], rotation=30, ha="right", fontsize=9)

        plt.tight_layout()
        fig_path = os.path.join(self.fig_dir, f"backtest_nav_{tag}.png")
        plt.savefig(fig_path)
        plt.close(fig)
        print(f"🖼️ 高清净值走势图已保存 -> {fig_path}")

    def run_backtest(self, weighting: str = "equal", signal_mode: str = "promise"):
        tag = f"{signal_mode}_{weighting}"
        print("=" * 65)
        print(f"📈 启动 Say-Do Gap 五分位回测 | 信号: {signal_mode} | 加权: {weighting}")
        print("=" * 65)

        signal_2d = self._compute_fund_level_gap_signal(signal_mode=signal_mode)
        hold_schedule = self._expand_signal_to_holding_months(signal_2d)
        valid_funds = set(hold_schedule["MasterFundCode"].unique())

        df_m_ret = self._load_monthly_fund_returns(valid_funds)
        merged = hold_schedule.merge(df_m_ret, on=["MasterFundCode", "TradingMonth"], how="inner")

        if weighting == "value" and "TotalTNA" in merged.columns:
            merged["w"] = merged["TotalTNA"].fillna(0.0)
            merged["w_ret"] = merged["w"] * merged["ret_m"]
            port_m = (
                merged.groupby(["TradingMonth", "quintile"], observed=False)
                .apply(lambda g: g["w_ret"].sum() / g["w"].sum() if g["w"].sum() > 0 else g["ret_m"].mean())
                .unstack("quintile")
            )
        else:
            port_m = (
                merged.groupby(["TradingMonth", "quintile"], observed=False)["ret_m"]
                .mean()
                .unstack("quintile")
            )

        port_m = port_m.sort_index()
        port_m["LS_Q1_minus_Q5"] = port_m["Q1_言行一致"] - port_m["Q5_严重背离"]

        bench_fp = os.path.join(self.wind_clean_dir, "market_benchmark_monthly.csv")
        if os.path.exists(bench_fp):
            df_b = pd.read_csv(bench_fp)
            b_piv = df_b.pivot(index="year_month", columns="index_name", values="mkt_ret_m")
            for b_col in ["偏股基金", "沪深300"]:
                if b_col in b_piv.columns:
                    port_m[f"基准_{b_col}"] = b_piv[b_col].reindex(port_m.index)

        nav_df = (1.0 + port_m.fillna(0.0)).cumprod()
        nav_out = os.path.join(self.output_dir, f"quintile_monthly_nav_{tag}.csv")
        nav_df.to_csv(nav_out, encoding="utf-8-sig")

        bench_ref = port_m["基准_偏股基金"] if "基准_偏股基金" in port_m.columns else None
        summary_rows = []
        for col in port_m.columns:
            metrics = self._calc_perf_metrics(port_m[col], bench_ret=bench_ref if col != "基准_偏股基金" else None)
            metrics["组合名称"] = col
            summary_rows.append(metrics)

        summary_df = pd.DataFrame(summary_rows).set_index("组合名称")
        sum_out = os.path.join(self.output_dir, f"quintile_performance_summary_{tag}.csv")
        summary_df.to_csv(sum_out, encoding="utf-8-sig")

        self._plot_nav_curves(nav_df, tag)

        print(f"\n🏆 五分位组合绩效总表 ({tag}):")
        print(summary_df.to_string())
        return nav_df, summary_df

if __name__ == "__main__":
    if os.path.exists("data/processed/final_regression_panel_3d.csv"):
        bt = SayDoPortfolioBacktester()
        bt.run_backtest(weighting="equal", signal_mode="promise")
        bt.run_backtest(weighting="equal", signal_mode="past")