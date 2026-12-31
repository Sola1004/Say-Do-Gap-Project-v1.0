import glob
import os
import numpy as np
import pandas as pd


class FundControlsBuilder:
    """
    v2.6 基金层面扩展控制变量、超额业绩、宏观变量与真实公告日构建器：
    1. 锁定【基金月净值文件153204648】（2015-01 ~ 2026-08，0%缺失）为主力收益率来源，
       辅以【基金净值表现表154254354】提取季度波动率 NAVGrowthSTDEV；
    2. 计算 FundSize、当期/滞后/未来季度收益率、相对偏股基金指数/沪深300超额收益（Alpha）、
       严格连续性校验的季度净资金流（Net_Flow / Lead_Net_Flow）、基金年龄、机构持有占比与真实公告日；
    3. 合并 Wind 外部市场基准与宏观控制变量（10年期国债、3个月SHIBOR、制造业PMI）。
    """

    REPORT_PRIORITY_MAP = {6: 4, 5: 3, 4: 2, 2: 2, 1: 1, 3: 1}
    STANDARD_Q_ENDS = ("03-31", "06-30", "09-30", "12-31")

    def __init__(
        self,
        base_raw_dir: str = "data/raw/quantitative_market",
        wind_clean_dir: str = "data/processed/wind_clean",
        universe_xlsx: str = "data/external/target_active_equity_funds_clean.xlsx",
    ):
        self.base_raw_dir = base_raw_dir
        self.wind_clean_dir = wind_clean_dir
        self.universe_xlsx = universe_xlsx
        self.dirs = {
            "class_info": os.path.join(base_raw_dir, "基金份额类别信息表154343939"),
            "main_info": os.path.join(base_raw_dir, "基金主体信息表154404889"),
            "fin_idx": os.path.join(base_raw_dir, "基金财务指标表154120377"),
            "nav_month": os.path.join(base_raw_dir, "基金月净值文件153204648"),
            "nav_perf": os.path.join(base_raw_dir, "基金净值表现表154254354"),
            "holder": os.path.join(base_raw_dir, "持有人结构文件153709225"),
            "declare": os.path.join(base_raw_dir, "基金公告日期154420862"),
        }

    @staticmethod
    def _read_folder_csvs(folder_path: str, usecols: list[str] | None = None) -> pd.DataFrame:
        if not os.path.exists(folder_path):
            print(f"⚠️ 目录不存在，跳过: {folder_path}")
            return pd.DataFrame()
        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
        if not csv_files:
            return pd.DataFrame()

        dfs = []
        for fp in csv_files:
            for enc in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
                try:
                    df_part = pd.read_csv(fp, usecols=usecols, encoding=enc, low_memory=False)
                    dfs.append(df_part)
                    break
                except Exception:
                    continue
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    @staticmethod
    def _clean_code(s: pd.Series) -> pd.Series:
        return (
            s.astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(6)
        )

    @staticmethod
    def _winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
        if s.dropna().empty:
            return s
        lo, hi = s.quantile([lower, upper])
        return s.clip(lower=lo, upper=hi)

    def _load_universe_codes(self, target_funds: list[str] | None = None) -> set[str]:
        if target_funds:
            return {str(f).strip().zfill(6) for f in target_funds}
        if os.path.exists(self.universe_xlsx):
            df_u = pd.read_excel(self.universe_xlsx, dtype=str)
            if "master_code" in df_u.columns:
                codes = set(df_u["master_code"].dropna().str.strip().str.zfill(6).unique())
                print(f"🎯 加载全市场主动权益基金全集过滤名单: {len(codes):,} 只")
                return codes
        return set()

    def _build_symbol_to_master_map(self) -> pd.DataFrame:
        maps = []
        for key in ["class_info", "fin_idx"]:
            df_part = self._read_folder_csvs(self.dirs[key], usecols=["Symbol", "MasterFundCode"])
            if not df_part.empty:
                maps.append(df_part.dropna(subset=["Symbol", "MasterFundCode"]))

        if not maps:
            return pd.DataFrame(columns=["Symbol", "MasterFundCode"])

        df = pd.concat(maps, ignore_index=True)
        df["Symbol"] = self._clean_code(df["Symbol"])
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        df_self = pd.DataFrame({
            "Symbol": df["MasterFundCode"].unique(),
            "MasterFundCode": df["MasterFundCode"].unique(),
        })
        df = pd.concat([df_self, df], ignore_index=True)
        return df.drop_duplicates(subset=["Symbol"], keep="first").reset_index(drop=True)

    def extract_declare_dates(self, universe_set: set[str]) -> pd.DataFrame:
        df = self._read_folder_csvs(
            self.dirs["declare"],
            usecols=["MasterFundCode", "ReportTypeID", "EndDate", "DeclareDate"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "ReportTypeID", "DeclareDate"])

        df = df.dropna(subset=["MasterFundCode", "EndDate", "DeclareDate"]).copy()
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        if universe_set:
            df = df[df["MasterFundCode"].isin(universe_set)].copy()

        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df = df[df["ReportTypeID"].isin([1, 2, 3, 4, 5, 6])].copy()
        df["ReportTypeID"] = df["ReportTypeID"].astype(int)
        df["EndDate"] = df["EndDate"].astype(str).str.strip().str[:10]
        df["DeclareDate"] = df["DeclareDate"].astype(str).str.strip().str[:10]
        df = df[df["EndDate"].str[5:].isin(self.STANDARD_Q_ENDS)].copy()

        return (
            df.sort_values(["MasterFundCode", "EndDate", "ReportTypeID", "DeclareDate"])
            .drop_duplicates(subset=["MasterFundCode", "EndDate", "ReportTypeID"], keep="first")
            .reset_index(drop=True)
        )

    def _extract_size_panel(self, universe_set: set[str]) -> pd.DataFrame:
        df = self._read_folder_csvs(
            self.dirs["fin_idx"],
            usecols=["MasterFundCode", "Symbol", "ReportTypeID", "EndDate", "TotalTNA"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "TotalTNA", "FundSize"])

        df = df.dropna(subset=["MasterFundCode", "EndDate", "TotalTNA"]).copy()
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        if universe_set:
            df = df[df["MasterFundCode"].isin(universe_set)].copy()

        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip().str[:10]
        df = df[df["EndDate"].str[5:].isin(self.STANDARD_Q_ENDS)].copy()
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df["TotalTNA"] = pd.to_numeric(df["TotalTNA"], errors="coerce")
        df = df[df["TotalTNA"] > 0].copy()

        df["Priority"] = df["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
        df["Max_Priority"] = df.groupby(["MasterFundCode", "EndDate"])["Priority"].transform("max")
        df = df[df["Priority"] == df["Max_Priority"]].copy()

        df = df.drop_duplicates(subset=["MasterFundCode", "EndDate", "Symbol"])
        size_df = (
            df.groupby(["MasterFundCode", "EndDate"], as_index=False)["TotalTNA"]
            .sum()
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        size_df["FundSize"] = np.log(size_df["TotalTNA"])
        return size_df

    def _extract_inst_hold_panel(self, sym_map: pd.DataFrame, universe_set: set[str]) -> pd.DataFrame:
        df = self._read_folder_csvs(
            self.dirs["holder"],
            usecols=["Symbol", "ReportTypeID", "EndDate", "InstitutionShares", "IndividualShares"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Inst_Hold"])

        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip().str[:10]
        df = df[df["EndDate"].str[5:].isin(self.STANDARD_Q_ENDS)].copy()
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df["InstitutionShares"] = pd.to_numeric(df["InstitutionShares"], errors="coerce").fillna(0.0)
        df["IndividualShares"] = pd.to_numeric(df["IndividualShares"], errors="coerce").fillna(0.0)
        df["Total_Class_Shares"] = df["InstitutionShares"] + df["IndividualShares"]
        df = df[df["Total_Class_Shares"] > 0].copy()

        df = df.merge(sym_map, on="Symbol", how="inner")
        if universe_set:
            df = df[df["MasterFundCode"].isin(universe_set)].copy()

        df["Priority"] = df["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
        df["Max_Priority"] = df.groupby(["MasterFundCode", "EndDate"])["Priority"].transform("max")
        df = df[df["Priority"] == df["Max_Priority"]].copy()
        df = df.drop_duplicates(subset=["MasterFundCode", "EndDate", "Symbol"])

        agg_df = (
            df.groupby(["MasterFundCode", "EndDate"], as_index=False)
            .agg(Sum_Inst=("InstitutionShares", "sum"), Sum_Total=("Total_Class_Shares", "sum"))
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        agg_df["Inst_Hold"] = (agg_df["Sum_Inst"] / agg_df["Sum_Total"]) * 100.0
        return agg_df[["MasterFundCode", "EndDate", "Inst_Hold"]]

    def _extract_return_panel(self, sym_map: pd.DataFrame, universe_set: set[str]) -> pd.DataFrame:
        """主力采用【基金月净值文件153204648】（0%缺失）复利计算季度收益率，并用净值表现表补充季度波动率"""
        df_m = self._read_folder_csvs(
            self.dirs["nav_month"],
            usecols=["Symbol", "TradingMonth", "ReturnAccumulativeNAV"],
        )
        res_q = pd.DataFrame(columns=["MasterFundCode", "EndDate", "Fund_Quarter_Return"])
        if not df_m.empty:
            df_m["Symbol"] = self._clean_code(df_m["Symbol"])
            df_m = df_m.merge(sym_map, on="Symbol", how="inner")
            if universe_set:
                df_m = df_m[df_m["MasterFundCode"].isin(universe_set)].copy()

            df_m["Is_Main_Share"] = (df_m["Symbol"] == df_m["MasterFundCode"]).astype(int)
            df_m = (
                df_m.sort_values(["MasterFundCode", "TradingMonth", "Is_Main_Share"], ascending=[True, True, False])
                .drop_duplicates(subset=["MasterFundCode", "TradingMonth"], keep="first")
                .copy()
            )
            df_m["ReturnAccumulativeNAV"] = pd.to_numeric(df_m["ReturnAccumulativeNAV"], errors="coerce")
            df_m = df_m.dropna(subset=["TradingMonth", "ReturnAccumulativeNAV"]).copy()

            dt = pd.to_datetime(df_m["TradingMonth"].str.strip() + "-01", errors="coerce")
            df_m["EndDate"] = (dt + pd.offsets.QuarterEnd(0)).dt.strftime("%Y-%m-%d")
            df_m["Gross_Ret"] = 1.0 + df_m["ReturnAccumulativeNAV"]

            q_agg = df_m.groupby(["MasterFundCode", "EndDate"], as_index=False).agg(
                Gross_Prod=("Gross_Ret", "prod"),
                Month_Cnt=("Gross_Ret", "count"),
            )
            q_agg["Fund_Quarter_Return"] = q_agg["Gross_Prod"] - 1.0
            res_q = q_agg[["MasterFundCode", "EndDate", "Fund_Quarter_Return"]].copy()

        # 从基金净值表现表补充季度日净值波动率 (NAVGrowthSTDEV) 及极少数缺口兜底
        df_p = self._read_folder_csvs(
            self.dirs["nav_perf"],
            usecols=["Symbol", "EndDate", "Stage", "NAVGrowth", "NAVGrowthSTDEV"],
        )
        if not df_p.empty:
            df_p = df_p[df_p["Stage"].astype(str).str.strip() == "过去三个月"].copy()
            df_p["Symbol"] = self._clean_code(df_p["Symbol"])
            df_p["EndDate"] = df_p["EndDate"].astype(str).str.strip().str[:10]
            df_p = df_p[df_p["EndDate"].str[5:].isin(self.STANDARD_Q_ENDS)].copy()
            df_p["Fallback_Ret"] = pd.to_numeric(df_p["NAVGrowth"], errors="coerce") / 100.0
            df_p["Fund_Quarter_Vol"] = pd.to_numeric(df_p["NAVGrowthSTDEV"], errors="coerce") / 100.0

            df_p = df_p.merge(sym_map, on="Symbol", how="inner")
            if universe_set:
                df_p = df_p[df_p["MasterFundCode"].isin(universe_set)].copy()

            df_p["Is_Main_Share"] = (df_p["Symbol"] == df_p["MasterFundCode"]).astype(int)
            df_p = (
                df_p.sort_values(["MasterFundCode", "EndDate", "Is_Main_Share"], ascending=[True, True, False])
                .drop_duplicates(subset=["MasterFundCode", "EndDate"], keep="first")
                [["MasterFundCode", "EndDate", "Fallback_Ret", "Fund_Quarter_Vol"]]
                .copy()
            )
            res_q = res_q.merge(df_p, on=["MasterFundCode", "EndDate"], how="outer")
            res_q["Fund_Quarter_Return"] = res_q["Fund_Quarter_Return"].fillna(res_q["Fallback_Ret"])
            res_q = res_q.drop(columns=["Fallback_Ret"])
        else:
            res_q["Fund_Quarter_Vol"] = np.nan

        return res_q.sort_values(["MasterFundCode", "EndDate"]).reset_index(drop=True)

    def _extract_main_info(self, universe_set: set[str]) -> pd.DataFrame:
        df = self._read_folder_csvs(
            self.dirs["main_info"],
            usecols=["MasterFundCode", "InceptionDate", "ManagementFee", "IsActiveOrPassive"],
        )
        if not df.empty:
            df = df.dropna(subset=["MasterFundCode"]).copy()
            df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
            df = df.drop_duplicates(subset=["MasterFundCode"]).reset_index(drop=True)
        else:
            df = pd.DataFrame(columns=["MasterFundCode", "InceptionDate", "ManagementFee", "IsActiveOrPassive"])

        df_cls = self._read_folder_csvs(self.dirs["class_info"], usecols=["MasterFundCode", "InceptionDate"])
        if not df_cls.empty:
            df_cls = df_cls.dropna(subset=["MasterFundCode", "InceptionDate"]).copy()
            df_cls["MasterFundCode"] = self._clean_code(df_cls["MasterFundCode"])
            df_cls = (
                df_cls.sort_values(["MasterFundCode", "InceptionDate"])
                .drop_duplicates(subset=["MasterFundCode"], keep="first")
                .rename(columns={"InceptionDate": "Fallback_InceptionDate"})
            )
            df = df.merge(df_cls, on="MasterFundCode", how="outer")
            df["InceptionDate"] = df["InceptionDate"].fillna(df["Fallback_InceptionDate"])
            df = df.drop(columns=["Fallback_InceptionDate"])

        if universe_set:
            df = df[df["MasterFundCode"].isin(universe_set)].copy()
        return df.reset_index(drop=True)

    def _load_wind_macro_and_benchmarks(self) -> pd.DataFrame:
        """合成季度级市场基准收益率（偏股基金指数、沪深300）与宏观利率/PMI 控制变量"""
        bench_fp = os.path.join(self.wind_clean_dir, "market_benchmark_monthly.csv")
        macro_fp = os.path.join(self.wind_clean_dir, "macro_controls_monthly.csv")
        if not (os.path.exists(bench_fp) and os.path.exists(macro_fp)):
            print("⚠️ 未检测到 Wind 清洗后的基准与宏观文件，跳过外部宏观合并。")
            return pd.DataFrame()

        df_b = pd.read_csv(bench_fp)
        df_b["dt"] = pd.to_datetime(df_b["trade_date"])
        df_b["EndDate"] = (df_b["dt"] + pd.offsets.QuarterEnd(0)).dt.strftime("%Y-%m-%d")

        q_bench = (
            df_b.groupby(["index_name", "EndDate"], as_index=False)["mkt_ret_m"]
            .apply(lambda s: (1.0 + s.fillna(0.0)).prod() - 1.0)
            .pivot(index="EndDate", columns="index_name", values="mkt_ret_m")
            .reset_index()
        )
        col_rename = {"偏股基金": "Bench_Ret_PG", "沪深300": "Bench_Ret_HS300", "中证800": "Bench_Ret_ZZ800"}
        q_bench = q_bench.rename(columns=col_rename)

        df_m = pd.read_csv(macro_fp)
        df_m["dt"] = pd.to_datetime(df_m["date"])
        df_m["EndDate"] = (df_m["dt"] + pd.offsets.QuarterEnd(0)).dt.strftime("%Y-%m-%d")
        q_macro = (
            df_m.sort_values("date")
            .drop_duplicates(subset=["EndDate"], keep="last")
            [["EndDate", "treasury_10y", "shibor_3m", "pmi"]]
            .copy()
        )

        return q_bench.merge(q_macro, on="EndDate", how="outer")

    def build_all_controls(
        self,
        target_funds: list[str] | None = None,
        min_end_date: str = "2019-01-01",
        max_end_date: str = "2026-06-30",
        save_dir: str = "data/intermediate/fund_controls_2d",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        print("⏳ 开始提取并整合 CSMAR 基金控制变量、超额收益、宏观指标与公告日...")
        universe_set = self._load_universe_codes(target_funds)
        sym_map = self._build_symbol_to_master_map()

        df_size = self._extract_size_panel(universe_set)
        df_ret = self._extract_return_panel(sym_map, universe_set)
        df_inst = self._extract_inst_hold_panel(sym_map, universe_set)
        df_info = self._extract_main_info(universe_set)
        df_declare = self.extract_declare_dates(universe_set)

        keys_2d = ["MasterFundCode", "EndDate"]
        panel_2d = df_size.merge(df_ret, on=keys_2d, how="outer")
        panel_2d = panel_2d.sort_values(keys_2d).reset_index(drop=True)

        # 严格校验季度连续性（80~105天），避免断档跨期算出虚假资金流或滞后收益
        panel_2d["dt"] = pd.to_datetime(panel_2d["EndDate"])
        panel_2d["prev_dt"] = panel_2d.groupby("MasterFundCode")["dt"].shift(1)
        panel_2d["next_dt"] = panel_2d.groupby("MasterFundCode")["dt"].shift(-1)
        valid_lag = (panel_2d["dt"] - panel_2d["prev_dt"]).dt.days.between(80, 105)
        valid_lead = (panel_2d["next_dt"] - panel_2d["dt"]).dt.days.between(80, 105)

        panel_2d["Lag_Return"] = np.where(
            valid_lag, panel_2d.groupby("MasterFundCode")["Fund_Quarter_Return"].shift(1), np.nan
        )
        panel_2d["Lead_Return"] = np.where(
            valid_lead, panel_2d.groupby("MasterFundCode")["Fund_Quarter_Return"].shift(-1), np.nan
        )

        # 季度净资金流 Net_Flow = (TNA_t - TNA_{t-1}*(1+R_t)) / TNA_{t-1}，1%-99% 缩尾
        prev_tna = panel_2d.groupby("MasterFundCode")["TotalTNA"].shift(1)
        raw_flow = np.where(
            valid_lag & (prev_tna > 0),
            (panel_2d["TotalTNA"] - prev_tna * (1.0 + panel_2d["Fund_Quarter_Return"])) / prev_tna,
            np.nan,
        )
        panel_2d["Net_Flow"] = self._winsorize_series(pd.Series(raw_flow))
        panel_2d["Lead_Net_Flow"] = np.where(
            valid_lead, panel_2d.groupby("MasterFundCode")["Net_Flow"].shift(-1), np.nan
        )

        # 合并机构投资者占比并前向填充
        panel_2d = panel_2d.merge(df_inst, on=keys_2d, how="left")
        panel_2d["Inst_Hold"] = panel_2d.groupby("MasterFundCode")["Inst_Hold"].ffill()

        # 合并基金主体信息与年龄
        panel_2d = panel_2d.merge(df_info, on="MasterFundCode", how="left")
        age_days = (panel_2d["dt"] - pd.to_datetime(panel_2d["InceptionDate"], errors="coerce")).dt.days
        panel_2d["FundAge"] = np.log1p((age_days / 365.25).clip(lower=0.0))

        # 合并 Wind 市场基准与宏观变量，并计算相对基准的超额收益（Alpha）
        df_wind_q = self._load_wind_macro_and_benchmarks()
        if not df_wind_q.empty:
            panel_2d = panel_2d.merge(df_wind_q, on="EndDate", how="left")
            if "Bench_Ret_PG" in panel_2d.columns:
                panel_2d["Excess_Ret_PG"] = panel_2d["Fund_Quarter_Return"] - panel_2d["Bench_Ret_PG"]
                panel_2d["Lead_Excess_Ret_PG"] = np.where(
                    valid_lead, panel_2d.groupby("MasterFundCode")["Excess_Ret_PG"].shift(-1), np.nan
                )
            if "Bench_Ret_HS300" in panel_2d.columns:
                panel_2d["Excess_Ret_HS300"] = panel_2d["Fund_Quarter_Return"] - panel_2d["Bench_Ret_HS300"]
                panel_2d["Lead_Excess_Ret_HS300"] = np.where(
                    valid_lead, panel_2d.groupby("MasterFundCode")["Excess_Ret_HS300"].shift(-1), np.nan
                )

        panel_2d = panel_2d.drop(columns=["dt", "prev_dt", "next_dt", "InceptionDate"], errors="ignore")

        if min_end_date:
            panel_2d = panel_2d[panel_2d["EndDate"] >= min_end_date].copy()
            if not df_declare.empty:
                df_declare = df_declare[df_declare["EndDate"] >= min_end_date].copy()
        if max_end_date:
            panel_2d = panel_2d[panel_2d["EndDate"] <= max_end_date].copy()
            if not df_declare.empty:
                df_declare = df_declare[df_declare["EndDate"] <= max_end_date].copy()

        panel_2d = panel_2d.reset_index(drop=True)
        df_declare = df_declare.reset_index(drop=True)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            ctrl_out_path = os.path.join(save_dir, "factor_fund_extra_controls_2d.csv")
            decl_out_path = os.path.join(save_dir, "factor_declare_dates.csv")
            panel_2d.to_csv(ctrl_out_path, index=False, encoding="utf-8-sig")
            df_declare.to_csv(decl_out_path, index=False, encoding="utf-8-sig")
            print(f"✅ 扩展控制变量与超额收益表已保存 -> {ctrl_out_path} (观测量: {len(panel_2d):,} 条)")
            print(f"✅ 真实公告日对照表已保存           -> {decl_out_path} (观测量: {len(df_declare):,} 条)")

        return panel_2d, df_declare


if __name__ == "__main__":
    builder = FundControlsBuilder()
    df_ctrl, df_decl = builder.build_all_controls(
        target_funds=None,
        min_end_date="2019-01-01",
        max_end_date="2026-06-30",
        save_dir="data/intermediate/fund_controls_2d",
    )
    print("\n--- 全市场主动权益控制变量预览 (前 5 行) ---")
    print(df_ctrl.head(5).to_string())
