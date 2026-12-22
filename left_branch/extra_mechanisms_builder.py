import glob
import os
import numpy as np
import pandas as pd

class ExtraMechanismsBuilder:
    """v2.3 基金治理、经理特征与超额收益清洗器（放置于 left_branch/extra_mechanisms_builder.py）：

    从 CSMAR 现成底表中矩阵化提取：
    1. Benchmark_Alpha: 季度净值增长率减去业绩比较基准收益率（超额业绩指标）
    2. Insiders_Hold: 基金从业人员持有份额占比（利益绑定 Skin-in-the-Game 治理指标）
    3. Manager_Tenure & Is_Team_Managed: 在任基金经理平均任期对数与多人共管哑变量（职业生涯担忧异质性）
    """

    REPORT_PRIORITY_MAP = {6: 4, 5: 3, 4: 2, 2: 2, 1: 1, 3: 1}

    def __init__(self, base_raw_dir: str = "data/raw/quantitative_market"):
        self.base_raw_dir = base_raw_dir
        self.dirs = {
            "class_info": os.path.join(base_raw_dir, "基金份额类别信息表154343939"),
            "fin_idx": os.path.join(base_raw_dir, "基金财务指标表154120377"),
            "nav_perf": os.path.join(base_raw_dir, "基金净值表现表154254354"),
            "holder": os.path.join(base_raw_dir, "持有人结构文件153709225"),
            "manager": os.path.join(base_raw_dir, "基金经理文件154310962"),
        }

    @staticmethod
    def _read_folder_csvs(folder_path: str, usecols: list[str] | None = None) -> pd.DataFrame:
        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
        dfs = []
        for fp in csv_files:
            for enc in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
                try:
                    dfs.append(pd.read_csv(fp, usecols=usecols, encoding=enc, low_memory=False))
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
        return pd.concat([df_self, df], ignore_index=True).drop_duplicates(subset=["Symbol"]).reset_index(drop=True)

    def _extract_benchmark_alpha(
        self, sym_map: pd.DataFrame, target_funds: list[str] | None = None
    ) -> pd.DataFrame:
        """提取滞后一期超额收益率 Benchmark_Alpha"""
        df = self._read_folder_csvs(
            self.dirs["nav_perf"],
            usecols=["Symbol", "EndDate", "Stage", "NAVGrowthMinusBenchmark"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Lag_Benchmark_Alpha"])

        df = df[df["Stage"].astype(str).str.strip() == "过去三个月"].copy()
        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip()
        df["Alpha"] = pd.to_numeric(df["NAVGrowthMinusBenchmark"], errors="coerce") / 100.0
        df = df.merge(sym_map, on="Symbol", how="inner")

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        df["Is_Main"] = (df["Symbol"] == df["MasterFundCode"]).astype(int)
        df = (
            df.sort_values(["MasterFundCode", "EndDate", "Is_Main"], ascending=[True, True, False])
            .drop_duplicates(subset=["MasterFundCode", "EndDate"], keep="first")
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        df["Lag_Benchmark_Alpha"] = df.groupby("MasterFundCode")["Alpha"].shift(1)
        return df[["MasterFundCode", "EndDate", "Lag_Benchmark_Alpha"]]

    def _extract_insiders_hold(
        self, sym_map: pd.DataFrame, target_funds: list[str] | None = None
    ) -> pd.DataFrame:
        """提取基金从业人员持有比例 Insiders_Hold (%)"""
        df = self._read_folder_csvs(
            self.dirs["holder"],
            usecols=["Symbol", "ReportTypeID", "EndDate", "PractitionersShare", "InstitutionShares", "IndividualShares"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Insiders_Hold"])

        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip()
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        for col in ["PractitionersShare", "InstitutionShares", "IndividualShares"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        df["Total_Shares"] = df["InstitutionShares"] + df["IndividualShares"]
        df = df[df["Total_Shares"] > 0].copy()
        df = df.merge(sym_map, on="Symbol", how="inner")

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        df["Priority"] = df["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
        df["Max_Priority"] = df.groupby(["MasterFundCode", "EndDate"])["Priority"].transform("max")
        df = df[df["Priority"] == df["Max_Priority"]].drop_duplicates(subset=["MasterFundCode", "EndDate", "Symbol"])

        agg = (
            df.groupby(["MasterFundCode", "EndDate"], as_index=False)
            .agg(Sum_Prac=("PractitionersShare", "sum"), Sum_Tot=("Total_Shares", "sum"))
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        agg["Insiders_Hold"] = (agg["Sum_Prac"] / agg["Sum_Tot"]) * 100.0
        return agg[["MasterFundCode", "EndDate", "Insiders_Hold"]]

    def _extract_manager_features(
        self, panel_skeleton: pd.DataFrame, target_funds: list[str] | None = None
    ) -> pd.DataFrame:
        """联合两份基金经理文件，匹配报告截止日在任经理平均任期对数及团队共管哑变量"""
        mgr_dfs = []
        for folder_name in ["基金经理文件154310962", "基金经理文件152958757"]:
            p = os.path.join(self.base_raw_dir, folder_name)
            if os.path.exists(p):
                df_part = self._read_folder_csvs(
                    p, usecols=["MasterFundCode", "FullName", "ServiceStartDate", "ServiceEndDate"]
                )
                if not df_part.empty:
                    mgr_dfs.append(df_part)

        if not mgr_dfs or panel_skeleton.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Manager_Tenure", "Is_Team_Managed"])

        df_mgr = pd.concat(mgr_dfs, ignore_index=True).dropna(subset=["MasterFundCode", "ServiceStartDate"]).copy()
        df_mgr["MasterFundCode"] = self._clean_code(df_mgr["MasterFundCode"])
        df_mgr = df_mgr.drop_duplicates(subset=["MasterFundCode", "FullName", "ServiceStartDate"])

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df_mgr = df_mgr[df_mgr["MasterFundCode"].isin(tf_set)].copy()

        df_mgr["Start_Dt"] = pd.to_datetime(df_mgr["ServiceStartDate"], errors="coerce")
        df_mgr["End_Dt"] = pd.to_datetime(df_mgr["ServiceEndDate"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))

        skel = panel_skeleton[["MasterFundCode", "EndDate"]].drop_duplicates().copy()
        skel["Report_Dt"] = pd.to_datetime(skel["EndDate"], errors="coerce")

        merged = skel.merge(df_mgr, on="MasterFundCode", how="inner")
        active_mgrs = merged[
            (merged["Start_Dt"] <= merged["Report_Dt"]) & (merged["End_Dt"] >= merged["Report_Dt"])
        ].copy()

        if active_mgrs.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Manager_Tenure", "Is_Team_Managed"])

        active_mgrs["Tenure_Years"] = (active_mgrs["Report_Dt"] - active_mgrs["Start_Dt"]).dt.days / 365.25
        mgr_panel = (
            active_mgrs.groupby(["MasterFundCode", "EndDate"], as_index=False)
            .agg(
                Avg_Tenure=("Tenure_Years", "mean"),
                Mgr_Count=("FullName", "nunique"),
            )
        )
        mgr_panel["Manager_Tenure"] = np.log1p(mgr_panel["Avg_Tenure"].clip(lower=0.0))
        mgr_panel["Is_Team_Managed"] = (mgr_panel["Mgr_Count"] > 1).astype(int)
        return mgr_panel[["MasterFundCode", "EndDate", "Manager_Tenure", "Is_Team_Managed"]]


    def build_and_merge(
        self,
        base_extra_ctrl_csv: str = "data/intermediate/fund_controls_2d/factor_fund_extra_controls_2d.csv",
        target_funds: list[str] | None = None,
    ) -> pd.DataFrame:
        """一键提取并横向合并进 factor_fund_extra_controls_2d.csv"""
        if not os.path.exists(base_extra_ctrl_csv):
            raise FileNotFoundError(f"❌ 请先运行 fund_controls_builder.py 生成基础表: {base_extra_ctrl_csv}")

        df_base = pd.read_csv(base_extra_ctrl_csv, dtype={"MasterFundCode": str})
        df_base["MasterFundCode"] = self._clean_code(df_base["MasterFundCode"])

        # 清理旧同名列防止重复 merge
        drop_old = ["Lag_Benchmark_Alpha", "Insiders_Hold", "Manager_Tenure", "Is_Team_Managed"]
        df_base = df_base.drop(columns=[c for c in drop_old if c in df_base.columns])

        sym_map = self._build_symbol_to_master_map()
        df_alpha = self._extract_benchmark_alpha(sym_map=sym_map, target_funds=target_funds)
        df_insiders = self._extract_insiders_hold(sym_map=sym_map, target_funds=target_funds)
        df_mgr = self._extract_manager_features(panel_skeleton=df_base, target_funds=target_funds)

        keys_2d = ["MasterFundCode", "EndDate"]
        df_out = df_base.merge(df_alpha, on=keys_2d, how="left")
        df_out = df_out.merge(df_insiders, on=keys_2d, how="left")
        # df_out["Insiders_Hold"] = df_out.groupby("MasterFundCode")["Insiders_Hold"].ffill()
        df_out["Insiders_Hold"] = df_out.groupby("MasterFundCode")["Insiders_Hold"].ffill().bfill().fillna(0.0)
        df_out = df_out.merge(df_mgr, on=keys_2d, how="left")

        df_out.to_csv(base_extra_ctrl_csv, index=False, encoding="utf-8-sig")
        print(f"✅ 4 项扩展治理与经理特征已自动并入 -> {base_extra_ctrl_csv} (共 {len(df_out.columns)} 列)")
        return df_out

if __name__ == "__main__":
    builder = ExtraMechanismsBuilder(base_raw_dir="data/raw/quantitative_market")
    df_res = builder.build_and_merge()
    print("\n--- 新增变量预览 ---")
    print(
        df_res[
            [
                "MasterFundCode",
                "EndDate",
                "Lag_Benchmark_Alpha",
                "Insiders_Hold",
                "Manager_Tenure",
                "Is_Team_Managed",
            ]
        ].head(10)
    )
