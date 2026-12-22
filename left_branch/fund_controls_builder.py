import glob
import os
import numpy as np
import pandas as pd


class FundControlsBuilder:
    """
    v2.0 基金层面扩展控制变量与真实公告日构建器（放置于 left_branch/fund_controls_builder.py）：
    1. 从 CSMAR 原始分卷提取：
       - FundSize: 期末基金总资产净值对数 ln(TotalTNA)
       - Fund_Quarter_Return & Lag_Return: 基金当期与滞后一期季度收益率（含分红复权）
       - Fund_Quarter_Vol: 季度净值增长率标准差（组合波动率）
       - Net_Flow: 剔除业绩涨跌后的季度净资金流比例
       - FundAge: 基金成立年限对数 ln(1 + Age_Years)
       - Inst_Hold: 机构投资者持有份额占比（半年报/年报向后前向填充至季报）
       - DeclareDate: 定期报告真实公告日表（供 TimeDecayAligner 精确计算滞后自然日）
    2. 全程矩阵化向量运算，自动合并多份额（A/C类）至 MasterFundCode 层面。
    """

    REPORT_PRIORITY_MAP = {6: 4, 5: 3, 4: 2, 2: 2, 1: 1, 3: 1}

    def __init__(self, base_raw_dir: str = "data/raw/quantitative_market"):
        self.base_raw_dir = base_raw_dir
        self.dirs = {
            "class_info": os.path.join(base_raw_dir, "基金份额类别信息表154343939"),
            "main_info": os.path.join(base_raw_dir, "基金主体信息表154404889"),
            "fin_idx": os.path.join(base_raw_dir, "基金财务指标表154120377"),
            "nav_perf": os.path.join(base_raw_dir, "基金净值表现表154254354"),
            "holder": os.path.join(base_raw_dir, "持有人结构文件153709225"),
            "declare": os.path.join(base_raw_dir, "基金公告日期154420862"),
        }

    @staticmethod
    def _read_folder_csvs(folder_path: str, usecols: list[str] | None = None) -> pd.DataFrame:
        """兼容多编码批量读取文件夹内所有 CSV"""
        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
        if not csv_files:
            print(f"⚠️ 目录为空或未找到 CSV: {folder_path}")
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
        """统一 6 位基金代码清洗（兼容整数/浮点字符串如 '1.0' -> '000001'）"""
        return (
            s.astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(6)
        )

    def _build_symbol_to_master_map(self) -> pd.DataFrame:
        """构建 Symbol -> MasterFundCode 全量映射字典（联合份额类别表与财务指标表兜底）"""
        maps = []
        df_cls = self._read_folder_csvs(
            self.dirs["class_info"], usecols=["Symbol", "MasterFundCode"]
        )
        if not df_cls.empty:
            maps.append(df_cls.dropna(subset=["Symbol", "MasterFundCode"]))

        df_fin = self._read_folder_csvs(
            self.dirs["fin_idx"], usecols=["Symbol", "MasterFundCode"]
        )
        if not df_fin.empty:
            maps.append(df_fin.dropna(subset=["Symbol", "MasterFundCode"]))

        if not maps:
            return pd.DataFrame(columns=["Symbol", "MasterFundCode"])

        df = pd.concat(maps, ignore_index=True)
        df["Symbol"] = self._clean_code(df["Symbol"])
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        # 自映射（Symbol == MasterFundCode）放最前面
        df_self = pd.DataFrame({
            "Symbol": df["MasterFundCode"].unique(),
            "MasterFundCode": df["MasterFundCode"].unique(),
        })
        df = pd.concat([df_self, df], ignore_index=True)
        return df.drop_duplicates(subset=["Symbol"], keep="first").reset_index(drop=True)

    def extract_declare_dates(self, target_funds: list[str] | None = None) -> pd.DataFrame:
        """提取真实公告日表 [MasterFundCode, EndDate, ReportTypeID, DeclareDate]"""
        df = self._read_folder_csvs(
            self.dirs["declare"],
            usecols=["MasterFundCode", "ReportTypeID", "EndDate", "DeclareDate"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "ReportTypeID", "DeclareDate"])

        df = df.dropna(subset=["MasterFundCode", "EndDate", "DeclareDate"]).copy()
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df = df[df["ReportTypeID"].isin([1, 2, 3, 4, 5, 6])].copy()
        df["ReportTypeID"] = df["ReportTypeID"].astype(int)
        df["EndDate"] = df["EndDate"].astype(str).str.strip()
        df["DeclareDate"] = df["DeclareDate"].astype(str).str.strip()

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        return (
            df.sort_values(["MasterFundCode", "EndDate", "ReportTypeID", "DeclareDate"])
            .drop_duplicates(subset=["MasterFundCode", "EndDate", "ReportTypeID"], keep="first")
            .reset_index(drop=True)
        )

    def _extract_size_panel(self, target_funds: list[str] | None = None) -> pd.DataFrame:
        """从基金财务指标表提取季度资产净值 TotalTNA 并计算 FundSize"""
        df = self._read_folder_csvs(
            self.dirs["fin_idx"],
            usecols=["MasterFundCode", "Symbol", "ReportTypeID", "EndDate", "TotalTNA"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "TotalTNA", "FundSize"])

        df = df.dropna(subset=["MasterFundCode", "EndDate", "TotalTNA"]).copy()
        df["MasterFundCode"] = self._clean_code(df["MasterFundCode"])
        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip()
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df["TotalTNA"] = pd.to_numeric(df["TotalTNA"], errors="coerce")
        df = df[df["TotalTNA"] > 0].copy()

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        # 同一报告期优先保留年报/半年报口径，避免 12-31 四季报与年报重复相加
        df["Priority"] = df["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
        df["Max_Priority"] = df.groupby(["MasterFundCode", "EndDate"])["Priority"].transform("max")
        df = df[df["Priority"] == df["Max_Priority"]].copy()

        # 按份额代码去重后汇总所有份额的总资产净值
        df = df.drop_duplicates(subset=["MasterFundCode", "EndDate", "Symbol"])
        size_df = (
            df.groupby(["MasterFundCode", "EndDate"], as_index=False)["TotalTNA"]
            .sum()
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        size_df["FundSize"] = np.log(size_df["TotalTNA"])
        return size_df

    def _extract_inst_hold_panel(
        self, sym_map: pd.DataFrame, target_funds: list[str] | None = None
    ) -> pd.DataFrame:
        """从持有人结构文件提取机构投资者占比（份额加权汇总至主基金层面）"""
        df = self._read_folder_csvs(
            self.dirs["holder"],
            usecols=["Symbol", "ReportTypeID", "EndDate", "InstitutionShares", "IndividualShares"],
        )
        if df.empty:
            return pd.DataFrame(columns=["MasterFundCode", "EndDate", "Inst_Hold"])

        df["Symbol"] = self._clean_code(df["Symbol"])
        df["EndDate"] = df["EndDate"].astype(str).str.strip()
        df["ReportTypeID"] = pd.to_numeric(df["ReportTypeID"], errors="coerce")
        df["InstitutionShares"] = pd.to_numeric(df["InstitutionShares"], errors="coerce").fillna(0.0)
        df["IndividualShares"] = pd.to_numeric(df["IndividualShares"], errors="coerce").fillna(0.0)
        df["Total_Class_Shares"] = df["InstitutionShares"] + df["IndividualShares"]
        df = df[df["Total_Class_Shares"] > 0].copy()

        df = df.merge(sym_map, on="Symbol", how="inner")
        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        df["Priority"] = df["ReportTypeID"].map(self.REPORT_PRIORITY_MAP).fillna(0)
        df["Max_Priority"] = df.groupby(["MasterFundCode", "EndDate"])["Priority"].transform("max")
        df = df[df["Priority"] == df["Max_Priority"]].copy()
        df = df.drop_duplicates(subset=["MasterFundCode", "EndDate", "Symbol"])

        agg_df = (
            df.groupby(["MasterFundCode", "EndDate"], as_index=False)
            .agg(
                Sum_Inst=("InstitutionShares", "sum"),
                Sum_Total=("Total_Class_Shares", "sum"),
            )
            .sort_values(["MasterFundCode", "EndDate"])
            .reset_index(drop=True)
        )
        agg_df["Inst_Hold"] = (agg_df["Sum_Inst"] / agg_df["Sum_Total"]) * 100.0
        return agg_df[["MasterFundCode", "EndDate", "Inst_Hold"]]

    def _extract_return_panel(
        self, sym_map: pd.DataFrame, target_funds: list[str] | None = None
    ) -> pd.DataFrame:
        """从基金净值表现表提取季度收益率（并用基金月净值表复利连乘兜底补齐缺失基金）"""
        df = self._read_folder_csvs(
            self.dirs["nav_perf"],
            usecols=["Symbol", "ReportTypeID", "EndDate", "Stage", "NAVGrowth", "NAVGrowthSTDEV"],
        )
        res_main = pd.DataFrame(
            columns=["MasterFundCode", "EndDate", "Fund_Quarter_Return", "Fund_Quarter_Vol", "Lag_Return"]
        )
        if not df.empty:
            df = df[df["Stage"].astype(str).str.strip() == "过去三个月"].copy()
            df["Symbol"] = self._clean_code(df["Symbol"])
            df["EndDate"] = df["EndDate"].astype(str).str.strip()
            df["NAVGrowth"] = pd.to_numeric(df["NAVGrowth"], errors="coerce") / 100.0
            df["NAVGrowthSTDEV"] = pd.to_numeric(df["NAVGrowthSTDEV"], errors="coerce") / 100.0

            df = df.merge(sym_map, on="Symbol", how="inner")
            if target_funds:
                tf_set = {str(f).strip().zfill(6) for f in target_funds}
                df = df[df["MasterFundCode"].isin(tf_set)].copy()

            df["Is_Main_Share"] = (df["Symbol"] == df["MasterFundCode"]).astype(int)
            res_main = (
                df.sort_values(["MasterFundCode", "EndDate", "Is_Main_Share"], ascending=[True, True, False])
                .drop_duplicates(subset=["MasterFundCode", "EndDate"], keep="first")
                .rename(columns={"NAVGrowth": "Fund_Quarter_Return", "NAVGrowthSTDEV": "Fund_Quarter_Vol"})
                [["MasterFundCode", "EndDate", "Fund_Quarter_Return", "Fund_Quarter_Vol"]]
                .copy()
            )

        # 兜底分支：从基金月净值文件按季度复利连乘补齐缺失的季度收益率（如 260101）
        month_dir = os.path.join(self.base_raw_dir, "基金月净值文件153204648")
        df_m = self._read_folder_csvs(
            month_dir, usecols=["Symbol", "TradingMonth", "ReturnAccumulativeNAV"]
        )
        if not df_m.empty:
            df_m["Symbol"] = self._clean_code(df_m["Symbol"])
            df_m = df_m.merge(sym_map, on="Symbol", how="inner")
            if target_funds:
                tf_set = {str(f).strip().zfill(6) for f in target_funds}
                df_m = df_m[df_m["MasterFundCode"].isin(tf_set)].copy()

            df_m["Is_Main_Share"] = (df_m["Symbol"] == df_m["MasterFundCode"]).astype(int)
            df_m = (
                df_m.sort_values(["MasterFundCode", "TradingMonth", "Is_Main_Share"], ascending=[True, True, False])
                .drop_duplicates(subset=["MasterFundCode", "TradingMonth"], keep="first")
                .copy()
            )
            df_m["ReturnAccumulativeNAV"] = pd.to_numeric(df_m["ReturnAccumulativeNAV"], errors="coerce").fillna(0.0)
            # 将 YYYY-MM 映射到季末 EndDate
            dt = pd.to_datetime(df_m["TradingMonth"] + "-01", errors="coerce")
            df_m["EndDate"] = (dt + pd.offsets.QuarterEnd(0)).dt.strftime("%Y-%m-%d")
            df_m["Gross_Ret"] = 1.0 + df_m["ReturnAccumulativeNAV"]

            q_fallback = (
                df_m.groupby(["MasterFundCode", "EndDate"], as_index=False)["Gross_Ret"]
                .prod()
                .rename(columns={"Gross_Ret": "Fallback_Quarter_Return"})
            )
            q_fallback["Fallback_Quarter_Return"] -= 1.0

            # res_main = res_main.merge(q_fallback, on=["MasterFundCode", "EndDate"], how="outer")
            res_main = res_main.merge(q_fallback, on=["MasterFundCode", "EndDate"], how="left")

            res_main["Fund_Quarter_Return"] = res_main["Fund_Quarter_Return"].fillna(res_main["Fallback_Quarter_Return"])
            res_main = res_main.drop(columns=["Fallback_Quarter_Return"])

        res_main = res_main.sort_values(["MasterFundCode", "EndDate"]).reset_index(drop=True)
        res_main["Lag_Return"] = res_main.groupby("MasterFundCode")["Fund_Quarter_Return"].shift(1)
        return res_main[["MasterFundCode", "EndDate", "Fund_Quarter_Return", "Fund_Quarter_Vol", "Lag_Return"]]

    def _extract_main_info(self, target_funds: list[str] | None = None) -> pd.DataFrame:
        """从基金主体信息表提取成立日期（并用份额类别信息表兜底补全缺失成立日）及主动标识"""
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

        df_cls = self._read_folder_csvs(
            self.dirs["class_info"],
            usecols=["MasterFundCode", "InceptionDate"],
        )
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

        if target_funds:
            tf_set = {str(f).strip().zfill(6) for f in target_funds}
            df = df[df["MasterFundCode"].isin(tf_set)].copy()

        return df.reset_index(drop=True)


    def build_all_controls(
        self,
        target_funds: list[str] | None = None,
        min_end_date: str = "2024-01-01",
        save_dir: str = "data/intermediate/fund_controls_2d",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """一键构建基金基本面扩展控制变量表与真实公告日表，独立存入 fund_controls_2d 目录"""
        print("⏳ 开始提取并清洗 CSMAR 基金基本面控制变量与真实公告日...")
        sym_map = self._build_symbol_to_master_map()

        df_size = self._extract_size_panel(target_funds=target_funds)
        df_ret = self._extract_return_panel(sym_map=sym_map, target_funds=target_funds)
        df_inst = self._extract_inst_hold_panel(sym_map=sym_map, target_funds=target_funds)
        df_info = self._extract_main_info(target_funds=target_funds)
        df_declare = self.extract_declare_dates(target_funds=target_funds)

        # 以规模与收益率面板构建统一 2D 骨架
        keys_2d = ["MasterFundCode", "EndDate"]
        panel_2d = df_size.merge(df_ret, on=keys_2d, how="outer")
        panel_2d = panel_2d.sort_values(keys_2d).reset_index(drop=True)

        # 计算季度净资金流 Net_Flow = (TNA_t - TNA_{t-1} * (1 + R_t)) / TNA_{t-1}
        panel_2d["Prev_TotalTNA"] = panel_2d.groupby("MasterFundCode")["TotalTNA"].shift(1)
        panel_2d["Net_Flow"] = (
            panel_2d["TotalTNA"]
            - panel_2d["Prev_TotalTNA"] * (1.0 + panel_2d["Fund_Quarter_Return"])
        ) / panel_2d["Prev_TotalTNA"]

        # 合并机构持仓比例并按基金前向填充（解决一、三季报无披露问题）
        panel_2d = panel_2d.merge(df_inst, on=keys_2d, how="left")
        panel_2d["Inst_Hold"] = panel_2d.groupby("MasterFundCode")["Inst_Hold"].ffill()

        # 合并基金主体信息并计算基金年龄 FundAge = ln(1 + Age_Years)
        panel_2d = panel_2d.merge(df_info, on="MasterFundCode", how="left")
        age_days = (
            pd.to_datetime(panel_2d["EndDate"], errors="coerce")
            - pd.to_datetime(panel_2d["InceptionDate"], errors="coerce")
        ).dt.days
        panel_2d["FundAge"] = np.log1p((age_days / 365.25).clip(lower=0.0))

        # 剔除临时辅助列，保持表结构干净
        panel_2d = panel_2d.drop(columns=["Prev_TotalTNA", "InceptionDate"], errors="ignore")

        # 过滤日期窗口（在计算完 Lag_Return 和 Net_Flow 后再过滤，避免首期滞后变空）
        if min_end_date:
            panel_2d = panel_2d[panel_2d["EndDate"] >= min_end_date].reset_index(drop=True)
            if not df_declare.empty:
                df_declare = df_declare[df_declare["EndDate"] >= min_end_date].reset_index(drop=True)

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            ctrl_out_path = os.path.join(save_dir, "factor_fund_extra_controls_2d.csv")
            decl_out_path = os.path.join(save_dir, "factor_declare_dates.csv")
            panel_2d.to_csv(ctrl_out_path, index=False, encoding="utf-8-sig")
            df_declare.to_csv(decl_out_path, index=False, encoding="utf-8-sig")
            print(f"✅ 外部基金控制变量表已保存 -> {ctrl_out_path} (观测量: {len(panel_2d):,} 条)")
            print(f"✅ 真实公告日对照表已保存   -> {decl_out_path} (观测量: {len(df_declare):,} 条)")

        return panel_2d, df_declare


if __name__ == "__main__":
    sample_funds = [
        "008099", "004856", "004890", "000457", "011340",
        "010245", "006435", "260101", "260108", "006345", "005267", "162606"
    ]
    builder = FundControlsBuilder(base_raw_dir="data/raw/quantitative_market")
    df_ctrl, df_decl = builder.build_all_controls(
        target_funds=sample_funds,
        min_end_date="2025-01-01",
        save_dir="data/intermediate/fund_controls_2d",
    )
    print("\n--- 外部基金控制变量预览 ---")
    print(df_ctrl.head(10))
