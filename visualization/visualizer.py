import os
import sys
import glob
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

class SayDoLeaderboardRenderer:
    """
    v2.6 公募基金经理个人“言行一致性”全市场红黑榜生成器（百分制言行一致分数版：分数越高越知行合一）：
    1. 将每只基金每一期的 Say-Do Gap 精确匹配到【报告截止日 EndDate 当期真实在任的基金经理】
       （严格校验 ServiceStartDate <= EndDate <= ServiceEndDate），绝不让现任经理为前任背锅；
    2. 按【基金经理个人】维度聚合其职业生涯管理过的所有基金、所有任期内的重仓加权背离度，并映射为 0–100 分【言行一致分】；
    3. 展示【知行合一红榜 TOP 15（高分典范）】与【言行背离黑榜 TOP 15（低分预警）】，输出独立网页。
    """

    def __init__(
        self,
        panel_csv: str = "data/processed/final_regression_panel_3d.csv",
        universe_xlsx: str = "data/external/target_active_equity_funds_clean.xlsx",
        output_html: str = "visualization/report_v2/Manager_Leaderboard.html",
    ):
        self.panel_csv = panel_csv
        self.universe_xlsx = universe_xlsx
        self.output_html = output_html
        os.makedirs(os.path.dirname(self.output_html), exist_ok=True)

    def _load_fund_names(self) -> dict[str, str]:
        """提取基金代码 -> 真实证券简称映射"""
        name_map = {}
        if not os.path.exists(self.universe_xlsx):
            return name_map
        try:
            df_u = pd.read_excel(self.universe_xlsx, dtype=str, engine="openpyxl")
            if "master_code" in df_u.columns and "证券简称" in df_u.columns:
                df_u = df_u.dropna(subset=["master_code", "证券简称"]).copy()
                df_u["MasterFundCode"] = (
                    df_u["master_code"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
                )
                if "证券代码" in df_u.columns:
                    df_u["is_main"] = (df_u["证券代码"].str[:6] == df_u["MasterFundCode"]).astype(int)
                    df_u = df_u.sort_values(["MasterFundCode", "is_main"], ascending=[True, False])
                for _, r in df_u.drop_duplicates("MasterFundCode").iterrows():
                    fname = str(r["证券简称"]).strip()
                    if fname and fname != "nan":
                        name_map[r["MasterFundCode"]] = fname
        except Exception as e:
            print(f"⚠️ 读取基金简称警告: {e}")
        return name_map

    def _load_manager_tenures(self) -> pd.DataFrame:
        """合并两卷 CSMAR 基金经理任职表，构建精确的 [基金代码, 经理姓名, 任职起止日, 所属基金公司] 区间表"""
        mgr_dirs = [
            "data/raw/quantitative_market/基金经理文件152958757",
            "data/raw/quantitative_market/基金经理文件154310962",
        ]
        dfs = []
        for d in mgr_dirs:
            if not os.path.exists(d):
                continue
            for fp in sorted(glob.glob(os.path.join(d, "*.csv"))):
                try:
                    dfs.append(
                        pd.read_csv(
                            fp,
                            usecols=["MasterFundCode", "FullName", "FundCompanyName", "ServiceStartDate", "ServiceEndDate"],
                            dtype=str,
                        )
                    )
                except Exception:
                    continue
        if not dfs:
            return pd.DataFrame()

        df_m = pd.concat(dfs, ignore_index=True).dropna(subset=["MasterFundCode", "FullName", "ServiceStartDate"]).copy()
        df_m["MasterFundCode"] = df_m["MasterFundCode"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
        df_m["FullName"] = df_m["FullName"].str.strip()
        df_m["FundCompanyName"] = df_m["FundCompanyName"].fillna("公募机构").str.replace("基金管理有限公司", "", regex=False).str.strip()
        df_m["start_dt"] = pd.to_datetime(df_m["ServiceStartDate"].str.strip().str[:10], errors="coerce")
        df_m["end_dt"] = pd.to_datetime(df_m["ServiceEndDate"].str.strip().str[:10], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
        df_m = df_m.dropna(subset=["start_dt"]).drop_duplicates(subset=["MasterFundCode", "FullName", "start_dt"])
        return df_m[["MasterFundCode", "FullName", "FundCompanyName", "start_dt", "end_dt"]]

    def _summarize_manager_rankings(self) -> pd.DataFrame:
        if not os.path.exists(self.panel_csv):
            raise FileNotFoundError(f"❌ 未找到最终回归面板: {self.panel_csv}")

        df = pd.read_csv(self.panel_csv, dtype={"MasterFundCode": str})
        df["MasterFundCode"] = df["MasterFundCode"].str.strip().str.zfill(6)

        gap_col = "say_do_gap_promise" if "say_do_gap_promise" in df.columns else "say_do_gap"
        active_mask = (
            (df.get("Weight_Pct", 0) > 0)
            | (df.get("Prev_Weight_Pct", 0) > 0)
            | (df.get("fwd_mentioned_lag1", 0) == 1)
            | (df.get("past_mentioned", 0) == 1)
        )
        sub = df[active_mask].dropna(subset=[gap_col]).copy()
        if sub.empty:
            return pd.DataFrame()

        # 1. 先在 [基金 × 报告期] 层面计算单期重仓加权背离度
        w_c = pd.to_numeric(sub.get("Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        w_p = pd.to_numeric(sub.get("Prev_Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        sub["fw"] = w_c + w_p + 5.0
        sub["w_gap"] = sub[gap_col] * sub["fw"]

        # 提取每只基金每期偏离最剧烈的行业切片
        idx_max = sub.groupby(["MasterFundCode", "EndDate"])[gap_col].idxmax()
        period_worst = sub.loc[idx_max, ["MasterFundCode", "EndDate", "Industry", "say_forward_lag1", "Active_Weight_Change"]]

        fund_period = sub.groupby(["MasterFundCode", "EndDate"], as_index=False).agg(
            w_gap_sum=("w_gap", "sum"),
            fw_sum=("fw", "sum"),
        )
        fund_period["Period_Gap"] = fund_period["w_gap_sum"] / fund_period["fw_sum"]
        fund_period = fund_period.merge(period_worst, on=["MasterFundCode", "EndDate"], how="left")
        fund_period["report_dt"] = pd.to_datetime(fund_period["EndDate"])

        # 2. 精确按【报告期末 report_dt 处于任职区间 [start_dt, end_dt]】匹配责任基金经理
        tenures = self._load_manager_tenures()
        if tenures.empty:
            return pd.DataFrame()

        matched = fund_period.merge(tenures, on="MasterFundCode", how="inner")
        matched = matched[(matched["report_dt"] >= matched["start_dt"]) & (matched["report_dt"] <= matched["end_dt"])].copy()

        name_map = self._load_fund_names()
        matched["FundShortName"] = matched["MasterFundCode"].map(lambda c: name_map.get(c, f"基金{c}"))

        # 3. 找出每位基金经理职业生涯中背离最极端的代表作切片
        idx_mgr_max = matched.groupby("FullName")["Period_Gap"].idxmax()
        mgr_worst = matched.loc[
            idx_mgr_max,
            ["FullName", "MasterFundCode", "FundShortName", "EndDate", "Industry", "say_forward_lag1", "Active_Weight_Change"],
        ].set_index("FullName")

        # 4. 按【基金经理个人 FullName】聚合其全部真实任期加权得分（转化为百分制言行一致分：100分=绝对知行合一）
        mgr_agg = matched.groupby("FullName", as_index=False).agg(
            Company=("FundCompanyName", "last"),
            w_gap_sum=("w_gap_sum", "sum"),
            fw_sum=("fw_sum", "sum"),
            n_fund_quarters=("EndDate", "count"),
            n_funds=("MasterFundCode", "nunique"),
        )
        mgr_agg["Weighted_Gap"] = mgr_agg["w_gap_sum"] / mgr_agg["fw_sum"]
        mgr_agg["Consistency_Score"] = 100.0 * (1.0 - np.tanh(mgr_agg["Weighted_Gap"] / 2.0))

        # 过滤至少累计管理满 4 个基金-季度的基金经理，保证个人画像稳健
        mgr_agg = mgr_agg[mgr_agg["n_fund_quarters"] >= 4].copy()
        mgr_agg = mgr_agg.merge(mgr_worst, on="FullName", how="left")

        # 按言行一致分数从高到低排序（高分=红榜第一，低分=黑榜垫底）
        return mgr_agg.sort_values("Consistency_Score", ascending=False).reset_index(drop=True)

    @staticmethod
    def _build_table_rows(df_slice: pd.DataFrame, is_black_list: bool = True) -> str:
        rows_html = ""
        for rank, (_, r) in enumerate(df_slice.iterrows(), 1):
            mgr = r["FullName"]
            comp = r["Company"]
            score_val = float(r["Consistency_Score"])
            n_fq = int(r["n_fund_quarters"])
            n_f = int(r["n_funds"])
            w_code = str(r.get("MasterFundCode", ""))
            w_fname = str(r.get("FundShortName", ""))
            w_date = str(r.get("EndDate", ""))
            w_ind = str(r.get("Industry", ""))
            fwd_s = r.get("say_forward_lag1", np.nan)
            act_do = r.get("Active_Weight_Change", np.nan)

            if is_black_list:
                badge_bg = "#dc2626" if rank <= 3 else "#64748b"
                score_color = "#dc2626"
                case_desc = (
                    f"管理 <b>{w_fname}({w_code})</b> 期间，<b>{w_date} [{w_ind}]</b> 上期展望 <code>{fwd_s:+.2f}</code>，本期主动调仓 <code>{act_do:+.2f}%</code>"
                    if pd.notna(fwd_s) and pd.notna(act_do)
                    else f"管理 <b>{w_fname}({w_code})</b> 期间，<b>{w_date} [{w_ind}]</b> 出现显著战略调仓偏离"
                )
            else:
                badge_bg = "#059669" if rank <= 3 else "#64748b"
                score_color = "#059669"
                case_desc = f"在管 <b>{n_f}</b> 只产品（共 <b>{n_fq}</b> 个任期季度），重仓行业公开展望与实际主动调仓高度契合"

            rows_html += f"""
            <tr style="border-bottom: 1px solid #e2e8f0;">
                <td style="padding: 12px 14px; text-align: center;">
                    <span style="background: {badge_bg}; color: #fff; padding: 3px 9px; border-radius: 4px; font-size: 12px; font-weight: 700;">TOP {rank}</span>
                </td>
                <td style="padding: 12px 14px; font-weight: 700; color: #0f172a;">
                    {mgr} <span style="background:#eff6ff; color:#1d4ed8; padding:2px 7px; border-radius:4px; font-size:12px; font-weight:600; margin-left:4px;">{comp}</span>
                </td>
                <td style="padding: 12px 14px; text-align: center; font-family: monospace; font-size: 15px; font-weight: 800; color: {score_color};">
                    {score_val:.2f} 分
                </td>
                <td style="padding: 12px 14px; text-align: center; color: #475569; font-weight: 600;">
                    {n_f} 只 / {n_fq} 季
                </td>
                <td style="padding: 12px 14px; font-size: 13.5px; color: #1e293b;">
                    {case_desc}
                </td>
            </tr>
            """
        return rows_html

    def generate_leaderboard_html(self) -> str:
        df_rank = self._summarize_manager_rankings()
        if df_rank.empty:
            print("⚠️ 暂无足够数据生成基金经理排行榜。")
            return ""

        total_mgrs = len(df_rank)
        total_fqs = int(df_rank["n_fund_quarters"].sum())
        avg_score = float(df_rank["Consistency_Score"].mean())
        med_score = float(df_rank["Consistency_Score"].median())

        # 分数最低的后 15 名（倒序，最低分排黑榜 TOP 1）为【言行背离黑榜】，分数最高的前 15 名为【知行合一红榜】
        top_black = df_rank.tail(15).iloc[::-1]
        top_red = df_rank.head(15)

        black_rows = self._build_table_rows(top_black, is_black_list=True)
        red_rows = self._build_table_rows(top_red, is_black_list=False)

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Say-Do Gap 公募基金经理个人“言行一致性”全市场红黑榜 (v2.6)</title>
<style>
        @media print {{
            @page {{
                size: A4 landscape;
                margin: 8mm;
            }}
            body {{
                background: #ffffff;
                padding: 0;
            }}
            .container {{
                max-width: 100%;
                box-shadow: none;
                padding: 12px 16px;
            }}
            .section-box {{
                break-inside: avoid;
                page-break-inside: avoid;
            }}
            tr {{
                break-inside: avoid;
                page-break-inside: avoid;
            }}
        }}

  body {{ font-family: "PingFang SC", "Microsoft YaHei", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .container {{ max-width: 1180px; margin: 0 auto; background: #ffffff; padding: 36px 44px; border-radius: 10px; box-shadow: 0 4px 18px rgba(0,0,0,0.06); }}
  h1 {{ font-size: 23px; margin: 0 0 6px 0; border-bottom: 2px solid #1e3a8a; padding-bottom: 12px; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi-card {{ background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%); border: 1px solid #bfdbfe; border-radius: 8px; padding: 14px 18px; }}
  .kpi-label {{ font-size: 12.5px; color: #475569; font-weight: 600; margin-bottom: 4px; }}
  .kpi-val {{ font-size: 24px; font-weight: 800; color: #1e3a8a; font-family: monospace; }}
  .kpi-unit {{ font-size: 13px; font-weight: 600; color: #3b82f6; margin-left: 3px; }}
  .formula-card {{ background:#f1f5f9; border-left:4px solid #1e3a8a; padding:12px 18px; margin-bottom:24px; border-radius:4px; font-size:13.5px; color:#334155; line-height:1.65; }}
  .section-box {{ margin-bottom: 36px; border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; }}
  .section-header-red {{ background: #fef2f2; border-bottom: 1px solid #fecaca; padding: 16px 20px; }}
  .section-header-green {{ background: #ecfdf5; border-bottom: 1px solid #a7f3d0; padding: 16px 20px; }}
  .count-pill {{ display: inline-block; background: #1e293b; color: #ffffff; font-size: 12.5px; font-weight: 700; padding: 3px 10px; border-radius: 999px; margin-left: 10px; vertical-align: middle; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th {{ background: #f8fafc; padding: 12px 14px; text-align: left; border-bottom: 2px solid #cbd5e1; color: #334155; font-weight: 700; }}
</style>
</head>
<body>
<div class="container">
  <h1>🏆 公募基金经理个人“言行一致性”全市场红黑榜（申万2021一级行业口径 · v2.6）</h1>
  <div class="sub">严格按【报告截止日当期真实在任基金经理】精确归因聚合（筛选累计管理 ≥ 4 个基金-季度样本）</div>

  <div class="kpi-grid">
    <div class="kpi-card" style="border-color:#93c5fd; background:linear-gradient(135deg, #dbeafe 0%, #eff6ff 100%);">
      <div class="kpi-label">全市场参评基金经理总数</div>
      <div class="kpi-val">{total_mgrs:,}<span class="kpi-unit">位</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">有效任期归因样本总量</div>
      <div class="kpi-val">{total_fqs:,}<span class="kpi-unit">基金-季</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">全市场言行一致均分</div>
      <div class="kpi-val">{avg_score:.2f}<span class="kpi-unit">/ 100 分</span></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">全市场言行一致中位数</div>
      <div class="kpi-val">{med_score:.2f}<span class="kpi-unit">/ 100 分</span></div>
    </div>
  </div>

  <div class="formula-card">
    <b>📐 任期精确归因与百分制言行一致分定义（0–100 分制）：</b>
    先将每只基金每期报告的行业背离度 <code>Gap<sub>i,j,t</sub> = |Z(Say_Forward<sub>i,j,t-1</sub>) - Z(Active_Do<sub>i,j,t</sub>)|</code> 严格匹配至<b>该报告期真实在任的基金经理名下</b>（杜绝前后任错配），按该基金经理名下全部产品重仓权重加权汇总后，通过单调映射 <code>Score = 100 × [1 - tanh(Weighted_Gap / 2)]</code> 转化为 <b>0–100 分言行一致分（理论满分 100 分，分数越高代表越“知行合一/诚实守信”，分数越低代表“唱多出货/战略隐蔽”特征越显著）</b>。
  </div>

  <div class="section-box">
    <div class="section-header-red">
      <h2 style="margin:0; font-size:18px; color:#b91c1c;">
        🔥 基金经理言行背离黑榜 TOP 15（低分预警 · 唱多出货/战略隐蔽最显著）
        <span class="count-pill">全市场 {total_mgrs:,} 位参评经理中垫底 15 名</span>
      </h2>
      <p style="margin:6px 0 0 0; font-size:13px; color:#7f1d1d;">按基金经理个人真实管理任期内的重仓加权言行一致分升序排列（分数越低背离越剧烈）</p>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:90px; text-align:center;">排名</th>
          <th style="width:230px;">基金经理 / 所属公司</th>
          <th style="width:140px; text-align:center;">言行一致分 (0-100)</th>
          <th style="width:120px; text-align:center;">在管规模(产品/季)</th>
          <th>个人真实任期内最典型战略背离切片</th>
        </tr>
      </thead>
      <tbody>{black_rows}</tbody>
    </table>
  </div>

  <div class="section-box">
    <div class="section-header-green">
      <h2 style="margin:0; font-size:18px; color:#047857;">
        💎 基金经理知行合一红榜 TOP 15（高分典范 · 任期内言行高度一致）
        <span class="count-pill">全市场 {total_mgrs:,} 位参评经理中前 15 名</span>
      </h2>
      <p style="margin:6px 0 0 0; font-size:13px; color:#065f46;">按基金经理个人真实管理任期内的重仓加权言行一致分降序排列</p>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:90px; text-align:center;">排名</th>
          <th style="width:230px;">基金经理 / 所属公司</th>
          <th style="width:140px; text-align:center;">言行一致分 (0-100)</th>
          <th style="width:120px; text-align:center;">在管规模(产品/季)</th>
          <th>个人长期配置特征摘要</th>
        </tr>
      </thead>
      <tbody>{red_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
        with open(self.output_html, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"🎉 基金经理个人真实任期红黑榜网页已生成 -> {self.output_html}")
        return self.output_html

if __name__ == "__main__":
    SayDoLeaderboardRenderer().generate_leaderboard_html()
