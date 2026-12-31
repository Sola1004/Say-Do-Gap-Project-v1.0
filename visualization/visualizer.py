import os
import sys
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


class SayDoLeaderboardRenderer:
    """
    v2.5 全市场基金经理 Say-Do Gap 红黑榜与典型案例看板生成器（visualization/visualizer.py）：
    1. 彻底脱离 Jupyter 依赖与旧版证监会分类，直接读取申万31行业最终回归面板 (final_regression_panel_3d.csv)；
    2. 置顶呈现【言行背离黑榜 Top 15（高危漂移/唱多出货）】与【言行一致红榜 Top 15（知行合一典范）】；
    3. 自动挂载基金代码、基金名称/经理、覆盖报告期数、平均背离度与最极端偏离行业案例，输出独立 HTML 网页。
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

    def _load_fund_meta_map(self) -> dict:
        """从本地 CSMAR 主体信息表、份额类别表与基金经理表自动提取真实基金简称与经理姓名"""
        import glob
        meta = {}

        # 1. 自动扫描主体信息表与份额类别表提取真实基金简称
        for sub_dir in ["基金主体信息表154404889", "基金份额类别信息表154343939"]:
            folder = os.path.join("data/raw/quantitative_market", sub_dir)
            if not os.path.exists(folder):
                continue
            for fp in sorted(glob.glob(os.path.join(folder, "*.csv"))):
                try:
                    df_info = pd.read_csv(fp, dtype=str, low_memory=False)
                    if "MasterFundCode" not in df_info.columns:
                        continue
                    name_col = next((c for c in ["ShortName", "FundShortName", "FullName", "FundName"] if c in df_info.columns), None)
                    if not name_col:
                        continue
                    df_info = df_info.dropna(subset=["MasterFundCode", name_col]).copy()
                    df_info["MasterFundCode"] = df_info["MasterFundCode"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
                    # 优先取主份额行 (Symbol == MasterFundCode) 以获得最干净的主基金简称
                    if "Symbol" in df_info.columns:
                        df_info["Symbol"] = df_info["Symbol"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
                        df_info["is_main"] = (df_info["Symbol"] == df_info["MasterFundCode"]).astype(int)
                        df_info = df_info.sort_values(["MasterFundCode", "is_main"], ascending=[True, False])
                    for _, r in df_info.drop_duplicates("MasterFundCode").iterrows():
                        code = r["MasterFundCode"]
                        fname = str(r[name_col]).strip()
                        if fname and fname != "nan" and code not in meta:
                            meta[code] = {"fund_name": fname, "manager": "主动权益团队"}
                except Exception:
                    continue

        # 2. 提取在任或最近一任基金经理姓名
        mgr_dir = "data/raw/quantitative_market/基金经理文件152958757"
        if os.path.exists(mgr_dir):
            dfs = []
            for fp in sorted(glob.glob(os.path.join(mgr_dir, "*.csv"))):
                try:
                    dfs.append(pd.read_csv(fp, usecols=["MasterFundCode", "FullName", "ServiceEndDate"], dtype=str))
                except Exception:
                    continue
            if dfs:
                df_m = pd.concat(dfs, ignore_index=True).dropna(subset=["MasterFundCode", "FullName"])
                df_m["MasterFundCode"] = df_m["MasterFundCode"].str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
                df_m["is_active"] = df_m["ServiceEndDate"].isna().astype(int)
                df_m = df_m.sort_values(["MasterFundCode", "is_active", "ServiceEndDate"], ascending=[True, False, False])
                for code, grp in df_m.groupby("MasterFundCode"):
                    mgr_names = "、".join(grp["FullName"].dropna().unique()[:2])
                    if code not in meta:
                        meta[code] = {"fund_name": f"基金{code}", "manager": mgr_names}
                    else:
                        meta[code]["manager"] = mgr_names
        return meta

    def _summarize_fund_rankings(self) -> pd.DataFrame:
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

        # 按持仓权重加权计算每条观测的贡献度
        w_c = pd.to_numeric(sub.get("Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        w_p = pd.to_numeric(sub.get("Prev_Weight_Pct", 0.0), errors="coerce").fillna(0.0)
        sub["fw"] = w_c + w_p + 5.0
        sub["w_gap"] = sub[gap_col] * sub["fw"]

        # 找出每只基金历史上背离最极端的代表性行业事件
        idx_max = sub.groupby("MasterFundCode")[gap_col].idxmax()
        worst_events = sub.loc[idx_max, ["MasterFundCode", "EndDate", "Industry", "say_forward_lag1", "Active_Weight_Change"]].set_index("MasterFundCode")

        fund_agg = sub.groupby("MasterFundCode", as_index=False).agg(
            w_gap_sum=("w_gap", "sum"),
            fw_sum=("fw", "sum"),
            n_periods=("EndDate", "nunique"),
            avg_past_say=("say_past_score", "mean"),
            avg_fwd_say=("say_forward_score", "mean"),
        )
        fund_agg["Weighted_Gap"] = fund_agg["w_gap_sum"] / fund_agg["fw_sum"]

        # 过滤至少观测满 3 个季度的基金，确保排名稳健
        fund_agg = fund_agg[fund_agg["n_periods"] >= 3].copy()
        fund_agg = fund_agg.merge(worst_events, on="MasterFundCode", how="left")

        meta_map = self._load_fund_meta_map()
        fund_agg["FundName"] = fund_agg["MasterFundCode"].map(lambda c: meta_map.get(c, {}).get("fund_name", f"基金{c}"))
        fund_agg["ManagerName"] = fund_agg["MasterFundCode"].map(lambda c: meta_map.get(c, {}).get("manager", "主动权益团队"))
        fund_agg["Weighted_Gap"] = fund_agg["w_gap_sum"] / fund_agg["fw_sum"]
        # 映射为直观的 [0, 100] 百分制言行背离指数（严格单调保序，满分 100 分）
        fund_agg["Gap_Index_100"] = 100.0 * np.tanh(fund_agg["Weighted_Gap"] / 2.0)

        return fund_agg.sort_values("Weighted_Gap", ascending=False).reset_index(drop=True)

    @staticmethod
    def _build_table_rows(df_slice: pd.DataFrame, is_black_list: bool = True) -> str:
        rows_html = ""
        for rank, (_, r) in enumerate(df_slice.iterrows(), 1):
            code = r["MasterFundCode"]
            fname = r["FundName"]
            mgr = r["ManagerName"]
            # gap_val = float(r["Weighted_Gap"])
            gap_val = float(r["Gap_Index_100"])
            periods = int(r["n_periods"])
            w_date = str(r.get("EndDate", ""))
            w_ind = str(r.get("Industry", ""))
            fwd_s = r.get("say_forward_lag1", np.nan)
            act_do = r.get("Active_Weight_Change", np.nan)

            if is_black_list:
                badge_bg = "#dc2626" if rank <= 3 else "#64748b"
                score_color = "#dc2626"
                case_desc = (
                    f"<b>{w_date} [{w_ind}]</b>：上期展望情绪 <code>{fwd_s:+.2f}</code>，本期实际主动调仓 <code>{act_do:+.2f}%</code>"
                    if pd.notna(fwd_s) and pd.notna(act_do)
                    else f"<b>{w_date} [{w_ind}]</b>：出现显著战略调仓偏离"
                )
            else:
                badge_bg = "#059669" if rank <= 3 else "#64748b"
                score_color = "#059669"
                case_desc = f"覆盖 <b>{periods}</b> 个报告期，核心重仓行业言行高度吻合，无明显风格漂移"

            rows_html += f"""
            <tr style="border-bottom: 1px solid #e2e8f0;">
                <td style="padding: 12px 14px; text-align: center;">
                    <span style="background: {badge_bg}; color: #fff; padding: 3px 9px; border-radius: 4px; font-size: 12px; font-weight: 700;">TOP {rank}</span>
                </td>
                <td style="padding: 12px 14px; font-weight: 700; color: #0f172a;">
                    {code} · {fname} <span style="color: #1d4ed8; font-weight: 600;">[{mgr}]</span>
                </td>
                <td style="padding: 12px 14px; text-align: center; font-family: monospace; font-size: 15px; font-weight: 800; color: {score_color};">
                    {gap_val:.2f} 分
                </td>
                <td style="padding: 12px 14px; text-align: center; color: #475569; font-weight: 600;">
                    {periods} 季
                </td>
                <td style="padding: 12px 14px; font-size: 13.5px; color: #1e293b;">
                    {case_desc}
                </td>
            </tr>
            """
        return rows_html

    def generate_leaderboard_html(self) -> str:
        df_rank = self._summarize_fund_rankings()
        if df_rank.empty:
            print("⚠️ 暂无足够数据生成排行榜。")
            return ""

        top_black = df_rank.head(15)
        top_red = df_rank.tail(15).iloc[::-1]

        black_rows = self._build_table_rows(top_black, is_black_list=True)
        red_rows = self._build_table_rows(top_red, is_black_list=False)

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Say-Do Gap 全市场基金经理言行一致性排行榜 (v2.5)</title>
<style>
  body {{ font-family: "PingFang SC", "Microsoft YaHei", sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .container {{ max-width: 1180px; margin: 0 auto; background: #ffffff; padding: 36px 44px; border-radius: 10px; box-shadow: 0 4px 18px rgba(0,0,0,0.06); }}
  h1 {{ font-size: 23px; margin: 0 0 6px 0; border-bottom: 2px solid #1e3a8a; padding-bottom: 12px; }}
  .sub {{ color: #64748b; font-size: 14px; margin-bottom: 28px; }}
  .section-box {{ margin-bottom: 36px; border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; }}
  .section-header-red {{ background: #fef2f2; border-bottom: 1px solid #fecaca; padding: 16px 20px; }}
  .section-header-green {{ background: #ecfdf5; border-bottom: 1px solid #a7f3d0; padding: 16px 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th {{ background: #f8fafc; padding: 12px 14px; text-align: left; border-bottom: 2px solid #cbd5e1; color: #334155; font-weight: 700; }}
</style>
</head>
<body>
<div class="container">
  <h1>🏆 公募基金经理“言行一致性”全市场红黑榜（申万2021一级行业口径 · v2.5）</h1>
  <div class="sub">基于大模型语义结构化提取与持仓权重剥离被动漂移算法 · 已覆盖 {len(df_rank):,} 只连续披露主动权益基金</div>
  <div style="background:#f1f5f9; border-left:4px solid #1e3a8a; padding:12px 18px; margin-bottom:24px; border-radius:4px; font-size:13.5px; color:#334155; line-height:1.6;">
    <b>📐 指标定义与满分说明（0–100 分制）：</b>
    先对单行业前瞻情绪与下期实际主动调仓做截面 Z-score 标准化，计算行业背离度 <code>Gap<sub>i,j,t</sub> = |Z(Say_Forward<sub>i,j,t-1</sub>) - Z(Active_Do<sub>i,j,t</sub>)|</code>；再按基金重仓权重加权汇总得到原始背离度，最后通过单调保序映射 <code>Index = 100 × tanh(Weighted_Gap / 2)</code> 转化为 <b>0–100 分（理论满分 100 分，分数越高代表“唱多出货/言行背离”越严重，越接近 0 代表知行合一）</b>。
  </div>

  <div class="section-box">
    <div class="section-header-red">
      <h2 style="margin:0; font-size:18px; color:#b91c1c;">🔥 言行背离黑榜 TOP 15（战略性隐蔽 / 唱多出货最显著）</h2>
      <p style="margin:4px 0 0 0; font-size:13px; color:#7f1d1d;">按重仓加权事前承诺背离度降序排列，数值越高代表公开展望与下期实际主动调仓反差越大</p>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:90px; text-align:center;">排名</th>
          <th style="width:270px;">基金代码 / 简称 / 经理</th>
          <th style="width:140px; text-align:center;">言行背离指数 (0-100)</th>
          <th style="width:90px; text-align:center;">观测跨度</th>
          <th>典型战略背离切片（上期展望 vs 本期主动调仓）</th>
        </tr>
      </thead>
      <tbody>{black_rows}</tbody>
    </table>
  </div>

  <div class="section-box">
    <div class="section-header-green">
      <h2 style="margin:0; font-size:18px; color:#047857;">💎 知行合一红榜 TOP 15（言行高度一致典范）</h2>
      <p style="margin:4px 0 0 0; font-size:13px; color:#065f46;">按重仓加权事前承诺背离度升序排列，公开展望与实际调仓方向高度契合</p>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:90px; text-align:center;">排名</th>
          <th style="width:270px;">基金代码 / 简称 / 经理</th>
          <th style="width:140px; text-align:center;">言行背离指数 (0-100)</th>
          <th style="width:90px; text-align:center;">观测跨度</th>
          <th>长期配置特征摘要</th>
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
        print(f"🎉 独立基金经理红黑榜网页已生成 -> {self.output_html}")
        return self.output_html


if __name__ == "__main__":
    SayDoLeaderboardRenderer().generate_leaderboard_html()
