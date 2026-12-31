import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

# 自动将项目根目录加入搜索路径，确保单独运行时也能找到 config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.variables_registry import COLUMN_RENAME_MAP, get_table1_display_dict

# 配置中文字体与学术图表样式（兼容 macOS 苹方/黑体）
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 📌 全局单点版本号配置（以后升级版本只需修改此处 1 个变量）
# ============================================================
REPORT_VERSION = "v2.6"


class AcademicReportGenerator:
  """实证研究汇报生成器（放置于 visualization/academic_report_generator.py）：

  自动读取全局变量注册中心与回归输出，一键生成：
  1. 导师汇报专用 HTML 学术报告（含公式、模型、Table 1 描述性统计、Table 2 基准回归、Table 3 异质性机制三线表及双联图）
  2. 独立三线表 CSV 文件备查
  """

  def __init__(
      self,
      panel_csv: str = "data/processed/final_regression_panel_3d.csv",
      reg_summary_csv: str = "data/processed/regression_results/regression_results_summary.csv",
      het_summary_csv: str = "data/processed/regression_results/heterogeneity_mechanism_summary.csv",
      inter_summary_csv: str = "data/processed/regression_results/interaction_effects_summary.csv",
      rob_summary_csv: str = "data/processed/regression_results/robustness_consequence_summary.csv",
      bt_promise_csv: str = "data/processed/backtest_results/quintile_performance_summary_promise_equal.csv",
      bt_past_csv: str = "data/processed/backtest_results/quintile_performance_summary_past_equal.csv",
      output_dir: str = "visualization/report_v2",
      version: str = REPORT_VERSION,

  ):
    self.panel_csv = panel_csv
    self.reg_summary_csv = reg_summary_csv
    self.het_summary_csv = het_summary_csv
    self.inter_summary_csv = inter_summary_csv
    self.rob_summary_csv = rob_summary_csv
    self.bt_promise_csv = bt_promise_csv
    self.bt_past_csv = bt_past_csv
    self.output_dir = output_dir
    self.version = version
    os.makedirs(self.output_dir, exist_ok=True)

  

  def build_descriptive_stats(self, df: pd.DataFrame) -> pd.DataFrame:
    """自动从全局变量注册中心读取所有变量，生成学术标准描述性统计三线表"""
    df = df.rename(columns=COLUMN_RENAME_MAP).copy()
    if "FundAge" in df.columns and df["FundAge"].isna().any():
      df["FundAge"] = df["FundAge"].fillna(df["FundAge"].median())

    target_vars = get_table1_display_dict()
    stats_rows = []
    for col, label in target_vars.items():
      if col not in df.columns:
        continue
      s = pd.to_numeric(df[col], errors="coerce").dropna()
      if s.empty:
        continue
      stats_rows.append({
          "变量名称 (Variable)": label,
          "观测数 (N)": f"{len(s):,}",
          "均值 (Mean)": f"{s.mean():.4f}",
          "标准差 (SD)": f"{s.std():.4f}",
          "25分位数 (P25)": f"{s.quantile(0.25):.4f}",
          "中位数 (Median)": f"{s.median():.4f}",
          "75分位数 (P75)": f"{s.quantile(0.75):.4f}",
      })

    return pd.DataFrame(stats_rows)

  def build_academic_reg_table(self, reg_df: pd.DataFrame) -> pd.DataFrame:
    """将横向基准回归汇总 CSV 转置为标准学术纵向三线表"""
    var_display_map = [
        ("say_past_score", "Say_Past_t (事后归因情绪)"),
        ("say_forward_lag1", "Say_Forward_{t-1} (滞后一期展望)"),
        ("Gap_Expectation", "Gap_Expectation (跨期预期偏差)"),
        ("say_past_filled", "Say_Past_Filled (全样本零填充情绪)"),
        ("past_mentioned", "Past_Mentioned (选择性披露哑变量)"),
    ]

    model_cols = [
        "(1) 事后言行一致",
        "(2) 事前承诺兑现",
        "(3) 跨期预期偏差",
        "(4) 选择性披露检验",
    ]
    actual_cols = model_cols[: len(reg_df)]

    rows = []
    for var_prefix, display_name in var_display_map:
      coef_row = {"解释变量 / 模型设定": display_name}
      t_row = {"解释变量 / 模型设定": ""}
      has_any_val = False

      for idx, col_title in enumerate(actual_cols):
        r = reg_df.iloc[idx]
        coef_val = r.get(f"{var_prefix}_Coef", np.nan)
        t_val = r.get(f"{var_prefix}_t", np.nan)
        if pd.notna(coef_val) and str(coef_val) != "nan":
          coef_row[col_title] = str(coef_val)
          t_row[col_title] = str(t_val) if pd.notna(t_val) else ""
          has_any_val = True
        else:
          coef_row[col_title] = ""
          t_row[col_title] = ""

      if has_any_val:
        rows.append(coef_row)
        rows.append(t_row)

    meta_specs = [
        ("控制变量 (Controls)", lambda r: "Yes (12项)" if "Controls" in str(r.get("FE_Mode", "")) else "No (小样本基准)"),
        ("基金固定效应 (Fund FE)", lambda r: "Yes" if "Fund" in str(r.get("FE_Mode", "")) else "No"),
        ("行业固定效应 (Industry FE)", lambda r: "Yes" if "Ind" in str(r.get("FE_Mode", "")) else "No"),
        ("时间固定效应 (Time FE)", lambda r: "Yes" if "Time" in str(r.get("FE_Mode", "")) else "No"),
        ("聚类标准误 (Cluster SE)", lambda r: "Fund Level"),
        ("覆盖基金数 (Funds)", lambda r: f"{int(r['N_Funds'])}"),
        ("观测样本量 (Observations)", lambda r: f"{int(r['N_Obs']):,}"),
        ("拟合优度 (R-squared)", lambda r: f"{float(r['R2']):.4f}"),
        (
            "调整后 R² (Adj. R-squared)",
            lambda r: (
                f"{float(r['Adj_R2']):.4f}"
                if "Adj_R2" in r and pd.notna(r["Adj_R2"])
                else "N/A"
            ),
        ),
    ]

    for label, extractor in meta_specs:
      m_row = {"解释变量 / 模型设定": label}
      for idx, col_title in enumerate(actual_cols):
        m_row[col_title] = extractor(reg_df.iloc[idx])
      rows.append(m_row)

    return pd.DataFrame(rows)

  def build_heterogeneity_table(self, het_df: pd.DataFrame) -> pd.DataFrame:
    """自动将异质性与战略性披露机制汇总表转置为标准学术纵向三线表（Table 3）"""
    if het_df is None or het_df.empty:
      return pd.DataFrame()

    # 只剥离首个前缀（如 E1a_ / E2_机构监督a_），保留完整括号与核心命名
    col_titles = []
    for idx, spec in enumerate(het_df["Specification"], 1):
      s = str(spec)
      clean_name = s.split("_")[-1] if not s.startswith("E1") else s.split("_", 1)[-1]
      col_titles.append(f"({idx}) {clean_name}")

    var_display_map = [
        ("say_fwd_filled", "Say_Fwd_Filled (事前展望情绪)"),
        ("fwd_mentioned", "Fwd_Mentioned (事前提及哑变量)"),
        ("Delta_Say_Past", "ΔSay_Past_t (事后情绪边际变动)"),
        ("Delta_Say_Forward", "ΔSay_Forward_t (事前展望边际变动)"),
        ("say_past_filled", "Say_Past_Filled (事后归因情绪)"),
        ("past_mentioned", "Past_Mentioned (选择性披露哑变量)"),
    ]

    rows = []
    for var_prefix, display_name in var_display_map:
      coef_row = {"解释变量 / 机制分组": display_name}
      t_row = {"解释变量 / 机制分组": ""}
      has_any_val = False

      for idx, col_title in enumerate(col_titles):
        r = het_df.iloc[idx]
        coef_val = r.get(f"{var_prefix}_Coef", np.nan)
        t_val = r.get(f"{var_prefix}_t", np.nan)
        if pd.notna(coef_val) and str(coef_val) != "nan":
          coef_row[col_title] = str(coef_val)
          t_row[col_title] = str(t_val) if pd.notna(t_val) else ""
          has_any_val = True
        else:
          coef_row[col_title] = ""
          t_row[col_title] = ""

      if has_any_val:
        rows.append(coef_row)
        rows.append(t_row)

    meta_specs = [
        ("控制变量与三重固定效应", lambda r: "Yes" if "Controls" in str(r.get("FE_Mode", "")) else "Baseline"),
        ("覆盖基金数 (Funds)", lambda r: f"{int(r['N_Funds'])}"),
        ("观测样本量 (Observations)", lambda r: f"{int(r['N_Obs']):,}"),
        ("拟合优度 (R-squared)", lambda r: f"{float(r['R2']):.4f}"),
    ]
    for label, extractor in meta_specs:
      m_row = {"解释变量 / 机制分组": label}
      for idx, col_title in enumerate(col_titles):
        m_row[col_title] = extractor(het_df.iloc[idx])
      rows.append(m_row)

    return pd.DataFrame(rows)

  def build_interaction_table(self, inter_df: pd.DataFrame) -> pd.DataFrame:
    """自动将调节变量交乘项汇总表转置为标准学术纵向三线表（Table 4）"""
    if inter_df is None or inter_df.empty:
      return pd.DataFrame()

    col_titles = []
    for idx, spec in enumerate(inter_df["Specification"], 1):
      s = str(spec)
      clean_name = s.split("_")[-1] if "_" in s else s
      col_titles.append(f"({idx}) {clean_name}")

    var_specs = [
        ("say_past_filled", "Say_Past_Filled (主效应：事后情绪)"),
        ("past_mentioned", "Past_Mentioned (主效应：选择性披露)"),
        ("Say_x_Low_Inst_Dummy", "Say_Past × Low_Inst (散户主导交乘)"),
        ("Ment_x_Low_Inst_Dummy", "Mentioned × Low_Inst (散户披露交乘)"),
        ("Say_x_Low_Return_Dummy", "Say_Past × Low_Return (业绩落后交乘)"),
        ("Ment_x_Low_Return_Dummy", "Mentioned × Low_Return (业绩披露交乘)"),
        ("Say_x_Junior_Mgr_Dummy", "Say_Past × Junior_Mgr (新锐经理交乘)"),
        ("Ment_x_Junior_Mgr_Dummy", "Mentioned × Junior_Mgr (新锐披露交乘)"),
        ("Say_x_Low_Insiders_Dummy", "Say_Past × Low_Insiders (低自购交乘)"),
        ("Ment_x_Low_Insiders_Dummy", "Mentioned × Low_Insiders (低自购披露交乘)"),
        ("Say_x_Bear_Dummy", "Say_Past × Bear_Dummy (熊市压力交乘)"),
        ("Ment_x_Bear_Dummy", "Mentioned × Bear_Dummy (熊市披露交乘)"),
    ]

    rows = []
    for var_prefix, display_name in var_specs:
      coef_row = {"解释变量 / 交互项": display_name}
      t_row = {"解释变量 / 交互项": ""}
      has_any_val = False

      for idx, col_title in enumerate(col_titles):
        r = inter_df.iloc[idx]
        coef_val = r.get(f"{var_prefix}_Coef", np.nan)
        t_val = r.get(f"{var_prefix}_t", np.nan)
        if pd.notna(coef_val) and str(coef_val) != "nan":
          coef_row[col_title] = str(coef_val)
          t_row[col_title] = str(t_val) if pd.notna(t_val) else ""
          has_any_val = True
        else:
          coef_row[col_title] = ""
          t_row[col_title] = ""

      if has_any_val:
        rows.append(coef_row)
        rows.append(t_row)

    meta_specs = [
        ("调节变量主效应与控制变量", lambda r: "Yes" if "Controls" in str(r.get("FE_Mode", "")) else "Baseline"),
        ("三重固定效应 (Fund/Ind/Time)", lambda r: "Yes"),
        ("覆盖基金数 (Funds)", lambda r: f"{int(r['N_Funds'])}"),
        ("观测样本量 (Observations)", lambda r: f"{int(r['N_Obs']):,}"),
        ("拟合优度 (R-squared)", lambda r: f"{float(r['R2']):.4f}"),
    ]
    for label, extractor in meta_specs:
      m_row = {"解释变量 / 交互项": label}
      for idx, col_title in enumerate(col_titles):
        m_row[col_title] = extractor(inter_df.iloc[idx])
      rows.append(m_row)

    return pd.DataFrame(rows)

  def build_robustness_table(self, rob_df: pd.DataFrame) -> pd.DataFrame:
    """自动将稳健性与经济后果汇总表转置为标准学术纵向三线表（Table 5）"""
    if rob_df is None or rob_df.empty:
      return pd.DataFrame()

    col_titles = []
    for idx, spec in enumerate(rob_df["Specification"], 1):
      s = str(spec)
      clean_name = s.split("_", 1)[-1] if "_" in s else s
      col_titles.append(f"({idx}) {clean_name}")

    var_specs = [
        ("say_past_filled", "Say_Past_Filled (事后情绪水平)"),
        ("past_mentioned", "Past_Mentioned (选择性披露哑变量)"),
        ("Avg_Say_Past", "Avg_Say_Past (基金平均事后情绪)"),
        ("Mentioned_Count", "Mentioned_Count (报告点名行业总数)"),
        ("Fund_Say_Do_Gap", "Fund_Say_Do_Gap (基金加权背离度)"),
        ("Fund_Say_Do_Gap_Sq", "Fund_Say_Do_Gap² (背离度平方项)"),
    ]

    rows = []
    for var_prefix, display_name in var_specs:
      coef_row = {"解释变量 / 稳健性设定": display_name}
      t_row = {"解释变量 / 稳健性设定": ""}
      has_any_val = False

      for idx, col_title in enumerate(col_titles):
        r = rob_df.iloc[idx]
        coef_val = r.get(f"{var_prefix}_Coef", np.nan)
        t_val = r.get(f"{var_prefix}_t", np.nan)
        if pd.notna(coef_val) and str(coef_val) != "nan":
          coef_row[col_title] = str(coef_val)
          t_row[col_title] = str(t_val) if pd.notna(t_val) else ""
          has_any_val = True
        else:
          coef_row[col_title] = ""
          t_row[col_title] = ""

      if has_any_val:
        rows.append(coef_row)
        rows.append(t_row)

    meta_specs = [
        ("控制变量与固定效应", lambda r: str(r.get("FE_Mode", ""))),
        ("覆盖基金数 (Funds)", lambda r: f"{int(r['N_Funds'])}"),
        ("观测样本量 (Observations)", lambda r: f"{int(r['N_Obs']):,}"),
        ("拟合优度 (R-squared)", lambda r: f"{float(r['R2']):.4f}"),
    ]
    for label, extractor in meta_specs:
      m_row = {"解释变量 / 稳健性设定": label}
      for idx, col_title in enumerate(col_titles):
        m_row[col_title] = extractor(rob_df.iloc[idx])
      rows.append(m_row)

    return pd.DataFrame(rows)

  def generate_academic_figures(self, df: pd.DataFrame) -> str:
    """绘制高清学术双联图（图A采用基点bps高精度展示，图B采用Binscatter+二次非线性拟合）"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # ---------------- 图 A：选择性披露效应（转为基点 bps，1% = 100 bps，消除 0.00% 视觉扁平） ----------------
    ax1 = axes[0]
    sub_a = df.dropna(subset=["past_mentioned", "Weight_Change_Pct"]).copy()
    sub_a["Weight_Change_Bps"] = pd.to_numeric(sub_a["Weight_Change_Pct"], errors="coerce") * 100.0
    grp = sub_a.groupby("past_mentioned")["Weight_Change_Bps"].agg(["mean", "sem", "count"]).reset_index()

    labels = ["保持沉默未提及\n(Past_Mentioned = 0)", "报告中明确提及\n(Past_Mentioned = 1)"]
    means = [
        grp.loc[grp["past_mentioned"] == i, "mean"].values[0]
        if i in grp["past_mentioned"].values
        else 0.0
        for i in [0, 1]
    ]
    sems = [
        grp.loc[grp["past_mentioned"] == i, "sem"].values[0]
        if i in grp["past_mentioned"].values
        else 0.0
        for i in [0, 1]
    ]
    counts = [
        int(grp.loc[grp["past_mentioned"] == i, "count"].values[0])
        if i in grp["past_mentioned"].values
        else 0
        for i in [0, 1]
    ]

    bars = ax1.bar(
        labels,
        means,
        yerr=[1.96 * s for s in sems],
        capsize=6,
        width=0.42,
        color=["#94a3b8", "#1e3a8a"],
        edgecolor="#1e293b",
        linewidth=0.8,
        alpha=0.92,
    )
    ax1.axhline(0, color="#64748b", linestyle="--", linewidth=0.9)
    ax1.set_ylabel("行业持仓权重环比变动均值 ΔWeight (bps)", fontsize=10.5, fontweight="bold")
    ax1.set_title("图 A：选择性披露效应（提及 vs 沉默的调仓差异）", fontsize=11.5, fontweight="bold", pad=12)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    span = max([abs(m) + 1.96 * s for m, s in zip(means, sems)] + [0.5])
    pad_offset = span * 0.08
    for bar, m, s, c in zip(bars, means, sems, counts):
      ci = 1.96 * s
      if m >= 0:
        y_pos = m + ci + pad_offset
        va_align = "bottom"
      else:
        y_pos = m - ci - pad_offset
        va_align = "top"
      ax1.text(
          bar.get_x() + bar.get_width() / 2,
          y_pos,
          f"{m:+.2f} bps\n(N={c:,})",
          ha="center",
          va=va_align,
          fontsize=9.5,
          fontweight="bold",
      )

    y_min = min([m - 1.96 * s for m, s in zip(means, sems)]) - span * 0.35
    y_max = max([m + 1.96 * s for m, s in zip(means, sems)]) + span * 0.35
    ax1.set_ylim(y_min, y_max)

    # ---------------- 图 B：跨期预期偏差与调仓的非线性 Binscatter + 二次拟合 ----------------
    ax2 = axes[1]
    sub_gap = df.dropna(subset=["Gap_Expectation", "Weight_Change_Pct"]).copy()
    if len(sub_gap) >= 10:
      x_vals = pd.to_numeric(sub_gap["Gap_Expectation"], errors="coerce")
      y_vals = pd.to_numeric(sub_gap["Weight_Change_Pct"], errors="coerce")
      valid_mask = x_vals.notna() & y_vals.notna()
      x_vals, y_vals = x_vals[valid_mask], y_vals[valid_mask]

      if len(x_vals) > 15000:
        sample_idx = np.random.RandomState(42).choice(len(x_vals), 15000, replace=False)
        ax2.scatter(
            x_vals.iloc[sample_idx], y_vals.iloc[sample_idx],
            color="#0f766e", s=14, alpha=0.14, edgecolors="none", label="原始样本分布包络"
        )
      else:
        ax2.scatter(
            x_vals, y_vals,
            color="#0f766e", s=18, alpha=0.18, edgecolors="none", label="原始样本分布包络"
        )

      z2 = np.polyfit(x_vals, y_vals, 2)
      p2 = np.poly1d(z2)
      x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
      ax2.plot(
          x_line, p2(x_line),
          color="#dc2626", linestyle="-", linewidth=2.2,
          label=f"二次非线性拟合 (二次项={z2[0]:+.4f})"
      )

      try:
        sub_bin = pd.DataFrame({"x": x_vals, "y": y_vals})
        sub_bin["bin"] = pd.qcut(sub_bin["x"], q=18, duplicates="drop")
        bin_stats = sub_bin.groupby("bin", observed=True).agg(
            x_mean=("x", "mean"),
            y_mean=("y", "mean"),
            y_sem=("y", "sem"),
        ).dropna()
        ax2.errorbar(
            bin_stats["x_mean"], bin_stats["y_mean"],
            yerr=1.96 * bin_stats["y_sem"],
            fmt="o", color="#1e3a8a", ecolor="#3b82f6",
            elinewidth=1.3, capsize=3, markersize=5.5, zorder=5,
            label="分箱均值 (Binscatter ±95%CI)"
        )
      except Exception:
        pass

      ax2.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.5, loc="upper right")
    else:
      ax2.text(0.5, 0.5, "跨期双期重叠样本扩充中...", ha="center", va="center", transform=ax2.transAxes)

    ax2.axhline(0, color="#64748b", linestyle="--", linewidth=0.8)
    ax2.axvline(0, color="#64748b", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("跨期预期偏差 Gap_Expectation = Say_Past_t - Say_Forward_{t-1}", fontsize=10, fontweight="bold")
    ax2.set_ylabel("当期行业权重变动 ΔWeight_t (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("图 B：跨期预期修正与实际调仓的非线性关系", fontsize=11.5, fontweight="bold", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=2.0)
    fig_path = os.path.join(self.output_dir, "say_do_empirical_figures.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    return fig_path


  def generate_html_report(self) -> str:
    """生成完整图文网页学术报告（含 Table 1、Table 2、Table 3 异质性检验及机制图）"""
    df_panel = pd.read_csv(self.panel_csv, dtype={"MasterFundCode": str})
    df_reg = pd.read_csv(self.reg_summary_csv)

    desc_df = self.build_descriptive_stats(df_panel)
    reg_table_df = self.build_academic_reg_table(df_reg)
    fig_path = self.generate_academic_figures(df_panel)
    fig_filename = os.path.basename(fig_path)

    desc_df.to_csv(os.path.join(self.output_dir, "table1_descriptive_stats.csv"), index=False, encoding="utf-8-sig")
    reg_table_df.to_csv(os.path.join(self.output_dir, "table2_regression_three_line.csv"), index=False, encoding="utf-8-sig")

    het_section_html = ""
    if os.path.exists(self.het_summary_csv):
      df_het = pd.read_csv(self.het_summary_csv)
      het_table_df = self.build_heterogeneity_table(df_het)
      if not het_table_df.empty:
        het_table_df.to_csv(
            os.path.join(self.output_dir, "table3_heterogeneity_three_line.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        het_section_html = f"""
  <h2>五、 机制剖析与异质性分组检验（Table 3）</h2>
  {het_table_df.to_html(index=False, classes="three-line compact-table", border=0)}
  <div class="table-note">注：列 (1)-(2) 检验事前展望对当期及下期调仓的战略性披露倾向；列 (3)-(4) 检验连续季度情绪边际一阶差分效应；列 (5)-(6) 按机构持仓占比中位数划分外部监督强度；列 (7)-(8) 按滞后一期业绩中位数划分业绩压力；列 (9)-(10) 按基金经理平均任期中位数划分职业生涯担忧程度；列 (11)-(12) 按基金从业人员自购比例中位数划分内部人利益绑定强度；列 (13)-(14) 按市场季度平均收益率正负划分牛市与熊市周期。</div>

  """

    inter_section_html = ""
    if os.path.exists(self.inter_summary_csv):
      df_inter = pd.read_csv(self.inter_summary_csv)
      inter_table_df = self.build_interaction_table(df_inter)
      if not inter_table_df.empty:
        inter_table_df.to_csv(
            os.path.join(self.output_dir, "table4_interaction_three_line.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        inter_section_html = f"""
  <h2>六、 调节效应与交乘项稳健性检验（Table 4）</h2>
  {inter_table_df.to_html(index=False, classes="three-line compact-table", border=0)}
  <div class="table-note">注：列 (1)-(5) 分别引入散户主导（Low_Inst）、前期业绩落后（Low_Return）、新锐经理（Junior_Mgr）、低内部人自购（Low_Insiders）及熊市压力（Bear_Dummy）五个 0/1 调节哑变量及其与核心解释变量的交乘项，所有模型均控制调节变量主效应、12 项控制变量及基金、行业、时间三重固定效应。</div>
"""

    rob_section_html = ""
    if os.path.exists(self.rob_summary_csv):
      df_rob = pd.read_csv(self.rob_summary_csv)
      rob_table_df = self.build_robustness_table(df_rob)
      if not rob_table_df.empty:
        rob_table_df.to_csv(
            os.path.join(self.output_dir, "table5_robustness_three_line.csv"),
            index=False,
            encoding="utf-8-sig",
        )
        rob_section_html = f"""
  <h2>七、 稳健性与经济后果检验（Table 5）</h2>
  {rob_table_df.to_html(index=False, classes="three-line compact-table", border=0)}
  <div class="table-note">注：列 (1)-(2) 分别采用“仅保留季报（Quarterly Only）”与“最新披露覆盖（Latest Wins）”替换主回归的指数衰减加权口径；列 (3) 进一步控制“行业×时间”高维交互固定效应以吸收行业轮动冲击；列 (4)-(5) 在基金层面检验报告披露特征对下一季度资金净流入（Net_Flow_t+1）与下期基金收益率（Ret_t+1）的经济后果。</div>
"""
    bt_section_html = ""
    if os.path.exists(self.bt_promise_csv):
      df_bt_prom = pd.read_csv(self.bt_promise_csv)
      prom_img_html = (
          '<div style="text-align:center; margin:18px 0;"><img src="backtest_nav_promise_equal.png" '
          'style="max-width:96%; border:1px solid #e2e8f0; border-radius:6px;"/></div>'
          if os.path.exists(os.path.join(self.output_dir, "backtest_nav_promise_equal.png"))
          else ""
      )
      past_table_html = ""
      if os.path.exists(self.bt_past_csv):
        df_bt_past = pd.read_csv(self.bt_past_csv)
        past_table_html = f"""
  <h3>Panel B：事后归因诚实偏离度（Past Gap）五分位组合绩效</h3>
  {df_bt_past.to_html(index=False, classes="three-line compact-table", border=0)}
"""
    bt_section_html = ""
    if os.path.exists(self.bt_promise_csv):
      df_bt_prom = pd.read_csv(self.bt_promise_csv)
      prom_eq_img = (
          '<div style="text-align:center; margin:16px 0 26px 0;"><img src="backtest_nav_promise_equal.png" '
          'style="max-width:96%; border:1px solid #e2e8f0; border-radius:6px;"/></div>'
          if os.path.exists(os.path.join(self.output_dir, "backtest_nav_promise_equal.png"))
          else ""
      )

      # Panel B: 事前承诺背离（规模加权 value）
      prom_val_csv = self.bt_promise_csv.replace("promise_equal", "promise_value")
      prom_val_html = ""
      if os.path.exists(prom_val_csv):
        df_bt_val = pd.read_csv(prom_val_csv)
        prom_val_img = (
            '<div style="text-align:center; margin:16px 0 26px 0;"><img src="backtest_nav_promise_value.png" '
            'style="max-width:96%; border:1px solid #e2e8f0; border-radius:6px;"/></div>'
            if os.path.exists(os.path.join(self.output_dir, "backtest_nav_promise_value.png"))
            else ""
        )
        prom_val_html = f"""
  <h3>Panel B：事前承诺背离度 · 规模加权组合绩效（Promise Gap · Value-Weighted）</h3>
  {df_bt_val.to_html(index=False, classes="three-line compact-table", border=0)}
  {prom_val_img}
"""

      # Panel C: 事后归因诚实偏离（等权 equal）
      past_table_html = ""
      if os.path.exists(self.bt_past_csv):
        df_bt_past = pd.read_csv(self.bt_past_csv)
        past_img = (
            '<div style="text-align:center; margin:16px 0 20px 0;"><img src="backtest_nav_past_equal.png" '
            'style="max-width:96%; border:1px solid #e2e8f0; border-radius:6px;"/></div>'
            if os.path.exists(os.path.join(self.output_dir, "backtest_nav_past_equal.png"))
            else ""
        )
        past_table_html = f"""
  <h3>Panel C：事后归因诚实偏离度 · 等权组合绩效（Past Gap · Equal-Weighted）</h3>
  {df_bt_past.to_html(index=False, classes="three-line compact-table", border=0)}
  {past_img}
"""

      bt_section_html = f"""
  <h2>八、 经济实战检验：基于 Say-Do Gap 三大因子的五分位量化组合回测（Table 6）</h2>
  <h3>Panel A：事前承诺背离度 · 等权组合绩效（Promise Gap · Equal-Weighted）</h3>
  {df_bt_prom.to_html(index=False, classes="three-line compact-table", border=0)}
  {prom_eq_img}
  {prom_val_html}
  {past_table_html}
  <div class="table-note">注：严格规避前视偏差，在每期定期报告法定披露截止日后的首个交易月建仓（一季报5月建仓、中报9月建仓、三季报11月建仓、年报次年4月建仓），按当期言行背离度由低到高划分为 Q1（言行高度一致）至 Q5（严重言行背离）五组。Panel A 与 Panel B 对比验证了等权口径下的单调战略保留红利以及大规模头部基金（Panel B）在 Q4 达到超额收益峰值的倒 U 型边界效应；Panel C 进一步验证了事后归因口径的稳健性。</div>
"""

    m4_coef = "N/A"
    m4_t = ""
    if len(df_reg) >= 4 and "past_mentioned_Coef" in df_reg.columns:
      val = df_reg.iloc[3]["past_mentioned_Coef"]
      t_val = df_reg.iloc[3].get("past_mentioned_t", "")
      if pd.notna(val) and str(val) != "nan":
        m4_coef = str(val)
        clean_t = str(t_val).strip("()") if pd.notna(t_val) else ""
        m4_t = f"t={clean_t}" if clean_t else ""

    mathjax_url = "https://" + "cdn.jsdelivr.net" + "/npm/mathjax@3/es5/tex-mml-chtml.js"

    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Say-Do Gap {self.version} 实证研究阶段性汇报</title>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] }}
}};
</script>
<script id="MathJax-script" async src="{mathjax_url}"></script>
<style>
  body {{ font-family: "PingFang SC", "Microsoft YaHei", serif; background: #f8fafc; color: #1e293b; line-height: 1.65; margin: 0; padding: 30px; }}
  .container {{ max-width: 1120px; margin: 0 auto; background: #ffffff; padding: 40px 50px; box-shadow: 0 4px 20px rgba(0,0,0,0.06); border-radius: 8px; }}
  h1 {{ font-size: 24px; color: #0f172a; border-bottom: 2px solid #1e3a8a; padding-bottom: 12px; margin-bottom: 8px; }}
  .subtitle {{ color: #64748b; font-size: 14px; margin-bottom: 28px; }}
  h2 {{ font-size: 18px; color: #1e3a8a; margin-top: 32px; border-left: 4px solid #1e3a8a; padding-left: 10px; }}
  .formula-box {{ background: #f1f5f9; border-left: 4px solid #0f766e; padding: 14px 20px; margin: 14px 0; border-radius: 4px; font-size: 14.5px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
  .kpi-card {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 15px; border-radius: 6px; text-align: center; }}
  .kpi-num {{ font-size: 22px; font-weight: bold; color: #1e3a8a; }}
  .kpi-label {{ font-size: 12.5px; color: #475569; margin-top: 4px; }}
  table.three-line {{ width: 100%; border-collapse: collapse; margin: 18px 0; font-size: 13.5px; text-align: right; }}
  table.compact-table {{ font-size: 11.5px; }}
  table.three-line th {{ border-top: 2px solid #0f172a; border-bottom: 1px solid #0f172a; padding: 10px 6px; font-weight: bold; color: #0f172a; }}
  table.three-line td {{ padding: 6px 6px; border: none; }}
  table.three-line tr:last-child td {{ border-bottom: 2px solid #0f172a; }}
  table.three-line th:first-child, table.three-line td:first-child {{ text-align: left; }}
  .table-note {{ font-size: 12px; color: #64748b; margin-top: -10px; margin-bottom: 24px; }}
  .fig-box {{ text-align: center; margin: 20px 0; }}
  .fig-box img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 4px; }}
  @media print {{
    @page {{ size: A4; margin: 12mm 12mm; }}
    body {{ background: #ffffff; padding: 0; }}
    .container {{ box-shadow: none; padding: 0; max-width: 100%; }}
    h2 {{ page-break-after: avoid; break-after: avoid; margin-top: 20px; }}
    .formula-box, table.three-line, .fig-box {{ page-break-inside: avoid; break-inside: avoid; }}
    tr {{ page-break-inside: avoid; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="container">
  <h1>公募基金经理“言行不一”（Say-Do Gap）实证研究阶段性报告（{self.version}）</h1>
  <div class="subtitle">基于三维长面板（基金 × 季度 × 申万一级行业（2021版，31个行业））与大语言模型跨期语义解构</div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-num">{df_panel['MasterFundCode'].nunique()} 只</div>
      <div class="kpi-label">已对齐样本基金数</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num">{len(df_panel):,} 条</div>
      <div class="kpi-label">3D 面板总观测值</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num">{df_panel['say_past_score'].notna().sum()} / {df_panel['say_forward_score'].notna().sum()}</div>
      <div class="kpi-label">事后归因 / 事前展望有效信号</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-num">{m4_coef}</div>
      <div class="kpi-label">选择性披露溢价 ({m4_t})</div>
    </div>
  </div>

  <h2>一、 核心变量构造公式与时间对齐机制</h2>
  <p>为解决定期报告文本实际披露日与季度末持仓截面（$03\\text{{-}}31, 06\\text{{-}}30, 09\\text{{-}}30, 12\\text{{-}}31$）的错位问题，本框架引入 <strong>CSMAR 定期报告真实公告日（DeclareDate）</strong> 精确计算披露滞后自然日（未更新期按法定披露期限 21/55/85 天兜底），构建以下核心度量：</p>
  <div class="formula-box">
    <p><strong>1. 实际持仓变动（Do 端因变量）：</strong> $\\Delta \\text{{Weight}}_{{f,t,k}} = W_{{f,t,k}} - W_{{f,t-1,k}}$，衡量基金 $f$ 在第 $t$ 季度对申万一级行业（2021版，31个行业） $k$ 的占净值比环比变化（百分点）。</p>
    <p><strong>2. 同窗口报告指数衰减聚合（4D $\\to$ 3D 降维）：</strong> 对于同一截止日 $t$ 内的多份报告 $r$（如二季报与半年报），按真实公告日与截止日的自然日差 $\\Delta d_r = \\text{{DeclareDate}}_r - \\text{{EndDate}}_t$ 赋权并归一化（半衰期 $H=45$ 天）：
    $$\\text{{Say}}_{{f,t,k}} = \\frac{{\\sum_{{r \\in \\text{{非空}}}} w_r \\cdot S_{{f,t,r,k}}}}{{\\sum_{{r \\in \\text{{非空}}}} w_r}}, \\quad w_r = \\exp\\left(-\\frac{{\\ln 2}}{{H}} \\cdot \\Delta d_r\\right)$$</p>
    <p><strong>3. 跨期语义拆解与预期偏差指标：</strong> 利用 LLM 将文本严格区分为事后归因 ($\\text{{SayPast}}_{{f,t,k}}$) 与事前展望 ($\\text{{SayForward}}_{{f,t,k}}$)，并构造跨期预期修正指标：
    $$\\text{{GapExpectation}}_{{f,t,k}} = \\text{{SayPast}}_{{f,t,k}} - \\text{{SayForward}}_{{f,t-1,k}}$$</p>
  </div>

  <h2>二、 实证回归模型设定</h2>
  <div class="formula-box">
    <p><strong>模型 (1) 事后言行一致检验（子样本）：</strong> $\\Delta \\text{{Weight}}_{{f,t,k}} = \\alpha + \\beta_1 \\text{{SayPast}}_{{f,t,k}} + \\gamma \\mathbf{{X}}_{{f,t}} + \\mu_f + \\lambda_k + \\delta_t + \\varepsilon_{{f,t,k}}$<br>
    <strong>模型 (2) 事前承诺兑现检验（跨期子样本）：</strong> $\\Delta \\text{{Weight}}_{{f,t,k}} = \\alpha + \\beta_1 \\text{{SayForward}}_{{f,t-1,k}} + \\gamma \\mathbf{{X}}_{{f,t}} + \\mu_f + \\lambda_k + \\delta_t + \\varepsilon_{{f,t,k}}$<br>
    <strong>模型 (3) 跨期预期偏差检验（子样本）：</strong> $\\Delta \\text{{Weight}}_{{f,t,k}} = \\alpha + \\beta_1 \\text{{GapExpectation}}_{{f,t,k}} + \\gamma \\mathbf{{X}}_{{f,t}} + \\mu_f + \\lambda_k + \\delta_t + \\varepsilon_{{f,t,k}}$<br>
    <strong>模型 (4) 选择性披露检验（全样本哑变量）：</strong> $\\Delta \\text{{Weight}}_{{f,t,k}} = \\alpha + \\beta_1 \\text{{SayPastFilled}}_{{f,t,k}} + \\beta_2 \\text{{PastMentioned}}_{{f,t,k}} + \\gamma \\mathbf{{X}}_{{f,t}} + \\mu_f + \\lambda_k + \\delta_t + \\varepsilon_{{f,t,k}}$</p>
  </div>

  <h2>三、 样本与主要变量描述性统计（Table 1）</h2>
  {desc_df.to_html(index=False, classes="three-line", border=0)}
  <div class="table-note">注：子样本变量（Say_Past、Say_Forward）严格保留未提及行业为缺失值（NaN），避免零值稀释；全样本哑变量 Past_Mentioned 取 1 表示当期报告主动提及该行业，取 0 表示保持沉默。</div>

  <h2>四、 基准面板回归实证结果（Table 2）</h2>
  {reg_table_df.to_html(index=False, classes="three-line", border=0)}
  <div class="table-note">注：括号内为在基金（MasterFundCode）层面聚类调整后的稳健 t 统计量；***、**、* 分别表示在 1%、5%、10% 的水平上统计显著。</div>

  {het_section_html}

  {inter_section_html}

  {rob_section_html}

   {bt_section_html}

  <h2>九、 核心实证机制可视化</h2>
  <div class="fig-box">
    <img src="{fig_filename}" alt="Say-Do Gap 核心实证机制双联图">
  </div>
</div>
</body>
</html>
"""
    report_html_path = os.path.join(self.output_dir, "Say_Do_Gap_Empirical_Report.html")
    with open(report_html_path, "w", encoding="utf-8") as f:
      f.write(html_content)

    print(f"🎉 导师汇报版学术报告 ({self.version}) 已生成！")
    print(f"   1. 完整图文网页报告 -> {report_html_path}")
    print(f"   2. 描述性统计三线表 -> {os.path.join(self.output_dir, 'table1_descriptive_stats.csv')}")
    print(f"   3. 纵向回归三线表   -> {os.path.join(self.output_dir, 'table2_regression_three_line.csv')}")
    if het_section_html:
      print(f"   4. 异质性机制三线表 -> {os.path.join(self.output_dir, 'table3_heterogeneity_three_line.csv')}")
    print(f"   5. 高清双联机制图   -> {fig_path}")
    return report_html_path


if __name__ == "__main__":
  AcademicReportGenerator().generate_html_report()

