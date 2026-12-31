# config/variables_registry.py
"""全局实证变量注册中心（Single Source of Truth）：

以后每次新洗出控制变量或新机制变量，只需在此处登记 1 行，
下游回归引擎（SayDoRegressionRunner / HeterogeneityMechanismRunner）
与报表生成器（AcademicReportGenerator）将全自动同步，无需手动修改任何下游文件。
"""
# 1. 核心解释变量与被解释变量（用于 Table 1 顶部展示）
CORE_VARIABLES = {
    "Weight_Change_Pct": "行业持仓权重变动 ΔWeight (%)",
    "Active_Weight_Change": "主动净调仓变动 Active_ΔWeight (%)",
    "say_past_score": "事后归因情绪 Say_Past (子样本)",
    "say_forward_score": "事前展望情绪 Say_Forward (子样本)",
    # "say_forward_lag1": "滞后一期展望 Say_Forward_{t-1}",
     "say_forward_lag1": "滞后一期展望 $Say\\_Forward_{t-1}$",
    "Gap_Expectation": "跨期预期偏差 Gap_Expectation",
    "say_do_gap": "行业言行背离度 Say_Do_Gap",
    "past_mentioned": "事后提及哑变量 Past_Mentioned",
    "fwd_mentioned": "事前提及哑变量 Fwd_Mentioned",
    "Delta_Say_Past": "事后情绪边际变动 ΔSay_Past",
    "Delta_Say_Forward": "事前展望情绪边际变动 ΔSay_Forward",
    "Excess_Ret_PG": "相对偏股指数超额收益 Alpha_PG",
    "Lead_Excess_Ret_PG": "下期超额收益 Lead_Alpha_PG",
    "Lead_Net_Flow": "下期净资金流 Lead_Net_Flow",
    "Market_Quarter_Return": "市场季度平均收益率 (%)",
    "Bear_Dummy": "熊市周期哑变量 Bear_Dummy",
}

# 2. 原始中文字段到合法回归公式标识符的自动映射（防 patsy 公式报错）
COLUMN_RENAME_MAP = {
    "HHI分散度指数": "HHI_Index",
    "真实总股仓NAV占比": "Total_Stock_NAV",
}

# 3. 常规控制变量注册表：键名 = 清洗后的英文列名，值 = (Table 1 中文标签, 是否纳入基准回归 Controls)
CONTROL_VARIABLES_REGISTRY = {
    "HHI_Index": ("行业集中度 HHI 指数", True),
    "Total_Stock_NAV": ("基金股票总仓位 (%)", True),
    "Fund_Ind_Turnover": ("基金行业整体换手率 (%)", True),
    "FundSize": ("基金规模对数 ln(TNA)", True),
    "Lag_Return": ("滞后一期季度收益率 Lag_Return", True),
    "Fund_Quarter_Vol": ("季度净值增长率波动率 Vol", True),
    "Net_Flow": ("季度净资金流比例 Net_Flow", True),
    "Inst_Hold": ("机构投资者持仓占比 Inst_Hold (%)", True),
    "FundAge": ("基金成立年限对数 ln(1 + Age)", True),
    "Lag_Benchmark_Alpha": ("滞后一期超额收益率 Alpha", False),
    "Insiders_Hold": ("基金从业人员持有比例 (%)", True),
    "Manager_Tenure": ("基金经理任期对数 ln(1 + Tenure)", True),
    "Is_Team_Managed": ("团队共管哑变量 Is_Team_Managed", True),
    # 宏观控制变量（因基准回归已包含时间固定效应 C(EndDate)，设为 False 防共线性，保留在 Table 1 展示及宏观情境回归中）
    "treasury_10y": ("10年期国债到期收益率", False),
    "shibor_3m": ("3个月SHIBOR利率", False),
    "pmi": ("中国制造业PMI指数", False),
}

# 4. 异质性分组变量注册表：键名 = 面板中的列名，值 = (分组测试前缀, 高组名称, 低组名称)
HETEROGENEITY_SPLIT_REGISTRY = {
    "Inst_Hold": ("E2_机构监督", "机构监督强(高机构占比)", "机构监督弱(散户主导)"),
    "Lag_Return": ("E3_业绩压力", "前期业绩领先组", "前期业绩落后组"),
    "Manager_Tenure": ("E4_经理任期", "资深经理组(任期长)", "新锐经理组(职业担忧强)"),
    "Insiders_Hold": ("E5_内部人绑定", "高自购利益绑定组", "低自购组"),
    "Is_Bull_Market": ("E6_牛熊周期", "牛市上涨期(Bull)", "熊市下跌期(Bear)"),
}

# 5. 交乘项（交互效应）调节变量注册表
INTERACTION_MODIFIERS_REGISTRY = {
    "Low_Inst_Dummy": ("I2_机构监督交乘", "Low_Inst (散户主导)"),
    "Low_Return_Dummy": ("I3_业绩压力交乘", "Low_Return (前期业绩落后)"),
    "Junior_Mgr_Dummy": ("I4_经理任期交乘", "Junior_Mgr (新锐经理)"),
    "Low_Insiders_Dummy": ("I5_内部人绑定交乘", "Low_Insiders (低自购绑定)"),
    "Bear_Dummy": ("I6_牛熊周期交乘", "Bear_Dummy (熊市下跌期)"),
}

# 6. 稳健性与经济后果检验注册表
ROBUSTNESS_MODES_REGISTRY = {
    "quarterly_only": "R1_仅保留季报(剔除半年报/年报)",
    "latest_wins": "R2_最新报告覆盖(Latest_Wins)",
}


def get_active_control_cols(df_columns) -> list[str]:
    """自动返回当前面板中实际存在且启用为控制变量的列名列表"""
    return [
        col for col, (_, is_ctrl) in CONTROL_VARIABLES_REGISTRY.items()
        if is_ctrl and col in df_columns
    ]


def get_table1_display_dict() -> dict[str, str]:
    """自动生成 Table 1 描述性统计的全部变量映射字典"""
    display = dict(CORE_VARIABLES)
    for col, (label, _) in CONTROL_VARIABLES_REGISTRY.items():
        display[col] = label
    return display
