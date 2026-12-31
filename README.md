# 公募基金经理“言行不一”实证与量化审计平台 (Say-Do Gap v2.6)

> **"不仅在听定期报告里的宏观叙事，更在用 360 万条行业持仓面板交叉审计每一笔真实调仓。"**

本项目是一个融合**大语言模型（LLM）语义提取**与**全市场高维面板计量经济学**的量化投研与实证研究框架。项目通过自动化端到端流水线，将全市场主动偏股型基金定期报告（季报、半年报、年报）中的“事后归因（Say_Past）”与“事前展望（Say_Forward）”语义，与申万 31 个一级行业口径下的真实调仓（Do）进行 4D → 3D 时间衰减对齐，完成基准回归、委托代理异质性检验、高维固定效应稳健性测试、五分位量化回测，并一键生成全市场基金经理个人“言行一致性”红黑榜。

---

## 📊 核心实证成果与在线报告直达 (v2.6)

* **样本覆盖**：全市场 **5,668** 只主动偏股型基金，**3,602,076** 条「基金 × 申万一级行业 × 报告期」长面板观测。
* **核心实证报告（PDF 版）**：👉 [点击查看《Say-Do Gap v2.6 实证研究阶段性汇报.pdf》](./Say-Do%20Gap%20v2.6%20%E5%AE%9E%E8%AF%81%E7%A0%94%E7%A9%B6%E9%98%B6%E6%AE%B5%E6%80%A7%E6%B1%87%E6%8A%A5.pdf)
* **全市场红黑榜（PDF 版）**：👉 [点击查看《Say-Do Gap 公募基金经理个人“言行一致性”全市场红黑榜 (v2.6).pdf》](./Say-Do%20Gap%20%E5%85%AC%E5%8B%9F%E5%9F%BA%E9%87%91%E7%BB%8F%E7%90%86%E4%B8%AA%E4%BA%BA%E2%80%9C%E8%A8%80%E8%A1%8C%E4%B8%80%E8%87%B4%E6%80%A7%E2%80%9D%E5%85%A8%E5%B8%82%E5%9C%BA%E7%BA%A2%E9%BB%91%E6%A6%9C%20(v2.6).pdf)
* **交互式 HTML 报告**：下载 `./visualization/report_v2/Say_Do_Gap_Empirical_Report.html` 与 `./visualization/report_v2/Manager_Leaderboard.html` 至本地浏览器双击打开，即可查看完整交互式图表与三线表。

### 💡 核心实证发现摘要
1. **事后粉饰，事前藏锋（战略性披露特征）**：控制基金、行业、时间固定效应及基金特征后，“事后归因”与当期真实调仓高度正相关（`0.0303***`, t=50.62）；但“事前展望”对下期真实调仓却呈显著负向预测（`-0.0074***`, t=-6.36），且文本主动提及哑变量显著为负（`-0.0048***`），揭示了公开文本的战略性掩护动机。
2. **委托代理与锦标赛机制**：交乘项检验表明，在**散户主导（弱机构监督）**、**前期业绩落后**及**熊市下跌期**，基金经理的言行背离度显著放大。
3. **动态纠错 vs 刻舟求剑（量化回测反转）**：在五分位分层回测中，死守前期承诺的“言行一致组（Q1）”年化收益为 7.76%（规模加权下 4.96%），而灵活调仓的“高背离组（Q5）”年化达 10.17%，印证了 A 股高轮动环境下“动态纠错能力”与“防狙击掩护”的超额收益来源。

---

## 🏗️ 端到端技术架构 (Architecture)

```text
Say-Do-Gap-Project-V1.0/
├── config/                         # 全局配置与注册表
│   ├── settings.py                 # 路径、API 密钥轮询与参数配置（已忽略敏感密钥）
│   └── variables_registry.py       # 实证控制变量与固定效应注册表
├── left_branch/                    # 左侧量化链路：持仓映射与控制变量构建
│   ├── filter.py                   # 主动偏股型基金池筛选（剔除被动指数型）
│   ├── stock_holdings_to_sw_industry.py # 个股持仓向申万 31 一级行业权重映射
│   ├── fund_controls_builder.py    # 基金规模、资金流、换手率、机构占比等控制变量
│   └── market_regime_builder.py    # 牛熊周期与市场状态划分
├── right_branch/                   # 右侧 NLP 链路：大模型语义提取与时间衰减对齐
│   ├── pdf_batch_splitter.py       # 定期报告“经营情况讨论与分析/投资策略”切分
│   ├── pdf_cleaner.py              # 财报套话去噪与行动词保护清洗
│   ├── agent1_feature.py           # LLM 结构化提取 Say_Past 与 Say_Forward 行业打分
│   ├── run_batch_llm.py            # 多 Key 并发调度与断点续传引擎
│   ├── run_gemini_batch_50off.py   # Gemini Batch 异步批处理降本管线
│   └── time_decay_aligner.py       # 4D -> 3D 公告日时间衰减降维对齐（半衰期 45 天）
├── core_engine/                    # 实证计量检验引擎 (pyfixest 加速)
│   ├── panel_assembler.py          # 360 万条「基金×行业×时间」3D 回归长面板组装
│   ├── regression_runner.py        # 基准双向/三向固定效应与被动漂移剔除检验 (Table 2)
│   ├── heterogeneity_runner.py     # 异质性分组与调节变量交乘项检验 (Table 3 & Table 4)
│   └── robustness_runner.py        # 季报子样本、最新覆盖、行业×时间 FE 与经济后果检验 (Table 5)
├── backtest/                       # 量化投资组合分层回测引擎
│   └── portfolio_backtester.py     # 五分位等权/规模加权净值回测与绩效归因 (Table 6)
├── visualization/                  # 学术出版级报告与可视化生成
│   ├── academic_report_generator.py # 自动生成带三线表与机制图的 HTML 学术汇报
│   ├── visualizer.py               # 净值曲线与高维机制图表绘制
│   └── report_v2/                  # 输出的 HTML 报告、三线表 CSV 与高清图表
├── main.py                         # v2.6 全链路一键运行主入口
└── requirements.txt                # Python 依赖环境清单
```

---

## 🛠️ 快速开始 (Quick Start)

1. **克隆仓库并配置环境**
   ```bash
   git clone https://github.com
   cd Say-Do-Gap-Project-V1.0
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **数据与 API 配置**
   * 底层持仓与基金财务数据源自 CSMAR 数据库，定期报告文本采集自公开披露平台。
   * 在 `config/settings.py` 中配置大模型 API Key（支持多 Key 轮询与异步 Batch 模式）。

3. **运行端到端实证与回测流水线**
   ```bash
   python main.py
   ```
   运行完毕后，所有回归三线表、净值曲线以及完整的 HTML 学术报告与红黑榜将自动输出至 `visualization/report_v2/` 目录。

---

## 📌 合规与学术声明 (Compliance & Disclaimer)

* 本项目所有底层持仓、净值与报告文本均源自公开合法披露渠道与标准学术数据库（CSMAR）。
* 基金经理个人任期“言行一致性”榜单与量化回测结果仅用于金融文本分析与实证资产定价学术研究，**不构成任何形式的投资建议**。
