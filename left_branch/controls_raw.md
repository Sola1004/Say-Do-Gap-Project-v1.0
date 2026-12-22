
6 张核心源表与变量映射蓝图


目标输出	对应 CSMAR 源表	关键字段与清洗逻辑（全部对齐 MasterFundCode + EndDate）
映射字典（内部桥梁）	[07/35] 基金份额类别信息表154343939	建立 Symbol（A/C类份额代码） → MasterFundCode（主基金代码）的 1 对多字典，并标记主份额（Symbol == MasterFundCode）。
1. FundSize（基金规模）	[25/35] 基金财务指标表154120377	自带 MasterFundCode 和全季度 TotalTNA（期末基金资产净值）。按 [MasterFundCode, EndDate] 合并同报告期不同份额的 TotalTNA（按报告类型优先级去重后求和），取自然对数 \(\ln(\text{TotalTNA})\)。
2. Lag_Return（滞后收益率）
及 Fund_Quarter_Return	[10/35] 基金净值表现表154254354	筛选 Stage == '过去三个月'，取主份额的 NAVGrowth（季度净值增长率 %，除以 100 转为小数），按时间序列向后平移 1 期得到 Lag_Return（同时顺手保留 NAVGrowthSTDEV 净值波动率）。
3. Net_Flow（季度净资金流）	联合 [25/35] 规模 + [10/35] 收益率	严格按金融学标准公式：\(\text{Net\_Flow}_{f,t} = \frac{\text{TNA}_{f,t} - \text{TNA}_{f,t-1}(1 + R_{f,t})}{\text{TNA}_{f,t-1}}\)（自动剔除净值自然涨跌，纯粹衡量净申购/净赎回冲击）。
4. FundAge（基金年龄）	[05/35] 基金主体信息表154404889	直接读取 MasterFundCode 对应的 InceptionDate（成立日期），计算 (EndDate - InceptionDate).days / 365.25，取 \(\ln(1 + \text{Age})\)（同时顺手保留 IsActiveOrPassive 主动标识和 ManagementFee 管理费率）。
5. Inst_Hold（机构持仓占比）	[27/35] 持有人结构文件153709225	通过份额映射表关联 MasterFundCode，按各份额总份额加权汇总出主基金层面的 InstitutionRatio（机构占比 %）；因仅半年报/年报披露，在基金时间轴上向后前向填充（ffill）至一、三季报。
6. DeclareDate（真实公告日）	[09/35] 基金公告日期154420862	筛选 ReportTypeID \(\in [1,2,3,4,5,6]\)，直接输出 [MasterFundCode, EndDate, ReportTypeID, DeclareDate]，供 TimeDecayAligner 替换法定估算天数。
