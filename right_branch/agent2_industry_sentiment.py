class Agent2IndustrySentiment:
  # 类属性：系统指令
  SYSTEM_INSTRUCTION = (
      "你是一个精通公募基金季报/年报文本挖掘、大模型对齐（LLM Alignment）与量化因子的资深研究员。"
      "你的任务是精准解析基金经理文本中的行业多空立场，并将其转化为标准化的情绪评分和方向标签，"
      "以便与底层真实的资产调仓数据（Say-Do Gap）进行严格的交叉验证与对齐。"
  )

  # 类属性：结构化 JSON Schema
  ANALYSIS_SCHEMA = {
      "type": "OBJECT",
      "properties": {
          "text_nature": {
              "type": "STRING",
              "description": (
                  "文本性质：'substantive'（干货满满，包含实质性行业观点）、"
                  "'platitudes'（合规套话、车轱辘话、无实质内容）、"
                  "'not_disclosed'（未披露或章节空白）"
              ),
          },
          "macro_sentiment_score": {
              "type": "NUMBER",
              "description": (
                  "宏观市场情绪量化评分，范围从 -1.0（极度悲观/利空）到 1.0（极度乐观/利好），中性为 0.0"
              ),
          },
          "industry_sentiment_weights": {
              "type": "ARRAY",
              "description": (
                  "各细分行业的立场权重及多空倾向。若 text_nature 为 'not_disclosed' 或 'platitudes'，此项必须为空数组 []"
              ),
              "items": {
                  "type": "OBJECT",
                  "properties": {
                      "industry_name": {
                          "type": "STRING",
                          "description": "标准行业名称（需尽量与 CSMAR 行业分类或文本原称对齐，如：电子、电力设备、食品饮料等）",
                      },
                      "stance_label": {
                          "type": "STRING",
                          "description": "立场标签：'看好'、'看空' 或 '中性'",
                      },
                      "sentiment_score": {
                          "type": "NUMBER",
                          "description": (
                              "该行业的情绪量化分值：看好取值 (0.0, 1.0]，看空取值 [-1.0, 0.0)，中性取 0.0"
                          ),
                      },
                      "action_tendency": {
                          "type": "STRING",
                          "description": (
                              "主观意图倾向：'增持意愿'（明确表达想买/加仓）、"
                              "'减持意愿'（明确表达想卖/避险）、"
                              "'标配/持有'（看好但维持现状）或 '客观复盘'（仅回顾涨跌，无主观买卖意图）"
                          ),
                      },
                      "evidence_quote": {
                          "type": "STRING",
                          "description": "文本中的核心支撑原话或高度精炼的摘要依据",
                      },
                  },
                  "required": [
                      "industry_name",
                      "stance_label",
                      "sentiment_score",
                      "action_tendency",
                      "evidence_quote",
                  ],
              },
          },
          "confidence_score": {
              "type": "NUMBER",
              "description": "大模型对本次提取结果的置信度评估（0到1之间）",
          },
      },
      "required": [
          "text_nature",
          "macro_sentiment_score",
          "industry_sentiment_weights",
          "confidence_score",
      ],
  }

  @staticmethod
  def get_prompt(text_content: str, fund_code: str, end_date: str, candidate_industries: list) -> str:
    """静态方法：动态生成行业情绪与立场权重的 Prompt"""
    
    # 将候选行业列表拼接为字符串
    candidates_str = "、".join([f"'{ind}'" for ind in candidate_industries]) if candidate_industries else "无"
    
    return f"""
请以量化金融研究员的身份，对基金代码 [{fund_code}] 在截止日期 [{end_date}] 的定期报告运作分析文本进行深度语义解构。

你的核心目标是提取出基金经理对各个细分行业的**主观多空立场（Say）**，并输出规范化的情绪分值。

---

### 🚨【严苛的语义边界与防错准则】：
1. **严格区分“主观战术意图（Say）”与“客观业绩归因（Fact）”**：
   - 如果文本说：“*本期由于上游原材料价格上涨，导致本基金配置的化工板块收益显著回撤……*” 
     👉 **这属于客观复盘**。其 `action_tendency` 必须标为 **`客观复盘`**，`sentiment_score` 必须判为 **`0.0 (中性)`**，**绝不能**机械地因为提到化工就判为“看好”。
   - 如果文本说：“*展望下半年，我们看好半导体国产替代的长期逻辑，并在本期适度增持了算力相关标的……*” 
     👉 **这属于战术行动/主观意图**。其 `action_tendency` 标为 **`增持意愿`**，`sentiment_score` 赋予正向分值（如 `0.8`）。

2. **合规套话与“假大空”拦截**：
   - 若文本通篇是：“*本基金严格遵守契约，秉承价值投资理念，精选优质个股，加强风险控制……*” 毫无具体行业乾坤。
   - 此时必须将 `text_nature` 判定为 **`platitudes`**，且 `industry_sentiment_weights` **必须强制输出为空数组 `[]`**。严禁强行臆测或瞎编行业！
   
3. **宏观回顾与微观操作相结合的复合文本**：
   - 如果文本前半部分虽然在做宏观经济复盘（如 PMI、工业增加值），但在后半部分**明确交待了本基金的实际战术调整**（例如：“重点配置了……个股”、“减持了……”、“增持了……”），**绝对不能**将其判定为 `platitudes`。
   - 此时 `text_nature` 必须判定为 **`substantive`**，并且应当结合上下文或候选列表，把其明确提及的主线（如 AI 相关主线/电子通信等）提取到 `industry_sentiment_weights` 中！
---

### 🕵️【反烟雾弹与声东击西识别规则】：
在解析文本时，请警惕基金经理可能存在的“预期管理”或“烟雾弹”策略：
1. **泛泛而谈的掩饰**：如果对某热门板块（如当前大热的科技或周期）只有高屋建瓴的套话，但缺乏实质的微观逻辑支撑，判定其情绪分应趋于保守（中性或低权重），防止被表面热度误导。
2. **重点观察“知行反差”**：你的核心任务是如实记录其文本中的主观倾向。后续系统会自动将其与底层真实调仓权重变动（ΔWeight）进行比对。如果文本高调看好某行业而实际仓位大举撤退，系统将自动触发“烟雾弹/言行不一”警报。

---

### 🎯【本期候选行业列表（大模型打分时严禁超出此范围或使用其他名称）】：
[{candidates_str}]

### 📥 待分析的基金经理文本内容：
{text_content}
"""