import os
import re


class Agent1Feature:
  """v2.2 面板对齐版 Agent1：

  1. 严格服务于下游 3-Keys（基金代码-时间-行业）长面板回归：积极将基金经理提及的投资主线/赛道概念（如 AI、半导体等）映射至候选行业列表，绝不无故留空。
  2. 严格区分事后归因（say_past_score）与事前展望（say_forward_score），未提及的时间维度输出 null（供下游保留 NaN 做子样本回归）。
  3. 仅过滤纯客观的“大盘各板块涨跌幅播报”（如XX领涨、XX领跌），消除无意义的 0.0 噪声行。
  4. 保持原有 key_factors 字符串数组结构，不破坏下游字段兼容性。
  """

  SYSTEM_INSTRUCTION = (
      "你是一个精通公募基金季报/半年报/年报文本挖掘、证监会行业映射、板块多空立场解构与量化面板数据构建的资深金融专家。"
      "你的核心任务是将基金经理文本中涉及的行业主线、赛道概念与操作方向，精准映射到指定的候选行业列表中，"
      "并拆解为事后归因（say_past_score）与事前展望（say_forward_score）两个独立分值，以便与底层真实行业调仓（Do）进行 3-Keys 长面板回归。"
      "核心准则：1. 积极识别与操作相关的赛道概念并映射至候选行业；2. 剔除纯大盘涨跌幅播报噪声；3. 未提及的时间维度严格输出 null。"
  )

  ANALYSIS_SCHEMA = {
      "type": "OBJECT",
      "properties": {
          "text_nature": {
              "type": "STRING",
              "enum": ["substantive", "platitudes", "not_disclosed"],
              "description": (
                  "文本性质：'substantive'（含实质性行业主线、操作复盘或后市展望）、"
                  "'platitudes'（纯合规套话、车轱辘话，无实质内容）、"
                  "'not_disclosed'（未披露、章节缺失或客观空白）"
              ),
          },
          "macro_sentiment_score": {
              "type": "NUMBER",
              "description": (
                  "宏观市场整体情绪量化评分，范围 [-1.0, 1.0]，中性为 0.0"
              ),
          },
          "industry_sentiment_weights": {
              "type": "ARRAY",
              "description": (
                  "各相关行业的跨期多空权重列表（用于下游 3-Keys 长面板对齐）。"
                  "必须包含文本中作为投资主线、配置方向或展望重点提及的行业；"
                  "但必须剔除纯客观的‘大盘各板块涨跌幅播报’。"
                  "若 text_nature 为 'not_disclosed' 或 'platitudes'，必须输出空数组 []"
              ),
              "items": {
                  "type": "OBJECT",
                  "properties": {
                      "industry_name": {
                          "type": "STRING",
                          "description": (
                              "行业名称（必须严格从候选行业列表中选择匹配项，严禁超出范围或自造名称）"
                          ),
                      },
                      "stance_label": {
                          "type": "STRING",
                          "enum": ["看好", "看空", "中性"],
                          "description": "综合立场标签：'看好'、'看空' 或 '中性'",
                      },
                      "say_past_score": {
                          "type": "NUMBER",
                          "nullable": True,
                          "description": (
                              "事后归因分值 [-1.0, 1.0]：回顾报告期内对该行业/主线的操作或配置态度。"
                              "重点配置/增持/正向归因取 (0.0, 1.0]；减持/规避取 [-1.0, 0.0)；"
                              "明确持平取 0.0；若仅在未来展望中提及、未提报告期内操作，必须输出 null！"
                          ),
                      },
                      "say_forward_score": {
                          "type": "NUMBER",
                          "nullable": True,
                          "description": (
                              "事前展望分值 [-1.0, 1.0]：展望下季度/未来对该行业/主线的主观配置意图。"
                              "看好/计划加仓取 (0.0, 1.0]；看空/计划减仓取 [-1.0, 0.0)；"
                              "明确观望取 0.0；若仅回顾过去操作、未提未来展望，必须输出 null！"
                          ),
                      },
                      "evidence_quote": {
                          "type": "STRING",
                          "description": "支撑该行业提取的原文原句或精准摘要",
                      },
                  },
                  "required": [
                      "industry_name",
                      "stance_label",
                      "say_past_score",
                      "say_forward_score",
                      "evidence_quote",
                  ],
              },
          },
          "key_factors": {
              "type": "ARRAY",
              "items": {"type": "STRING"},
              "description": (
                  "量化视角下的核心驱动因子、市场主线或选股风格标签（如 'AI产业趋势'、'GARP估值匹配' 等）"
              ),
          },
          "confidence_score": {
              "type": "NUMBER",
              "description": "大模型对本次提取结果的置信度评估 [0.0, 1.0]",
          },
      },
      "required": [
          "text_nature",
          "macro_sentiment_score",
          "industry_sentiment_weights",
          "key_factors",
          "confidence_score",
      ],
  }

  @staticmethod
  def parse_report_type_from_filename(file_path: str) -> str:
    """从文件名确定性提取报告类型：Q1 / Q2 / HY / Q3 / Q4 / FY"""
    filename = os.path.basename(file_path)
    match = re.search(r"_\d{4}(Q1|Q2|HY|Q3|Q4|FY)_", filename)
    return match.group(1) if match else "UNKNOWN"

  @staticmethod
  def get_prompt(
      text_content: str,
      fund_code: str,
      end_date: str,
      report_type: str = "",
      global_candidates_str: str | list | None = None,
  ) -> str:
    if isinstance(global_candidates_str, list):
      candidates_formatted = (
          "、".join([f"'{ind}'" for ind in global_candidates_str])
          if global_candidates_str
          else "无"
      )
    elif global_candidates_str:
      candidates_formatted = str(global_candidates_str)
    else:
      candidates_formatted = "无"

    report_info = f"（报告类型：{report_type}）" if report_type else ""

    return f"""
请以资深金融量化研究员的身份，对基金代码 [{fund_code}] 在截止日 [{end_date}]{report_info}的运作分析文本进行结构化解构。

你的核心任务是提取出文本中与本基金投资操作、主线配置或后市展望相关的细分行业，并严格拆分为**事后归因（`say_past_score`）**与**事前展望（`say_forward_score`）**，用于下游 3-Keys 长面板数据的 Say-Do Gap 回归检验。

---

### 🎯【一、行业主线识别与映射规则（核心，确保不漏提）】：
1. **积极映射投资主线与赛道概念**：
   - 基金经理在运作分析中通常使用市场赛道词（如“AI相关主线”、“半导体”、“算力”、“创新药”、“高股息”等），而非统计局官方行业全称。
   - 只要文本在描述**本基金配置方向、操作重点或后市看好主线**时提及了特定行业或概念（例如：“*AI相关主线二季度出现较大涨幅，本基金重点配置了估值和成长相匹配的个股*”），**必须**结合候选行业列表将其映射为对应的标准行业（如 `'信息传输、软件和信息技术服务业'`、`'制造业'`），并给出相应的操作/情绪分值！**严禁因为没写官方全称而漏提！**
2. **彻底过滤纯大盘行情播报噪声**：
   - 对于开头宏观回顾中纯客观的大盘涨跌列表（例如：“*板块方面，电子元器件、通信和建材领涨，餐饮旅游、农林牧渔和商贸零售领跌*”），只要后文未将其与本基金操作或主观判断挂钩，**直接丢弃，不要写入 `industry_sentiment_weights`**，避免生成无意义的 `0.0` 噪声记录。

---

### 🚨【二、时间视角严格隔离与 `null` 留白准则】：
下游面板回归会保留 `null`（即 `NaN`）进行子样本回归，**严禁用 `0.0` 替代“未提及”**：
1. **`say_past_score`（事后归因，回顾报告期 $t$）**：
   - 仅当文本回顾**报告期内**对该行业/主线的配置、增减持或业绩归因时打分（增持/重点配置取 `(0.0, 1.0]`，减持取 `[-1.0, 0.0)`）。
   - 若某行业仅在“未来展望”中被提及，未提报告期内操作，**必须输出 `null`**。
2. **`say_forward_score`（事前展望，预测下期 $t+1$）**：
   - 仅当文本表达对**下一季度或未来**对该行业/主线的主观判断与配置计划时打分（看好/拟增持取 `(0.0, 1.0]`，看空/拟减持取 `[-1.0, 0.0)`）。
   - 若某行业仅回顾报告期内操作，未提未来展望，**必须输出 `null`**。
3. **`0.0` 的唯一合法场景**：仅当文本明确对该行业表达“中性/标配/观望”态度时才填 `0.0`。

---

### 🛡️【三、合规套话拦截与烟雾弹防范】：
1. **合规套话拦截**：若通篇是“严格遵守契约、精选优质个股、加强风控”等无任何行业或主线信息的车轱辘话，`text_nature` 判为 `platitudes`，`industry_sentiment_weights` 输出 `[]`。
2. **烟雾弹警惕**：若对某热门主线只有泛泛而谈的口号、缺乏实质逻辑或明确配置动作，打分应趋于保守（如 `0.3` ~ `0.5`）。

---

### 🎯【本期候选行业列表（`industry_name` 严禁超出此范围或自造名称）】：
[{candidates_formatted}]

### 📥 待分析的基金经理文本内容：
{text_content}
"""
