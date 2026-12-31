import json
import os
import re


class Agent1Feature:
  """v2.3 拼单高精省钱版 Agent1（100% 兼容原有单条字段与时间隔离口径）"""

  SYSTEM_INSTRUCTION = (
      "你是一个精通公募基金季报/半年报/年报文本挖掘、申万行业映射、板块多空立场解构与量化面板数据构建的资深金融专家。\n"
      "你的核心任务是将基金经理文本中涉及的投资主线、赛道概念与操作方向，精准映射到指定的候选行业列表中，"
      "并严格拆解为事后归因（say_past_score）与事前展望（say_forward_score）两个独立分值，以便与底层真实持仓（Do）进行 3-Keys 长面板回归。\n\n"
      "【四条铁律，必须严格执行】：\n"
      "1. 积极映射投资主线与赛道概念：基金经理常使用市场赛道词（如'AI'、'算力'、'半导体'、'创新药'、'高股息'等），"
      "只要文本在描述本基金配置方向、操作重点或后市看好主线时提及，必须结合候选行业列表映射为标准行业名称，严禁因未写官方全称而漏提；"
      "同时严禁自造超出候选列表的行业名称。\n"
      "2. 彻底过滤纯大盘行情播报噪声：开头宏观回顾中纯客观的大盘涨跌列表（如'电子、通信领涨，农林牧渔领跌'），"
      "只要未与本基金操作或主观判断挂钩，直接丢弃，严禁写入 industry_sentiment_weights 产生无意义的 0.0 噪声行。\n"
      "3. 时间视角严格隔离与 null 留白（严禁用 0.0 替代未提及）：\n"
      "   - say_past_score [-1.0, 1.0]：仅当回顾【报告期内】对该行业的配置/增减持/归因时打分（增持取(0,1]，减持取[-1,0)）；若仅在未来展望中提及，必须输出 null。\n"
      "   - say_forward_score [-1.0, 1.0]：仅当展望【下季度或未来】对该行业的主观判断与配置计划时打分（看好取(0,1]，看空取[-1,0)）；若仅回顾过去操作，必须输出 null。\n"
      "   - 0.0 仅用于文本明确表达'中性/标配/观望'的场景。\n"
      "4. 合规套话与烟雾弹防范：通篇无实质行业信息的车轱辘话，text_nature 判为 'platitudes' 且 industry_sentiment_weights 输出 []；"
      "缺乏实质逻辑的口号式热词，打分趋于保守（0.3~0.5）。"
  )

  ANALYSIS_SCHEMA = {
      "type": "OBJECT",
      "properties": {
          "text_nature": {
              "type": "STRING",
              "enum": ["substantive", "platitudes", "not_disclosed"],
              "description": "文本性质：substantive（实质主线/操作/展望）、platitudes（纯合规套话）、not_disclosed（未披露）",
          },
          "macro_sentiment_score": {
              "type": "NUMBER",
              "description": "宏观市场整体情绪量化评分 [-1.0, 1.0]，中性为 0.0",
          },
          "industry_sentiment_weights": {
              "type": "ARRAY",
              "description": "各相关行业的跨期多空权重列表；若 text_nature 为 not_disclosed 或 platitudes，必须输出 []",
              "items": {
                  "type": "OBJECT",
                  "properties": {
                      "industry_name": {
                          "type": "STRING",
                          "description": "严格从候选行业列表中选择的标准名称",
                      },
                      "stance_label": {
                          "type": "STRING",
                          "enum": ["看好", "看空", "中性"],
                          "description": "综合立场标签",
                      },
                      "say_past_score": {
                          "type": "NUMBER",
                          "nullable": True,
                          "description": "事后归因分值 [-1.0, 1.0]，未提及报告期内操作必须输出 null",
                      },
                      "say_forward_score": {
                          "type": "NUMBER",
                          "nullable": True,
                          "description": "事前展望分值 [-1.0, 1.0]，未提及未来展望必须输出 null",
                      },
                      "evidence_quote": {
                          "type": "STRING",
                          "description": "支撑该行业提取的原文原句或精炼摘要",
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
              "description": "核心驱动因子、市场主线或选股风格标签",
          },
          "confidence_score": {
              "type": "NUMBER",
              "description": "提取置信度 [0.0, 1.0]",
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

  BATCH_SCHEMA = {
      "type": "OBJECT",
      "properties": {
          "results": {
              "type": "ARRAY",
              "items": {
                  "type": "OBJECT",
                  "properties": {
                      "save_key": {"type": "STRING"},
                      "analysis": ANALYSIS_SCHEMA,
                  },
                  "required": ["save_key", "analysis"],
              },
          }
      },
      "required": ["results"],
  }

  @staticmethod
  def parse_report_type_from_filename(file_path: str) -> str:
    filename = os.path.basename(file_path)
    match = re.search(r"_\d{4}(Q1|Q2|HY|Q3|Q4|FY)_", filename)
    return match.group(1) if match else "UNKNOWN"

  @staticmethod
  def get_batch_prompt(items: list, candidates_str: str) -> str:
    # 紧凑序列化，保留报告类型元数据辅助模型判断时间视角（季报/半年报/年报），截断超长年报废话至1800字
    payload = [
        {
            "save_key": it["save_key"],
            "report_type": it["meta"]["report_type"],
            "text": it["text"][:1800],
        }
        for it in items
    ]
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        f"请对以下 {len(items)} 条基金报告文本逐条独立进行结构化打分，必须原样保留每条的 save_key，严禁串行或遗漏。\n"
        f"【本期候选行业列表（严禁超出此范围）】：[{candidates_str}]\n"
        f"【待分析数据】：\n{payload_json}"
    )

