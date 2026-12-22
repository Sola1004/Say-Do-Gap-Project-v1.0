import json
import os
from google import genai
from google.genai import types

# 引入全局配置
from config import settings
from left_branch.FundIndustryAnalyzer import FundIndustryAnalyzer
from left_branch.map_key_to_report_filename import map_key_to_report_filename
from left_branch.filter import batch_filter_and_save

# 引入综合版 Agent 1 特征与行业情绪分析器
# （若放在 right_branch/agent1_feature.py 中，则按以下方式导入；若写在当前脚本里可删掉此行）
from right_branch.agent1_feature import Agent1Feature


def call_gemini_with_rotation(client, contents, config, max_retries_per_model=2):
    """
    智能多模型轮换与重试调用函数（复用自你的主流水线）
    """
    models_to_try = [settings.DEFAULT_MODEL]
    if hasattr(settings, "FALLBACK_MODELS"):
        for m in settings.FALLBACK_MODELS:
            if m not in models_to_try:
                models_to_try.append(m)

    for model_idx, current_model in enumerate(models_to_try):
        delay = 3
        for attempt in range(max_retries_per_model):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config
                )
                return response
            except Exception as e:
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "high demand" in err_str:
                    if attempt < max_retries_per_model - 1:
                        print(f"⚠️ [{current_model}] 触发 503 过载，等待 {delay} 秒后重试...")
                        import time
                        time.sleep(delay)
                        delay *= 2
                        continue
                
                if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str or "exhausted" in err_str.lower():
                    print(f"🛑 [{current_model}] 触发配额耗尽 (Exhausted/429)。")
                    break
                
                if attempt == max_retries_per_model - 1 and model_idx == len(models_to_try) - 1:
                    raise e
                else:
                    print(f"⚠️ [{current_model}] 调用出错: {err_str}，准备切换/重试...")
                    break

        if model_idx < len(models_to_try) - 1:
            next_model = models_to_try[model_idx + 1]
            print(f"🔄 正在无缝切换至备用模型: [{next_model}]...")
            import time
            time.sleep(2)

    raise RuntimeError("❌ 致命错误：所有备用模型的调用额度均已耗尽或请求失败！")


def run_single_test():
    # 1. 目标测试参数设定
    target_fund = "000457"
    target_end_date = "2026-06-30"  # 对应 2026HY（中报/二季报）
    target_report_type = "5"        # 5 代表半年度报告
    
    # test_file_path = "data/raw/quarterly_reports/oper_text/000457_2026HY_李博.txt"
    test_file_path = "data/raw/quarterly_reports/view_text/000457_2026HY_李博.txt"
    print("==================================================")
    print(f"🔬 启动单实例大模型语义解析测试: 基金 {target_fund} ({target_end_date})")
    print("==================================================")

    # 2. 初始化 Gemini 客户端
    client = genai.Client()

    # 3. 初始化持仓分析器并获取全局去重行业候选字符串（缓存优化）
    print(f"\n[左侧分支] 正在加载底层持仓数据以生成全局行业候选集...")
    df_holding, _ = batch_filter_and_save(
        input_folder=settings.IND_DIR,
        output_folder=settings.PROCESSED_DIR,
        output_filename=settings.FILTERD_INDUSTRY_FILENAME,
        target_funds=[target_fund],
        target_end_dates=[target_end_date],
        target_report_types=[target_report_type],
    )
    
    if df_holding is None or df_holding.empty:
        print("⚠️ 警告：未能在历史持仓中匹配到该基金的数据，将使用默认兜底行业列表。")
        global_candidates_str = "'农、林、牧、渔业', '采矿业', '制造业', '金融业', '房地产业'"
    else:
        analyzer = FundIndustryAnalyzer(df_holding)
        # 🌟 一键获取我们在内部拼接好的带单引号全局行业字符串
        global_candidates_str = analyzer.get_global_unique_industries_str()
        print(f"✅ 成功加载全局行业候选池: [{global_candidates_str[:60]}... (总计已缓存)]")

    # 4. 读取目标文本内容
    if not os.path.exists(test_file_path):
        print(f"❌ 错误：找不到目标文本文件: {test_file_path}")
        return

    with open(test_file_path, "r", encoding="utf-8") as f:
        report_text = f.read().strip()
    
    print(f"📄 成功加载运作分析文本，文本字数: {len(report_text)} 字符")

    # 5. 动态拼装 Prompt 并调用大模型
    # 动态把 global_candidates_str 传入 Agent1Feature 提示词中
    # 自动解析出 "HY"
    report_type = Agent1Feature.parse_report_type_from_filename(test_file_path)

    prompt = Agent1Feature.get_prompt(
        text_content=report_text,
        fund_code=target_fund,
        end_date=target_end_date,
        report_type=report_type,
        global_candidates_str=global_candidates_str,
    )


    # prompt = Agent1Feature.get_prompt(
    #     text_content=report_text,
    #     fund_code=target_fund,
    #     end_date=target_end_date,
    #     global_candidates_str=global_candidates_str,
    # )

    print(f"\n🤖 正在调用 Agent1Feature 进行多空立场、情绪与量化因子结构化解析...")
    try:
        response = call_gemini_with_rotation(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=Agent1Feature.SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=Agent1Feature.ANALYSIS_SCHEMA,
            ),
        )

        if not response or not response.text:
            raise ValueError("Gemini API 返回的文本内容为空 (None)")
        
        # 解析结果后直接写入确定的 report_type
        result_json = json.loads(response.text)
        result_json["report_type"] = report_type

        # 6. 解析并打印 JSON 结果
        result_json = json.loads(response.text)
        print("\n" + "=" * 50)
        print("🎉 大模型解析成功！结构化输出结果如下：")
        print("=" * 50)
        print(json.dumps(result_json, ensure_ascii=False, indent=4))
        print("=" * 50)

    except Exception as e:
        print(f"❌ [调用失败]: {e}")


if __name__ == "__main__":
    run_single_test()













