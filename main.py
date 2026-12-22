import json
import os
import re
import time
from google import genai
from google.genai import types
import pandas as pd

# 引入全局配置与左右两侧核心模块化组件
from config import settings
from core_engine.panel_assembler import PanelAssembler
from core_engine.regression_runner import SayDoRegressionRunner
from core_engine.heterogeneity_runner import HeterogeneityMechanismRunner
from left_branch.filter import merge_and_clean_holdings
from left_branch.FundIndustryAnalyzer import FundIndustryAnalyzer
from left_branch.fund_controls_builder import FundControlsBuilder
from right_branch.agent1_feature import Agent1Feature
from right_branch.say_panel_builder import SayPanelBuilder
from right_branch.time_decay_aligner import TimeDecayAligner
from visualization.academic_report_generator import AcademicReportGenerator

# 报告后缀到标准报告截止日的映射表
REPORT_TYPE_TO_MD = {
    "Q1": "03-31",
    "Q2": "06-30",
    "HY": "06-30",
    "Q3": "09-30",
    "Q4": "12-31",
    "FY": "12-31",
}

def call_gemini_with_rotation(client, contents, config, max_retries_per_model=2):
  """智能多模型轮换与重试调用函数"""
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
            model=current_model, contents=contents, config=config
        )
        return response
      except Exception as e:
        err_str = str(e)
        if (
            "503" in err_str
            or "UNAVAILABLE" in err_str
            or "high demand" in err_str
        ):
          if attempt < max_retries_per_model - 1:
            print(
                f"⚠️ [{current_model}] 触发 503 过载，等待 {delay} 秒后重试..."
            )
            time.sleep(delay)
            delay *= 2
            continue

        if (
            "RESOURCE_EXHAUSTED" in err_str
            or "429" in err_str
            or "exhausted" in err_str.lower()
        ):
          print(f"🛑 [{current_model}] 触发配额耗尽 (Exhausted/429)。")
          break

        if attempt == max_retries_per_model - 1 and model_idx == len(
            models_to_try
        ) - 1:
          raise e
        else:
          print(f"⚠️ [{current_model}] 调用出错: {err_str}，准备切换/重试...")
          break

    if model_idx < len(models_to_try) - 1:
      next_model = models_to_try[model_idx + 1]
      print(f"🔄 正在无缝切换至备用模型: [{next_model}]...")
      time.sleep(2)

  raise RuntimeError("❌ 致命错误：所有备用模型的调用额度均已耗尽或请求失败！")

def parse_filename_metadata(filename: str) -> dict | None:
  """从文件名（如 000457_2026HY_李博.txt）提取基金代码、年份、报告类型和标准截止日期"""
  match = re.match(
      r"^(\d{6})_(\d{4})(Q1|Q2|HY|Q3|Q4|FY)_(.+)\.txt$", filename
  )
  if not match:
    return None
  fund_code, year, report_type, manager_name = match.groups()
  end_date = f"{year}-{REPORT_TYPE_TO_MD[report_type]}"
  return {
      "fund_code": fund_code,
      "year": year,
      "report_type": report_type,
      "end_date": end_date,
      "manager_name": manager_name,
      "base_key": f"{fund_code}_{year}{report_type}",
  }

def step1_extract_say_from_texts(
    oper_dir: str,
    view_dir: str,
    details_json_folder: str,
    global_candidates_str: str,
    target_funds: list | None = None,
    skip_existing: bool = True,
):
  """【阶段 1】双目录 (oper_text + view_text) 增量大模型语义提取"""
  print("\n" + "=" * 60)
  print("🤖 [阶段 1/5] 启动双目录大模型跨期情绪提取 (支持断点续传)")
  print("=" * 60)

  client = genai.Client()
  os.makedirs(details_json_folder, exist_ok=True)

  source_dirs = {"oper": oper_dir, "view": view_dir}
  success_count, skip_count, failure_count = 0, 0, 0
  failed_items = []

  for branch_tag, dir_path in source_dirs.items():
    if not os.path.exists(dir_path):
      print(f"⚠️ 目录不存在，跳过: {dir_path}")
      continue

    txt_files = sorted([f for f in os.listdir(dir_path) if f.endswith(".txt")])
    print(f"📂 扫描 [{branch_tag}] 目录，共 {len(txt_files)} 个文件...")

    for filename in txt_files:
      meta = parse_filename_metadata(filename)
      if not meta:
        continue
      if target_funds and meta["fund_code"] not in target_funds:
        continue

      save_key = f"{branch_tag}_{meta['base_key']}"
      out_json_path = os.path.join(details_json_folder, f"{save_key}.json")

      if skip_existing and os.path.exists(out_json_path):
        skip_count += 1
        continue

      file_path = os.path.join(dir_path, filename)
      with open(file_path, "r", encoding="utf-8") as f:
        report_text = f.read().strip()

      print(f"📌 解析 [{save_key}] ({filename}, {len(report_text)} 字)...")

      try:
        if (
            not report_text
            or "未披露" in report_text
            or "该章节未披露" in report_text
            or "本报告期无" in report_text
        ):
          json_say_result = {
              "text_nature": "not_disclosed",
              "macro_sentiment_score": 0.0,
              "industry_sentiment_weights": [],
              "key_factors": ["未披露或空白"],
              "confidence_score": 1.0,
          }
        else:
          prompt = Agent1Feature.get_prompt(
              text_content=report_text,
              fund_code=meta["fund_code"],
              end_date=meta["end_date"],
              report_type=meta["report_type"],
              global_candidates_str=global_candidates_str,
          )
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
          json_say_result = json.loads(response.text)

        detail_record = {
            "save_key": save_key,
            "source_branch": branch_tag,
            "fund_code": meta["fund_code"],
            "end_date": meta["end_date"],
            "report_type": meta["report_type"],
            "manager_name": meta["manager_name"],
            "source_filename": filename,
            "right_say_json": json_say_result,
        }
        with open(out_json_path, "w", encoding="utf-8") as jf:
          json.dump(detail_record, jf, ensure_ascii=False, indent=4)

        success_count += 1
        print(f"   ✅ 归档成功 -> {save_key}.json")
        time.sleep(0.5)

      except Exception as e:
        print(f"   ❌ [报错] {save_key}: {e}")
        failure_count += 1
        failed_items.append(save_key)
        # 若触发配额耗尽，优雅中断阶段 1，直接用已有 JSON 继续跑后续面板与回归
        if "所有备用模型的调用额度均已耗尽" in str(e):
          print("⚠️ 检测到今日配额已耗尽，提前结束阶段 1，将使用当前已沉淀 JSON 继续执行下游流水线...")
          break

  print(
      f"📊 [阶段 1 汇总] 新增成功: {success_count} | 跳过已有: {skip_count} |"
      f" 失败: {failure_count}"
  )

def run_full_v2_pipeline(
    run_llm_extraction: bool = True,
    rebuild_holdings_from_raw: bool = False,
    half_life_days: float = 45.0,
    target_funds: list | None = None,
):
  """v2.0 Say-Do Gap 端到端全链路主控流水线"""
  print("============================================================")
  print("🚀 启动 Say-Do Gap v2.0 端到端量化面板与实证流水线")
  print("============================================================")

  # 路径统一配置
  raw_ind_dir = "data/raw/quantitative_market/按行业分类的股票投资组合文件154250256"
  clean_holdings_csv = "data/processed/clean_all_fund_holdings.csv"
  oper_dir = "data/raw/quarterly_reports/oper_text"
  view_dir = "data/raw/quarterly_reports/view_text"
  details_json_dir = "data/intermediate/alignment_details"
  say_4d_dir = "data/intermediate/say_factors_4d"
  say_3d_dir = "data/intermediate/say_factors_3d"
  do_3d_dir = "data/intermediate/do_factors_3d"
  final_panel_csv = "data/processed/final_regression_panel_3d.csv"
  reg_output_dir = "data/processed/regression_results"

  # ------------------------------------------------------------
  # [阶段 0 & 2] 左侧持仓加载与 Do 端 3D/2D 因子计算
  # ------------------------------------------------------------
  # print("\n" + "=" * 60)
  # print("📊 [阶段 2/5] 加载左侧持仓底表并构建 Do 端 3D 调仓 & 2D 控制变量")
  # print("=" * 60)

  # if rebuild_holdings_from_raw or not os.path.exists(clean_holdings_csv):
  #   analyzer = FundIndustryAnalyzer.from_raw_folder(
  #       input_folder=raw_ind_dir,
  #       output_folder="data/processed",
  #       output_filename="clean_all_fund_holdings.csv",
  #       target_funds=target_funds,
  #       min_end_date="2025-01-01",
  #   )
  # else:
  #   print(f"⚡ 检测到已缓存的清洗持仓底表，直接快速加载: {clean_holdings_csv}")
  #   df_clean = pd.read_csv(clean_holdings_csv, dtype={"MasterFundCode": str})
  #   analyzer = FundIndustryAnalyzer(df_clean)

  # global_candidates_str = analyzer.get_global_unique_industries_str()
  # analyzer.export_do_factors(save_dir=do_3d_dir)

  # ------------------------------------------------------------
  # [阶段 0 & 2] 左侧持仓加载与 Do 端 3D/2D 因子计算 + 外部控制变量提取
  # ------------------------------------------------------------
  print("\n" + "=" * 60)
  print("📊 [阶段 2/5] 加载左侧持仓底表并构建 Do 端 3D 调仓 & 2D 控制变量")
  print("=" * 60)

  if rebuild_holdings_from_raw or not os.path.exists(clean_holdings_csv):
    analyzer = FundIndustryAnalyzer.from_raw_folder(
        input_folder=raw_ind_dir,
        output_folder="data/processed",
        output_filename="clean_all_fund_holdings.csv",
        target_funds=target_funds,
        min_end_date="2025-01-01",
    )
  else:
    print(f"⚡ 检测到已缓存的清洗持仓底表，直接快速加载: {clean_holdings_csv}")
    df_clean = pd.read_csv(clean_holdings_csv, dtype={"MasterFundCode": str})
    analyzer = FundIndustryAnalyzer(df_clean)

  global_candidates_str = analyzer.get_global_unique_industries_str()
  analyzer.export_do_factors(save_dir=do_3d_dir)

  # 新增：提取/加载基金层面扩展控制变量与真实公告日表
  extra_ctrl_dir = "data/intermediate/fund_controls_2d"
  extra_ctrl_csv = os.path.join(extra_ctrl_dir, "factor_fund_extra_controls_2d.csv")
  declare_date_csv = os.path.join(extra_ctrl_dir, "factor_declare_dates.csv")

  if rebuild_holdings_from_raw or not os.path.exists(extra_ctrl_csv) or not os.path.exists(declare_date_csv):
    ctrl_builder = FundControlsBuilder(base_raw_dir="data/raw/quantitative_market")
    df_extra_controls, df_declare_dates = ctrl_builder.build_all_controls(
        target_funds=target_funds,
        min_end_date="2025-01-01",
        save_dir=extra_ctrl_dir,
    )
  else:
    print(f"⚡ 检测到已缓存的基金扩展控制变量与公告日表，直接加载: {extra_ctrl_dir}")
    df_extra_controls = pd.read_csv(extra_ctrl_csv, dtype={"MasterFundCode": str})
    df_declare_dates = pd.read_csv(declare_date_csv, dtype={"MasterFundCode": str})

  # 剔除被动指数型基金（如 004856，IsActiveOrPassive == 2），保留主动管理型基金
  if "IsActiveOrPassive" in df_extra_controls.columns:
    passive_funds = set(
        df_extra_controls.loc[df_extra_controls["IsActiveOrPassive"] == 2, "MasterFundCode"]
        .astype(str)
        .str.zfill(6)
        .unique()
    )
    if passive_funds:
      print(f"🧹 自动过滤被动指数型基金: {sorted(passive_funds)}")
      df_extra_controls = df_extra_controls[~df_extra_controls["MasterFundCode"].isin(passive_funds)].copy()


  # ------------------------------------------------------------
  # [阶段 1] 右侧文本大模型提取（按需开关，默认断点续传）
  # ------------------------------------------------------------
  if run_llm_extraction:
    step1_extract_say_from_texts(
        oper_dir=oper_dir,
        view_dir=view_dir,
        details_json_folder=details_json_dir,
        global_candidates_str=global_candidates_str,
        target_funds=target_funds,
        skip_existing=True,
    )

  # ------------------------------------------------------------
  # [阶段 3] 右侧 JSON 展平为 4D 原子表 -> 时间衰减降维至 3D 因子表
  # ------------------------------------------------------------
  print("\n" + "=" * 60)
  print("⏳ [阶段 3/5] 构建右侧 Say 端 4D 原子表并执行时间衰减降维 (4D -> 3D)")
  print("=" * 60)

  say_builder = SayPanelBuilder(details_json_dir=details_json_dir)
  say_builder.build_4d_factors(save_dir=say_4d_dir)

  decay_aligner = TimeDecayAligner(
      input_4d_dir=say_4d_dir,
      output_3d_dir=say_3d_dir,
      half_life_days=half_life_days,
  )
  # decay_aligner.run_alignment(mode="decay_weighted", save=True)
  decay_aligner.run_alignment(
      mode="decay_weighted",
      declare_date_df=df_declare_dates,
      save=True,
  )

  # ------------------------------------------------------------
  # [阶段 4] 左右四表向量化合并 + 哑变量 + 跨期滞后变量构造
  # ------------------------------------------------------------
  print("\n" + "=" * 60)
  print("🔗 [阶段 4/5] 组装最终 3D 回归长面板 (含 Mention 哑变量与跨期对齐)")
  print("=" * 60)

  assembler = PanelAssembler(
      do_3d_path=os.path.join(do_3d_dir, "factor_do_turnover_3d.csv"),
      ctrl_2d_path=os.path.join(do_3d_dir, "factor_fund_controls_2d.csv"),
      say_past_3d_path=os.path.join(
          say_3d_dir, "factor_say_past_3d_decay_weighted.csv"
      ),
      say_fwd_3d_path=os.path.join(
          say_3d_dir, "factor_say_forward_3d_decay_weighted.csv"
      ),
  )

  df_final = assembler.assemble(
      extra_controls_2d=df_extra_controls,
      restrict_to_covered_funds=True,
      save_path=final_panel_csv,
  )

  if df_final is not None and "FundSize" in df_final.columns:
    df_final = df_final.dropna(subset=["FundSize"]).reset_index(drop=True)
    df_final.to_csv(final_panel_csv, index=False, encoding="utf-8-sig")
    print(f"🎯 剔除被动基金后，最终纯主动管理型回归长面板样本量: {len(df_final):,} 行")


  # ------------------------------------------------------------
  # [阶段 5] 运行四大核心实证面板回归并自动导出汇总表
  # ------------------------------------------------------------
  print("\n" + "=" * 60)
  print("📈 [阶段 5/5] 执行实证面板回归检验并导出汇总表")
  print("=" * 60)

  runner = SayDoRegressionRunner(
      panel_path=final_panel_csv,
      output_dir=reg_output_dir,
  )
  runner.run_all_models(save_summary=True)

  # 一键运行战略性展望与投资者监督/业绩压力异质性检验
  ext_runner = HeterogeneityMechanismRunner(
      panel_path=final_panel_csv,
      output_dir=reg_output_dir,
  )
  ext_runner.run_all_extensions(save=True)

  print("\n🎉 全链路执行完毕！")

if __name__ == "__main__":
  run_full_v2_pipeline(
      run_llm_extraction=False,         # 明天运行保持 True，自动断点续传补齐剩余文本；若只想调回归参数改为 False 即可秒出结果
      rebuild_holdings_from_raw=False, # 已有 clean_all_fund_holdings.csv 缓存，设 False 秒级加载；若新增原始分卷改为 True
      half_life_days=45.0,             # 信息衰减半衰期（天）
      target_funds=None,               # None 表示处理全部文本覆盖基金
  )

  AcademicReportGenerator().generate_html_report()
