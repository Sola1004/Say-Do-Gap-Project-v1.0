import os
import sys
import time

# 确保能导入项目根目录模块
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from right_branch.llm_client import LLMFactory
from right_branch.agent1_feature import Agent1Feature
from main import parse_filename_metadata, is_valid_json_file

# 申万 31 个一级行业标准候选列表（2021版，与你昨天导出的 Wind 申万一级行业完全对齐）
SW_31_INDUSTRIES = (
    "农林牧渔、基础化工、钢铁、有色金属、电子、汽车、家用电器、食品饮料、纺织服饰、"
    "轻工制造、医药生物、公用事业、交通运输、房地产、商贸零售、社会服务、银行、"
    "非银金融、综合、建筑材料、建筑装饰、电力设备、机械设备、国防军工、计算机、"
    "传媒、通信、煤炭、石油石化、环保、美容护理"
)
def run_llm_scoring_only(
    oper_dir="data/raw/quarterly_reports/oper_text",
    view_dir="data/raw/quarterly_reports/view_text",
    details_json_folder="data/intermediate/alignment_details",
    target_years=("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"),
    max_end_date="2026-06-30",  # 精确对齐左侧持仓截止期（包含2026Q1与2026HY，排除2026Q3）
    max_workers=8,              # 调稳并发防突发429限流
):

# def run_llm_scoring_only(
#     oper_dir="data/raw/quarterly_reports/oper_text",
#     view_dir="data/raw/quarterly_reports/view_text",
#     details_json_folder="data/intermediate/alignment_details",
#     target_years=("2019", "2020", "2021", "2022", "2023", "2024", "2025"),
#     max_workers=6,
# ):
    print("=" * 60)
    print(f"🤖 启动独立大模型批量打分引擎 (年份: {target_years[0]}-{target_years[-1]} | 并发: {max_workers})")
    print("=" * 60)

    gemini_client = LLMFactory.create_client(provider="gemini")
    os.makedirs(details_json_folder, exist_ok=True)

    source_dirs = {"oper": oper_dir, "view": view_dir}
    tasks = []
    skip_count = 0

    for branch_tag, dir_path in source_dirs.items():
        if not os.path.exists(dir_path):
            continue
        for filename in sorted(os.listdir(dir_path)):
            if not filename.endswith(".txt"):
                continue
            meta = parse_filename_metadata(filename)
            if not meta or meta["year"] not in target_years:
                continue
            if meta["end_date"] > max_end_date:
                continue

            save_key = f"{branch_tag}_{meta['base_key']}"
            out_json_path = os.path.join(details_json_folder, f"{save_key}.json")

            if is_valid_json_file(out_json_path):
                skip_count += 1
                continue
            tasks.append((branch_tag, dir_path, filename, meta, save_key, out_json_path))

    total_tasks = len(tasks)
    print(f"📋 扫描完成：已跳过 {skip_count:,} 份，本次待打分 {total_tasks:,} 份...")
    if total_tasks == 0:
        return

    stop_event = threading.Event()
    stats_lock = threading.Lock()
    success_count, failure_count = 0, 0

    def _worker(task_item):
        nonlocal success_count, failure_count
        if stop_event.is_set():
            return

        branch_tag, dir_path, filename, meta, save_key, out_json_path = task_item
        file_path = os.path.join(dir_path, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                report_text = f.read().strip()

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
                    global_candidates_str=SW_31_INDUSTRIES,
                )
                raw_json_text = gemini_client.generate_structured(
                    prompt=prompt,
                    system_instruction=Agent1Feature.SYSTEM_INSTRUCTION,
                    response_schema=Agent1Feature.ANALYSIS_SCHEMA,
                )
                json_say_result = json.loads(raw_json_text)
                time.sleep(0.15)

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
            tmp_path = out_json_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as jf:
                json.dump(detail_record, jf, ensure_ascii=False, indent=4)
            os.replace(tmp_path, out_json_path)

            with stats_lock:
                success_count += 1
                if success_count % 50 == 0 or success_count == total_tasks:
                    print(f"🚀 进度 [{success_count:,}/{total_tasks:,}] | 失败: {failure_count} | 最新: {save_key}.json")

        except Exception as e:
            with stats_lock:
                failure_count += 1
            print(f"❌ [报错] {save_key}: {e}")
            if "调用额度均已耗尽" in str(e) and not stop_event.is_set():
                print("⚠️ 所有 Key 今日配额已耗尽，优雅刹车保存进度...")
                stop_event.set()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_worker, t) for t in tasks]
        for _ in as_completed(futures):
            pass

    print(f"\n🎉 打分结束！新增成功: {success_count:,} | 跳过: {skip_count:,} | 失败: {failure_count}")

if __name__ == "__main__":
    run_llm_scoring_only(max_workers=5)
