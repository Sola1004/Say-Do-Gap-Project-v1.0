import json
import os
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

# 引入全局配置与各核心模块化组件
from config import settings
from core_engine.panel_assembler import PanelAssembler
from core_engine.regression_runner import SayDoRegressionRunner
from core_engine.heterogeneity_runner import HeterogeneityMechanismRunner
from core_engine.robustness_runner import RobustnessAndConsequenceRunner
from left_branch.fund_controls_builder import FundControlsBuilder
from right_branch.llm_client import LLMFactory
from right_branch.agent1_feature import Agent1Feature
from right_branch.say_panel_builder import SayPanelBuilder
from right_branch.time_decay_aligner import TimeDecayAligner
from backtest.portfolio_backtester import SayDoPortfolioBacktester
from visualization.academic_report_generator import AcademicReportGenerator
from visualization.visualizer import SayDoLeaderboardRenderer

# 申万 31 个一级行业标准候选列表（2021版，与 Do 端持仓及行业指数 100% 零差异对齐）
SW_31_INDUSTRIES = (
    "农林牧渔、基础化工、钢铁、有色金属、电子、汽车、家用电器、食品饮料、纺织服饰、"
    "轻工制造、医药生物、公用事业、交通运输、房地产、商贸零售、社会服务、银行、"
    "非银金融、综合、建筑材料、建筑装饰、电力设备、机械设备、国防军工、计算机、"
    "传媒、通信、煤炭、石油石化、环保、美容护理"
)

REPORT_TYPE_TO_MD = {
    "Q1": "03-31",
    "Q2": "06-30",
    "HY": "06-30",
    "Q3": "09-30",
    "Q4": "12-31",
    "FY": "12-31",
}


def parse_filename_metadata(filename: str) -> dict | None:
    """从文件名（如 000457_2026HY_李博.txt）提取基金代码、年份、报告类型和标准截止日期"""
    match = re.match(r"^(\d{6})_(\d{4})(Q1|Q2|HY|Q3|Q4|FY)_(.+)\.txt$", filename)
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


def is_valid_json_file(filepath: str) -> bool:
    """增量断点续跑校验：确保文件非空、结构完整不损坏"""
    if not os.path.exists(filepath) or os.path.getsize(filepath) < 20:
        return False
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and "right_say_json" in data
    except Exception:
        return False


def step1_extract_say_from_texts(
    oper_dir: str,
    view_dir: str,
    details_json_folder: str,
    global_candidates_str: str = SW_31_INDUSTRIES,
    target_funds: list | None = None,
    max_end_date: str = "2026-06-30",
    skip_existing: bool = True,
    max_workers: int = 4,
):
    """【阶段 1】双目录 (oper_text + view_text) 稳健并发增量大模型提取"""
    print("\n" + "=" * 60)
    print(f"🤖 [阶段 1/6] 启动双目录并发提取 (并发: {max_workers} | 截止: {max_end_date} | 断点续传)")
    print("=" * 60)

    gemini_client = LLMFactory.create_client(provider="gemini")
    os.makedirs(details_json_folder, exist_ok=True)

    source_dirs = {"oper": oper_dir, "view": view_dir}
    tasks = []
    skip_count = 0

    for branch_tag, dir_path in source_dirs.items():
        if not os.path.exists(dir_path):
            print(f"⚠️ 目录不存在，跳过: {dir_path}")
            continue
        for filename in sorted(os.listdir(dir_path)):
            if not filename.endswith(".txt"):
                continue
            meta = parse_filename_metadata(filename)
            if not meta or meta["end_date"] > max_end_date:
                continue
            if target_funds and meta["fund_code"] not in target_funds:
                continue

            save_key = f"{branch_tag}_{meta['base_key']}"
            out_json_path = os.path.join(details_json_folder, f"{save_key}.json")

            if skip_existing and is_valid_json_file(out_json_path):
                skip_count += 1
                continue

            tasks.append((branch_tag, dir_path, filename, meta, save_key, out_json_path))

    total_tasks = len(tasks)
    print(f"📋 扫描完成：跳过已归档 {skip_count:,} 份，本次待提取 {total_tasks:,} 份...")
    if total_tasks == 0:
        return

    stop_event = threading.Event()
    stats_lock = threading.Lock()
    success_count, failure_count = 0, 0

    def _process_single_file(task_item):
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
                    global_candidates_str=global_candidates_str,
                )
                raw_json_text = gemini_client.generate_structured(
                    prompt=prompt,
                    system_instruction=Agent1Feature.SYSTEM_INSTRUCTION,
                    response_schema=Agent1Feature.ANALYSIS_SCHEMA,
                )
                json_say_result = json.loads(raw_json_text)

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

            time.sleep(1.0)  # 平滑请求节流，防止触发每分钟突发 RPM 限制
            with stats_lock:
                success_count += 1
                if success_count % 50 == 0 or success_count == total_tasks:
                    print(f"🚀 进度 [{success_count:,}/{total_tasks:,}] | 失败: {failure_count} | 最新: {save_key}.json")

        except Exception as e:
            with stats_lock:
                failure_count += 1
            print(f"❌ [报错] {save_key}: {e}")
            if "调用额度均已耗尽" in str(e) and not stop_event.is_set():
                print("⚠️ 检测到所有 Key 今日配额均已耗尽，优雅刹车保存进度...")
                stop_event.set()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_single_file, t) for t in tasks]
        for _ in as_completed(futures):
            pass

    print(f"📊 [阶段 1 汇总] 本次新增: {success_count:,} | 跳过: {skip_count:,} | 失败: {failure_count}")


def _enrich_controls_with_universe(df_ctrl: pd.DataFrame, universe_xlsx: str) -> pd.DataFrame:
    """用 Wind 主动权益基金全集名录补齐 CSMAR 主体表缺失的成立年限（FundAge）及投资类型"""
    if not os.path.exists(universe_xlsx):
        return df_ctrl
    df_u = pd.read_excel(universe_xlsx, dtype=str)
    if "master_code" not in df_u.columns or "InceptionDate" not in df_u.columns:
        return df_ctrl

    df_u["MasterFundCode"] = df_u["master_code"].str.strip().str.zfill(6)
    u_map = df_u.dropna(subset=["MasterFundCode", "InceptionDate"]).drop_duplicates("MasterFundCode")
    inc_dict = u_map.set_index("MasterFundCode")["InceptionDate"].to_dict()

    df_ctrl = df_ctrl.copy()
    inc_series = pd.to_datetime(df_ctrl["MasterFundCode"].map(inc_dict), errors="coerce")
    age_days = (pd.to_datetime(df_ctrl["EndDate"], errors="coerce") - inc_series).dt.days
    fallback_age = np.log1p((age_days / 365.25).clip(lower=0.0))
    df_ctrl["FundAge"] = df_ctrl["FundAge"].fillna(fallback_age)
    return df_ctrl


def run_full_v2_pipeline(
    run_llm_extraction: bool = False,
    rebuild_controls_from_raw: bool = False,
    half_life_days: float = 45.0,
    target_funds: list | None = None,
):
    """v2.6 Say-Do Gap 端到端全链路主控流水线（基于申万2021一级31行业 + 量化回测闭环）"""
    print("=" * 60)
    print("🚀 启动 Say-Do Gap v2.6 端到端量化面板、实证回归与回测流水线")
    print("=" * 60)

    # 核心路径配置
    universe_xlsx = "data/external/target_active_equity_funds_clean.xlsx"
    oper_dir = "data/raw/quarterly_reports/oper_text"
    view_dir = "data/raw/quarterly_reports/view_text"
    details_json_dir = "data/intermediate/alignment_details"
    say_4d_dir = "data/intermediate/say_factors_4d"
    say_3d_dir = "data/intermediate/say_factors_3d"
    do_3d_dir = "data/intermediate/do_factors_3d"
    do_3d_csv = os.path.join(do_3d_dir, "factor_do_turnover_3d.csv")
    extra_ctrl_dir = "data/intermediate/fund_controls_2d"
    extra_ctrl_csv = os.path.join(extra_ctrl_dir, "factor_fund_extra_controls_2d.csv")
    declare_date_csv = os.path.join(extra_ctrl_dir, "factor_declare_dates.csv")
    final_panel_csv = "data/processed/final_regression_panel_3d.csv"
    reg_output_dir = "data/processed/regression_results"

    # ------------------------------------------------------------
    # [阶段 2] 校验并加载申万 31 行业持仓调仓表（Do端 3D）与 2D 控制变量
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📊 [阶段 2/6] 加载申万 31 行业 Do 端调仓矩阵与基金扩展控制变量")
    print("=" * 60)

    if not os.path.exists(do_3d_csv):
        raise FileNotFoundError(
            f"❌ 未找到申万31行业调仓表 [{do_3d_csv}]，请先运行 left_branch/stock_holdings_to_sw_industry.py！"
        )
    print(f"⚡ 已锁定申万 31 一级行业 Do 端调仓底表: {do_3d_csv}")

    if rebuild_controls_from_raw or not os.path.exists(extra_ctrl_csv) or not os.path.exists(declare_date_csv):
        ctrl_builder = FundControlsBuilder()
        df_extra_controls, df_declare_dates = ctrl_builder.build_all_controls(
            target_funds=target_funds,
            min_end_date="2019-01-01",
            max_end_date="2026-06-30",
            save_dir=extra_ctrl_dir,
        )
    else:
        print(f"⚡ 检测到已缓存的基金扩展控制变量与公告日表，直接加载: {extra_ctrl_dir}")
        df_extra_controls = pd.read_csv(extra_ctrl_csv, dtype={"MasterFundCode": str})
        df_declare_dates = pd.read_csv(declare_date_csv, dtype={"MasterFundCode": str})

    # 补齐成立年限并过滤被动指数型基金
    df_extra_controls = _enrich_controls_with_universe(df_extra_controls, universe_xlsx)
    if "IsActiveOrPassive" in df_extra_controls.columns:
        df_extra_controls = df_extra_controls[df_extra_controls["IsActiveOrPassive"] != 2].copy()

    # ------------------------------------------------------------
    # [阶段 1] 右侧文本大模型提取（按需开关，默认断点续传）
    # ------------------------------------------------------------
    if run_llm_extraction:
        step1_extract_say_from_texts(
            oper_dir=oper_dir,
            view_dir=view_dir,
            details_json_folder=details_json_dir,
            global_candidates_str=SW_31_INDUSTRIES,
            target_funds=target_funds,
            max_end_date="2026-06-30",
            skip_existing=True,
            max_workers=4,
        )

    # ------------------------------------------------------------
    # [阶段 3] 右侧 JSON 展平为 4D 原子表 -> 时间衰减/当期对齐至 3D 因子表
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("⏳ [阶段 3/6] 构建右侧 Say 端 4D 原子表并执行对齐降维 (4D -> 3D)")
    print("=" * 60)

    say_builder = SayPanelBuilder(details_json_dir=details_json_dir)
    say_builder.build_4d_factors(save_dir=say_4d_dir)

    decay_aligner = TimeDecayAligner(
        input_4d_dir=say_4d_dir,
        output_3d_dir=say_3d_dir,
        half_life_days=half_life_days,
    )
    decay_aligner.run_alignment(
        mode="decay_weighted",
        declare_date_df=df_declare_dates,
        save=True,
    )

    # ------------------------------------------------------------
    # [阶段 4] 左右四表向量化合并 + 哑变量 + 跨期滞后变量构造
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🔗 [阶段 4/6] 组装最终 3D 回归长面板 (申万31行业口径)")
    print("=" * 60)

    assembler = PanelAssembler(
        do_3d_path=do_3d_csv,
        ctrl_2d_path=extra_ctrl_csv,
        say_past_3d_path=os.path.join(say_3d_dir, "factor_say_past_3d_decay_weighted.csv"),
        say_fwd_3d_path=os.path.join(say_3d_dir, "factor_say_forward_3d_decay_weighted.csv"),
    )

    df_final = assembler.assemble(
        extra_controls_2d=df_extra_controls,
        restrict_to_covered_funds=True,
        save_path=final_panel_csv,
    )

    if df_final is not None and "FundSize" in df_final.columns:
        df_final = df_final.dropna(subset=["FundSize"]).reset_index(drop=True)
        df_final.to_csv(final_panel_csv, index=False, encoding="utf-8-sig")
        print(f"🎯 最终纯主动管理型回归长面板样本量: {len(df_final):,} 行")

    # ------------------------------------------------------------
    # [阶段 5] 运行实证面板回归检验并自动导出汇总表
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📈 [阶段 5/6] 执行实证面板回归检验并导出汇总表")
    print("=" * 60)

    runner = SayDoRegressionRunner(panel_path=final_panel_csv, output_dir=reg_output_dir)
    runner.run_all_models(save_summary=True)

    ext_runner = HeterogeneityMechanismRunner(panel_path=final_panel_csv, output_dir=reg_output_dir)
    ext_runner.run_all_extensions(save=True)
    RobustnessAndConsequenceRunner().run_all_robustness(save=True)

    # ------------------------------------------------------------
    # [阶段 6] 执行五分位量化投资组合分层回测并生成学术看板
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🏆 [阶段 6/6] 执行五分位量化投资组合分层回测（等权 & 规模加权）")
    print("=" * 60)
    backtester = SayDoPortfolioBacktester(panel_path=final_panel_csv)
    backtester.run_backtest(weighting="equal", signal_mode="promise")
    backtester.run_backtest(weighting="value", signal_mode="promise")
    backtester.run_backtest(weighting="equal", signal_mode="past")


    print("\n🎉 全链路实证回归与量化回测执行完毕！")


if __name__ == "__main__":
    run_full_v2_pipeline(
        run_llm_extraction=False,        # 单独用 right_branch/run_batch_llm.py 挂机跑分，跑完后设 False 秒出全套回归与回测！
        rebuild_controls_from_raw=False, # 刚刚已生成最新控制变量缓存，设 False 秒级加载
        half_life_days=45.0,
        target_funds=None,
    )
    AcademicReportGenerator().generate_html_report()
    SayDoLeaderboardRenderer().generate_leaderboard_html()
