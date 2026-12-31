# -*- coding: utf-8 -*-
import glob
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import pymupdf  # pip install pymupdf

# 关闭 MuPDF 底层非致命排版警告刷屏
pymupdf.TOOLS.mupdf_display_errors(False)

# ============================================================
# 1. 公募基金定期报告法定标准章节标题正则（覆盖季报/半年报/年报完整排版）
# ============================================================

OPER_START_PATTERNS = [
    r"(?:\d+\.4(?:\.1)?|§\s*\d+\.4|四、|4、|\(四\)|（四）)?\s*报告期内基金(?:的)?投资策略和运作分析",
    r"(?:\d+\.4(?:\.1)?|§\s*\d+\.4)?\s*基金(?:的)?投资策略和运作分析",
]

VIEW_START_PATTERNS = [
    r"(?:\d+\.5|§\s*\d+\.5|五、|5、|\(五\)|（五）)?\s*管理人对宏观经济、证券市场及行业走势的简要展望",
    r"(?:\d+\.5|§\s*\d+\.5)?\s*对宏观经济、证券市场及行业走势的简要展望",
]

SECTION_END_PATTERNS = [
    r"\n\s*(?:\d+\.\d+(?:\.\d+)?)\s*[\u4e00-\u9fa5]",
    r"\n\s*(?:§\s*\d+|第[一二三四五六七八九十]节|[四五六七]、)\s*[\u4e00-\u9fa5]",
    r"\n\s*报告期内基金的业绩表现",
    r"\n\s*管理人内部有关本基金的监察稽核工作情况",
    r"\n\s*管理人对报告期内本基金运作遵规守信情况的说明",
    r"\n\s*投资组合报告",
    r"\n\s*报告期内基金持有人数或基金资产净值预警说明",
]

REPORT_TYPE_TO_MD = {
    "Q1": "03-31",
    "Q2": "06-30",
    "HY": "06-30",
    "Q3": "09-30",
    "Q4": "12-31",
    "FY": "12-31",
}


def build_manager_lookup(manager_dirs: list[str]) -> dict[str, list[tuple[str, str, str]]]:
    """加载并合并多卷 CSMAR 基金经理文件，构建 {MasterFundCode: [(FullName, StartDate, EndDate), ...]} 高速索引"""
    dfs = []
    for d in manager_dirs:
        if not os.path.exists(d):
            print(f"⚠️ 基金经理目录不存在，跳过: {d}")
            continue
        for fp in glob.glob(os.path.join(d, "*.csv")):
            try:
                df = pd.read_csv(
                    fp,
                    usecols=["MasterFundCode", "FullName", "ServiceStartDate", "ServiceEndDate"],
                    dtype={"MasterFundCode": str, "FullName": str},
                    encoding="utf-8-sig",
                )
                dfs.append(df)
            except Exception as e:
                print(f"⚠️ 读取基金经理文件失败 ({fp}): {e}")

    if not dfs:
        print("⚠️ 未加载到任何基金经理记录，将使用默认后缀兜底。")
        return {}

    merged = pd.concat(dfs, ignore_index=True)
    merged["MasterFundCode"] = merged["MasterFundCode"].astype(str).str.strip().str.zfill(6)
    merged["FullName"] = merged["FullName"].astype(str).str.strip()
    merged["ServiceStartDate"] = merged["ServiceStartDate"].fillna("1900-01-01").astype(str).str[:10]
    merged["ServiceEndDate"] = merged["ServiceEndDate"].fillna("2099-12-31").astype(str).str[:10]

    # 去重（防止两卷导出有重叠记录）
    merged = merged.drop_duplicates(subset=["MasterFundCode", "FullName", "ServiceStartDate"])
    merged = merged.sort_values(["MasterFundCode", "ServiceStartDate", "FullName"])

    lookup: dict[str, list[tuple[str, str, str]]] = {}
    for code, grp in merged.groupby("MasterFundCode", sort=False):
        lookup[code] = list(zip(grp["FullName"], grp["ServiceStartDate"], grp["ServiceEndDate"]))

    print(f"✅ 基金经理任职索引构建完成：覆盖 {len(lookup):,} 只基金，共 {len(merged):,} 条任职区间记录。")
    return lookup


def _query_active_managers(
    lookup: dict[str, list[tuple[str, str, str]]], fund_code: str, end_date: str
) -> str:
    """根据基金主代码与报告截止日，查询该日所有在任基金经理并用 '_' 拼接"""
    records = lookup.get(fund_code, [])
    active_names = []
    for name, start_dt, end_dt in records:
        if not name or name.lower() == "nan":
            continue
        if start_dt <= end_date <= end_dt:
            if name not in active_names:
                active_names.append(name)

    if not active_names:
        return "未知经理"

    # 清洗可能影响文件名的非法字符（如外籍经理名字中的斜杠或空格）
    cleaned = [re.sub(r'[\\/:*?"<>|\s]+', "", n) for n in active_names]
    return "_".join([c for c in cleaned if c]) or "未知经理"


def _extract_between(
    text: str, start_patterns: list[str], end_patterns: list[str], max_chars: int = 15000
) -> str:
    """精准截取两个法定章节标题之间的正文（自动跳过目录行，兼容长文与小数点数字）"""
    start_pos = -1
    for pat in start_patterns:
        for m in re.finditer(pat, text):
            after_snippet = text[m.end() : m.end() + 40]
            if re.search(r"[\.…·]{4,}\s*\d+", after_snippet):
                continue
            start_pos = m.end()
            break
        if start_pos != -1:
            break

    if start_pos == -1:
        return ""

    sub = text[start_pos : start_pos + max_chars]
    end_pos = len(sub)
    for epat in end_patterns:
        em = re.search(epat, sub)
        if em and em.start() > 25:
            end_pos = min(end_pos, em.start())

    extracted = sub[:end_pos].strip()
    extracted = re.sub(r"第\s*\d+\s*页\s*共\s*\d+\s*页", "", extracted)
    extracted = re.sub(
        r"(?:^|\n)[^\n]{2,50}20[12]\d\s*年\s*(?:第\s*[一二三四1234]\s*季度|半年度|中期|年度)报告\s*(?:\n|$)",
        "\n",
        extracted,
    )
    extracted = re.sub(r"\n{3,}", "\n\n", extracted)
    return extracted.strip()


def _infer_code_and_period(
    filename: str, front_text: str
) -> tuple[str | None, str | None, str | None]:
    """从文件名或 PDF 前 8 页精准提取 6 位基金主代码、报告期(2025FY)及标准截止日(2025-12-31)"""
    base = os.path.splitext(os.path.basename(filename))[0]

    code_match = re.search(r"(?<!\d)(\d{6})(?!\d)", base)
    if not code_match:
        code_match = re.search(r"基金(?:主)?代码[\s\n：:]*(\d{6})", front_text)
    fund_code = code_match.group(1) if code_match else None

    cover_zone = base + "\n" + front_text[:1000]
    year_match = re.search(r"(20[12]\d)\s*年", cover_zone)
    if not year_match:
        year_match = re.search(r"(20[12]\d)", base)
    year = year_match.group(1) if year_match else None

    period_tag = None
    if re.search(r"第\s*[一1]\s*季度报告|一季报|Q1", cover_zone, re.I):
        period_tag = "Q1"
    elif re.search(r"第\s*[二2]\s*季度报告|二季报|Q2", cover_zone, re.I):
        period_tag = "Q2"
    elif re.search(r"第\s*[三3]\s*季度报告|三季报|Q3", cover_zone, re.I):
        period_tag = "Q3"
    elif re.search(r"第\s*[四4]\s*季度报告|四季报|Q4", cover_zone, re.I):
        period_tag = "Q4"
    elif re.search(r"半年度报告|半年报|中期报告|HY", cover_zone, re.I):
        period_tag = "HY"
    elif re.search(r"年度报告|年报|FY", cover_zone, re.I):
        period_tag = "FY"

    if fund_code and year and period_tag:
        end_date = f"{year}-{REPORT_TYPE_TO_MD[period_tag]}"
        return fund_code, f"{year}{period_tag}", end_date
    return fund_code, None, None


def _atomic_write_text(filepath: str, content: str) -> None:
    """原子化写入，防止多进程中断留下半截损坏文本"""
    tmp_fp = filepath + ".tmp"
    with open(tmp_fp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_fp, filepath)


# 子进程全局只读索引（避免通过任务参数反复序列化大字典）
_GLOBAL_MANAGER_LOOKUP: dict[str, list[tuple[str, str, str]]] = {}


def _init_worker(lookup: dict[str, list[tuple[str, str, str]]]) -> None:
    global _GLOBAL_MANAGER_LOOKUP
    _GLOBAL_MANAGER_LOOKUP = lookup


def _process_single_pdf(args: tuple[str, str, str, bool]) -> tuple[str, str]:
    """单份 PDF 处理工作函数（供多进程池调用）"""
    pdf_path, oper_out_dir, view_out_dir, overwrite = args
    doc = None
    try:
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        if n_pages == 0:
            return pdf_path, "empty_pdf"

        meta_pages = min(n_pages, 8)
        front_text = "\n".join(doc[i].get_text("text") for i in range(meta_pages))

        fund_code, period_str, end_date = _infer_code_and_period(pdf_path, front_text)
        if not fund_code or not period_str or not end_date:
            return pdf_path, f"unrecognized_meta({fund_code}_{period_str})"

        # 查询该报告截止日当时在任的基金经理姓名
        manager_suffix = _query_active_managers(_GLOBAL_MANAGER_LOOKUP, fund_code, end_date)
        out_fname = f"{fund_code}_{period_str}_{manager_suffix}.txt"

        oper_fp = os.path.join(oper_out_dir, out_fname)
        view_fp = os.path.join(view_out_dir, out_fname)

        if not overwrite and (
            (os.path.exists(oper_fp) and os.path.getsize(oper_fp) > 30)
            or (os.path.exists(view_fp) and os.path.getsize(view_fp) > 30)
        ):
            return pdf_path, "skipped_exists"

        scan_limit = min(n_pages, 45)
        full_text = "\n".join(doc[i].get_text("text") for i in range(scan_limit))

        oper_text = _extract_between(full_text, OPER_START_PATTERNS, SECTION_END_PATTERNS)
        view_text = _extract_between(full_text, VIEW_START_PATTERNS, SECTION_END_PATTERNS)

        saved_any = False
        if len(oper_text) >= 30:
            _atomic_write_text(oper_fp, oper_text)
            saved_any = True
        if len(view_text) >= 30:
            _atomic_write_text(view_fp, view_text)
            saved_any = True

        return pdf_path, "ok" if saved_any else "no_target_section"
    except Exception as e:
        return pdf_path, f"error:{e}"
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


class WindPdfBatchSplitter:
    """Wind 批量导出定期报告 PDF 高速并行切分器（自动匹配 CSMAR 在任基金经理后缀）"""

    def __init__(
        self,
        raw_pdf_dir: str = "data/raw/wind_pdfs",
        oper_out_dir: str = "data/raw/quarterly_reports/oper_text",
        view_out_dir: str = "data/raw/quarterly_reports/view_text",
        manager_dirs: list[str] | None = None,
        max_workers: int | None = None,
    ):
        self.raw_pdf_dir = raw_pdf_dir
        self.oper_out_dir = oper_out_dir
        self.view_out_dir = view_out_dir
        self.manager_dirs = manager_dirs or [
            "data/raw/quantitative_market/基金经理文件152958757",
            "data/raw/quantitative_market/基金经理文件154310962",
        ]
        cpu_cnt = os.cpu_count() or 4
        self.max_workers = max_workers or min(8, max(2, cpu_cnt - 1))

    def run_batch(self, overwrite: bool = False) -> dict:
        os.makedirs(self.oper_out_dir, exist_ok=True)
        os.makedirs(self.view_out_dir, exist_ok=True)

        # 1. 构建全量基金经理任职时间轴字典
        manager_lookup = build_manager_lookup(self.manager_dirs)

        # 2. 扫描待处理 PDF
        pdf_files = sorted(
            glob.glob(os.path.join(self.raw_pdf_dir, "**", "*.pdf"), recursive=True)
        )
        if not pdf_files:
            print(f"⚠️ 未在目录 [{self.raw_pdf_dir}] 下找到任何 .pdf 文件。")
            return {}

        print(
            f"🚀 启动多进程 PDF 章节高速切分器（并发进程数: {self.max_workers}，待扫描 PDF: {len(pdf_files):,} 份）..."
        )
        tasks = [
            (fp, self.oper_out_dir, self.view_out_dir, overwrite) for fp in pdf_files
        ]

        stats = {"ok": 0, "skipped_exists": 0, "no_target_section": 0, "other": 0}
        sample_errors = []
        mp_ctx = multiprocessing.get_context("spawn")

        with ProcessPoolExecutor(
            max_workers=self.max_workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(manager_lookup,),
        ) as executor:
            futures = [executor.submit(_process_single_pdf, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), 1):
                fp, status = fut.result()
                if status == "ok":
                    stats["ok"] += 1
                elif status == "skipped_exists":
                    stats["skipped_exists"] += 1
                elif status == "no_target_section":
                    stats["no_target_section"] += 1
                    if len(sample_errors) < 5:
                        sample_errors.append((os.path.basename(fp), status))
                else:
                    stats["other"] += 1
                    if len(sample_errors) < 5:
                        sample_errors.append((os.path.basename(fp), status))

                if idx % 500 == 0 or idx == len(pdf_files):
                    print(
                        f"   进度: {idx:,} / {len(pdf_files):,} | 成功切分: {stats['ok']:,} | "
                        f"已跳过: {stats['skipped_exists']:,} | 无目标章节: {stats['no_target_section']:,}"
                    )

        print(f"\n🎉 PDF 批量切分完成！汇总: {stats}")
        if sample_errors:
            print("⚠️ 未匹配样本诊断（前 5 条）:", sample_errors)
        return stats


if __name__ == "__main__":
    splitter = WindPdfBatchSplitter(
        raw_pdf_dir="data/raw/wind_pdfs",
        oper_out_dir="data/raw/quarterly_reports/oper_text",
        view_out_dir="data/raw/quarterly_reports/view_text",
    )
    splitter.run_batch(overwrite=False)
