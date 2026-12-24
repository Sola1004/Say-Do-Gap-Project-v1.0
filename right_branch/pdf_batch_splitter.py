import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
import pymupdf  # pip install pymupdf

# ============================================================
# 1. 公募基金定期报告法定标准章节标题正则（覆盖季报/半年报/年报完整排版）
# ============================================================

# 事后运作分析起始锚点（兼容 1.4 / 2.4 / 3.4.1 / 4.4.1 等任意一级章节号）
OPER_START_PATTERNS = [
    r"(?:\d+\.4(?:\.1)?|§\s*\d+\.4|四、|4、|\(四\)|（四）)?\s*报告期内基金(?:的)?投资策略和运作分析",
    r"(?:\d+\.4(?:\.1)?|§\s*\d+\.4)?\s*基金(?:的)?投资策略和运作分析",
]

# 事前市场展望起始锚点（兼容 1.5 / 2.5 / 3.5 / 4.5 等任意一级章节号）
VIEW_START_PATTERNS = [
    r"(?:\d+\.5|§\s*\d+\.5|五、|5、|\(五\)|（五）)?\s*管理人对宏观经济、证券市场及行业走势的简要展望",
    r"(?:\d+\.5|§\s*\d+\.5)?\s*对宏观经济、证券市场及行业走势的简要展望",
]

# 章节结束终止锚点（通配任意 “数字.数字” 子节标题与 “§数字” 大章节标题，绝不吸进业绩表现与持仓表）
SECTION_END_PATTERNS = [
    r"\n\s*(?:\d+\.\d+(?:\.\d+)?)\s*[\u4e00-\u9fa5]",
    r"\n\s*(?:§\s*\d+|第[一二三四五六七八九十]节|[四五六七]、)\s*[\u4e00-\u9fa5]",
    r"\n\s*报告期内基金的业绩表现",
    r"\n\s*管理人内部有关本基金的监察稽核工作情况",
    r"\n\s*管理人对报告期内本基金运作遵规守信情况的说明",
    r"\n\s*投资组合报告",
    r"\n\s*报告期内基金持有人数或基金资产净值预警说明",
]

def _extract_between(text: str, start_patterns: list[str], end_patterns: list[str], max_chars: int = 15000) -> str:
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
    extracted = re.sub(r"(?:^|\n)[^\n]{2,50}20[12]\d\s*年\s*(?:第\s*[一二三四1234]\s*季度|半年度|中期|年度)报告\s*(?:\n|$)", "\n", extracted)
    extracted = re.sub(r"\n{3,}", "\n\n", extracted)
    return extracted.strip()


def _infer_code_and_period(filename: str, front_text: str) -> tuple[str | None, str | None]:
    """从文件名或 PDF 前 8 页精准提取 6 位基金主代码与报告期 (如 2025FY, 2026Q1)"""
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
        return fund_code, f"{year}{period_tag}"
    return fund_code, None

# def _extract_between(text: str, start_patterns: list[str], end_patterns: list[str], max_chars: int = 8000) -> str:
#     """精准截取两个法定章节标题之间的正文（自动跳过带省略号页码的目录行）"""
#     start_pos = -1
#     for pat in start_patterns:
#         for m in re.finditer(pat, text):
#             after_snippet = text[m.end() : m.end() + 40]
#             if re.search(r"[\.…·]{4,}\s*\d+", after_snippet):
#                 continue
#             start_pos = m.end()
#             break
#         if start_pos != -1:
#             break

#     if start_pos == -1:
#         return ""

#     sub = text[start_pos : start_pos + max_chars]
#     end_pos = len(sub)
#     for epat in end_patterns:
#         em = re.search(epat, sub)
#         if em and em.start() > 25:
#             end_pos = min(end_pos, em.start())

#     extracted = sub[:end_pos].strip()
#     extracted = re.sub(r"第\s*\d+\s*页\s*共\s*\d+\s*页", "", extracted)
#     # extracted = re.sub(r"\n[^\n]{2,50}20[12]\d\s*年\s*(?:第\s*[一二三四1234]\s*季度|半年度|中期|年度)报告\s*\n", "\n", extracted)
#     extracted = re.sub(r"(?:^|\n)[^\n]{2,50}20[12]\d\s*年\s*(?:第\s*[一二三四1234]\s*季度|半年度|中期|年度)报告\s*(?:\n|$)", "\n", extracted)
#     extracted = re.sub(r"\n{3,}", "\n\n", extracted)
#     return extracted.strip()


def _process_single_pdf(args: tuple[str, str, str, bool]) -> tuple[str, str]:
    """单份 PDF 处理工作函数（供多进程池调用）"""
    pdf_path, oper_out_dir, view_out_dir, overwrite = args
    try:
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        if n_pages == 0:
            return pdf_path, "empty_pdf"

        meta_pages = min(n_pages, 8)
        front_text = "\n".join(doc[i].get_text("text") for i in range(meta_pages))

        fund_code, period_str = _infer_code_and_period(pdf_path, front_text)
        if not fund_code or not period_str:
            doc.close()
            return pdf_path, f"unrecognized_meta({fund_code}_{period_str})"

        out_fname = f"{fund_code}_{period_str}.txt"
        oper_fp = os.path.join(oper_out_dir, out_fname)
        view_fp = os.path.join(view_out_dir, out_fname)

        if not overwrite and os.path.exists(oper_fp) and os.path.exists(view_fp):
            doc.close()
            return pdf_path, "skipped_exists"

        scan_limit = min(n_pages, 35)
        full_text = "\n".join(doc[i].get_text("text") for i in range(scan_limit))
        doc.close()

        oper_text = _extract_between(full_text, OPER_START_PATTERNS, SECTION_END_PATTERNS)
        view_text = _extract_between(full_text, VIEW_START_PATTERNS, SECTION_END_PATTERNS)

        saved_any = False
        if len(oper_text) >= 30:
            with open(oper_fp, "w", encoding="utf-8") as f:
                f.write(oper_text)
            saved_any = True
        if len(view_text) >= 30:
            with open(view_fp, "w", encoding="utf-8") as f:
                f.write(view_text)
            saved_any = True

        return pdf_path, "ok" if saved_any else "no_target_section"
    except Exception as e:
        return pdf_path, f"error:{e}"

class WindPdfBatchSplitter:
    """Wind 批量导出定期报告 PDF 高速并行切分器（放置于 right_branch/pdf_batch_splitter.py）"""

    def __init__(
        self,
        raw_pdf_dir: str = "data/raw/wind_pdfs",
        oper_out_dir: str = "data/raw/quarterly_reports/oper_text",
        view_out_dir: str = "data/raw/quarterly_reports/view_text",
        max_workers: int | None = None,
    ):
        self.raw_pdf_dir = raw_pdf_dir
        self.oper_out_dir = oper_out_dir
        self.view_out_dir = view_out_dir
        self.max_workers = max_workers or max(1, (os.cpu_count() or 4) - 2)

    def run_batch(self, overwrite: bool = False) -> dict:
        os.makedirs(self.oper_out_dir, exist_ok=True)
        os.makedirs(self.view_out_dir, exist_ok=True)

        pdf_files = sorted(glob.glob(os.path.join(self.raw_pdf_dir, "**", "*.pdf"), recursive=True))
        if not pdf_files:
            print(f"⚠️ 未在目录 [{self.raw_pdf_dir}] 下找到任何 .pdf 文件。")
            return {}

        print(f"🚀 启动多进程 PDF 章节高速切分器（并发进程数: {self.max_workers}，待扫描 PDF: {len(pdf_files):,} 份）...")
        tasks = [(fp, self.oper_out_dir, self.view_out_dir, overwrite) for fp in pdf_files]

        stats = {"ok": 0, "skipped_exists": 0, "no_target_section": 0, "other": 0}
        sample_errors = []
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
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
                    print(f"   进度: {idx:,} / {len(pdf_files):,} | 成功切分: {stats['ok']:,} | 已跳过: {stats['skipped_exists']:,}")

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
    splitter.run_batch(overwrite=True)
