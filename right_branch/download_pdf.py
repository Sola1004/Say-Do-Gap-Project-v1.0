import os
import time
import random
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 1. 路径与参数配置 =================
EXCEL_PATH = "data/external/2019-2026基金-第一季度-中期报告-第三季度-年度报告.xlsx"
OUTPUT_BASE_DIR = "data/raw/wind_pdfs"  # 直接存入你的切分管线目录，按年份建子文件夹

TARGET_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
MAX_WORKERS = 5
# =====================================================

os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

REPORT_CODE_MAP = {
    "FB010010": "FY",  # 年度报告
    "FB020010": "H1",  # 中期报告
    "FB030010": "Q1",  # 第一季度报告
    "FB030030": "Q3",  # 第三季度报告
}

def download_one(row, year_dir):
    code = str(row["fund_code"]).split(".")[0].zfill(6)
    year = int(row["report_year"])
    rcode = str(row.get("report_code", ""))
    ext_id = str(row.get("ext_id", "")).split(".")[0]
    period = REPORT_CODE_MAP.get(rcode, str(row.get("report_type_name", "UNK")))
    url = str(row["link_url"]).strip()

    fname = f"{code}_{year}{period}_{ext_id}.pdf"
    fpath = os.path.join(year_dir, fname)

    # 断点续传：已存在且大于 1KB 则直接跳过
    if os.path.exists(fpath) and os.path.getsize(fpath) > 1024:
        return "skip"

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "Referer": f"https://csrc.gov.cn{ext_id}",
    }

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                tmp_path = fpath + ".tmp"
                with open(tmp_path, "wb") as f:
                    f.write(resp.content)
                os.replace(tmp_path, fpath)
                time.sleep(random.uniform(0.1, 0.25))
                return "ok"
            else:
                time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "fail"

def main():
    print("正在读取明细表...")
    df = pd.read_excel(EXCEL_PATH, dtype=str)
    df = df.loc[:, ~df.columns.duplicated()].copy()

    df["report_year"] = pd.to_numeric(df["report_year"], errors="coerce")
    df = df.dropna(subset=["fund_code", "report_year", "link_url"])
    df = df.drop_duplicates(subset=["fund_code", "report_year", "report_type_name"], keep="first")

    for year in TARGET_YEARS:
        sub_df = df[df["report_year"] == year].copy()
        if sub_df.empty:
            continue

        year_dir = os.path.join(OUTPUT_BASE_DIR, str(year))
        os.makedirs(year_dir, exist_ok=True)
        print(f"\n=== 开始抓取 {year} 年报告 (共 {len(sub_df)} 份) -> {year_dir} ===")

        stats = {"ok": 0, "skip": 0, "fail": 0}
        rows = sub_df.to_dict("records")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(download_one, r, year_dir) for r in rows]
            for idx, future in enumerate(as_completed(futures), 1):
                res = future.result()
                stats[res] += 1
                if idx % 500 == 0 or idx == len(rows):
                    print(f"[{year}] 进度: {idx}/{len(rows)} | 新增:{stats['ok']} 跳过:{stats['skip']} 失败:{stats['fail']}")

    print("\n全部年份抓取执行完毕！")

if __name__ == "__main__":
    main()
