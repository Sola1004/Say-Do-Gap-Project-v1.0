import glob
import os
import pandas as pd

BASE_RAW_DIR = "data/raw/quantitative_market"
OUTPUT_REPORT_FILE = "data/external/raw_data_catalog.txt"


def inspect_all_folders():
    if not os.path.exists(BASE_RAW_DIR):
        print(f"❌ 基础目录不存在: {BASE_RAW_DIR}")
        return

    subfolders = sorted([
        f.path for f in os.scandir(BASE_RAW_DIR) if f.is_dir()
    ])

    lines = [f"CSMAR 原始数据精简目录 (共 {len(subfolders)} 个文件夹)\n", "=" * 60 + "\n"]

    for idx, folder_path in enumerate(subfolders, 1):
        folder_name = os.path.basename(folder_path)
        lines.append(f"[{idx:02d}/{len(subfolders):02d}] 📂 {folder_name}\n")

        # 1. 只保留字段说明 txt 文件内容
        txt_files = sorted(glob.glob(os.path.join(folder_path, "*.txt")))
        if txt_files:
            txt_content = None
            for enc in ["utf-8", "gb18030", "gbk", "utf-16"]:
                try:
                    with open(txt_files[0], "r", encoding=enc) as f:
                        txt_content = f.read().strip()
                    break
                except Exception:
                    continue
            lines.append((txt_content if txt_content else "⚠️ txt 编码解析失败") + "\n")
        else:
            lines.append("⚠️ 无 .txt 字段说明\n")

        # 2. 仅抽取第 1 行样例（单行字典展示，不占横向空间，用来确认日期和代码格式）
        csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
        if csv_files:
            for enc in ["utf-8-sig", "utf-8", "gb18030", "gbk"]:
                try:
                    df_one = pd.read_csv(csv_files[0], nrows=1, encoding=enc)
                    sample_dict = df_one.iloc[0].to_dict() if not df_one.empty else {}
                    lines.append(f"📊 CSV数: {len(csv_files)} | 首行样例({enc}): {sample_dict}\n")
                    break
                except Exception:
                    continue

        lines.append("-" * 60 + "\n")

    os.makedirs(os.path.dirname(OUTPUT_REPORT_FILE), exist_ok=True)
    with open(OUTPUT_REPORT_FILE, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"✅ 精简版目录已生成至: {OUTPUT_REPORT_FILE}")


if __name__ == "__main__":
    inspect_all_folders()
