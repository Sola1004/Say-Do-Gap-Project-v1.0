import glob
import os
import re
from difflib import SequenceMatcher


def norm(s: str) -> str:
    s = re.sub(r"^#.*\n", "", s)
    return re.sub(r"\s+", "", s)


def check_extracted_texts(
    auto_dir: str = "data/raw/quarterly_reports",
    manual_dir: str = "data/raw/quarterly_reports copy",
) -> None:
    for sub in ["oper_text", "view_text"]:
        print(f"\n================ 核对目录: {sub} ================")
        new_files = sorted(glob.glob(os.path.join(auto_dir, sub, "*.txt")))
        if not new_files:
            print("⚠️ 未找到自动切分的文本文件。")
            continue

        for nf in new_files:
            prefix = os.path.splitext(os.path.basename(nf))[0]
            with open(nf, encoding="utf-8") as f:
                t_new = norm(f.read())

            old_matches = glob.glob(os.path.join(manual_dir, sub, f"{prefix}_*.txt"))
            if not old_matches:
                print(f"🆕 [新增对照] {prefix}: 原始手工目录无此期 (新字数={len(t_new)})")
                continue

            with open(old_matches[0], encoding="utf-8") as f:
                t_old = norm(f.read())

            ratio = SequenceMatcher(None, t_new, t_old).ratio()
            status = "✅ 完美一致" if ratio >= 0.99 else "⚠️ 存在差异"
            print(f"{status} | {prefix}: 相似度={ratio:.4%} | 自动字数={len(t_new)} vs 手工字数={len(t_old)}")
            if ratio < 0.99:
                print(f"   -> 自动结尾: ...{t_new[-45:]}")
                print(f"   -> 手工结尾: ...{t_old[-45:]}")


if __name__ == "__main__":
    check_extracted_texts()
