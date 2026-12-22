

import os
import shutil
import subprocess

# 1. 定义需要清理的本地路径
root_dir = os.path.dirname(os.path.abspath(__file__))
wrong_data_dir = os.path.join(root_dir, "config", "data")
redundant_zip = os.path.join(root_dir, "Fund_IndustryStockClass.csv.zip")

print("🧼 开始本地大扫除...")

# 清理 config 下面误生成的 data 文件夹
if os.path.exists(wrong_data_dir):
    shutil.rmtree(wrong_data_dir)
    print(f"已强制删除本地误生成的脏路径: config/data/")

# 清理主目录下多余的压缩包
if os.path.exists(redundant_zip):
    os.remove(redundant_zip)
    print(f"已成功删除主目录下的多余压缩包: Fund_IndustryStockClass.csv.zip")

print("\n🚀 开始一键强制同步到 GitHub 云端...")

try:
    # 强制把多余被删的文件记录进 git，并把最新的 data 文件夹和 notebook 统统打包
    subprocess.run(["git", "rm", "--cached", "Fund_IndustryStockClass.csv.zip"], capture_output=True)
    subprocess.run(["git", "rm", "-r", "--cached", "config/data"], capture_output=True)
    
    # 添加本地所有正确的最新修改（包括 data/ 里的 5 个 zip、Notebook 和 HTML）
    subprocess.run(["git", "add", "data/", "Say_Do_Gap_Dashboard.ipynb", "Say_Do_Gap_Dashboard.html", "README.md"])
    
    # 提交并强行推送到云端仓库
    subprocess.run(["git", "commit", "-m", "build: clean repository architecture and sync complete local dataset"])
    result = subprocess.run(["git", "push", "origin", "main"], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("\n✨ 🎉 恭喜！本地大扫除完成，全套数据与最新面板已完美强推上云！")
    else:
        print(f"\n❌ Git 推送遇到了点小波折，报错信息：\n{result.stderr}")

except Exception as e:
    print(f"❌ 运行过程中发生错误: {e}")
