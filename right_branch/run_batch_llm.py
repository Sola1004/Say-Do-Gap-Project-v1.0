import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
  sys.path.insert(0, PROJECT_ROOT)

from main import is_valid_json_file, parse_filename_metadata
from right_branch.agent1_feature import Agent1Feature
from right_branch.llm_client import LLMFactory

SW_31 = (
    "农林牧渔、基础化工、钢铁、有色金属、电子、汽车、家用电器、食品饮料、纺织服饰、"
    "轻工制造、医药生物、公用事业、交通运输、房地产、商贸零售、社会服务、银行、"
    "非银金融、综合、建筑材料、建筑装饰、电力设备、机械设备、国防军工、计算机、"
    "传媒、通信、煤炭、石油石化、环保、美容护理"
)


def run_llm_scoring_only(
    oper_dir="data/raw/quarterly_reports/oper_text",
    view_dir="data/raw/quarterly_reports/view_text",
    details_json_folder="data/intermediate/alignment_details",
    # details_json_folder="data/intermediate/batch_test",
    target_years=("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"),
    max_end_date="2026-06-30",
    batch_size=10,
    max_workers=4,
):
  client = LLMFactory.create_client(provider="gemini")
  os.makedirs(details_json_folder, exist_ok=True)
  tasks, skip = [], 0

  for tag, d_path in {"oper": oper_dir, "view": view_dir}.items():
    if not os.path.exists(d_path):
      continue
    for fn in sorted(os.listdir(d_path)):
      if not fn.endswith(".txt"):
        continue
      meta = parse_filename_metadata(fn)
      if (
          not meta
          or meta["year"] not in target_years
          or meta["end_date"] > max_end_date
      ):
        continue
      sk = f"{tag}_{meta['base_key']}"
      out_p = os.path.join(details_json_folder, f"{sk}.json")
      if is_valid_json_file(out_p):
        skip += 1
        continue
      tasks.append((tag, d_path, fn, meta, sk, out_p))

  valid_items = []
  for tag, d_path, fn, meta, sk, out_p in tasks:
    txt = open(os.path.join(d_path, fn), encoding="utf-8").read().strip()
    if (
        not txt
        or "未披露" in txt
        or "该章节未披露" in txt
        or "本报告期无" in txt
    ):
      _save_json(
          out_p,
          tag,
          meta,
          fn,
          sk,
          {
              "text_nature": "not_disclosed",
              "macro_sentiment_score": 0.0,
              "industry_sentiment_weights": [],
              "key_factors": ["未披露或空白"],
              "confidence_score": 1.0,
          },
      )
    else:
      valid_items.append({
          "tag": tag,
          "meta": meta,
          "fn": fn,
          "save_key": sk,
          "out_p": out_p,
          "text": txt,
      })

  chunks = [
      valid_items[i : i + batch_size]
      for i in range(0, len(valid_items), batch_size)
  ]
  print(
      f"📋 跳过 {skip:,} | 待请求 {len(valid_items):,} 条（已打包为 {len(chunks):,} 个拼单请求）"
  )
  stop_ev, lock, done = threading.Event(), threading.Lock(), 0

  def _worker(chunk):
    nonlocal done
    if stop_ev.is_set():
      return
    try:
      raw = client.generate_structured(
          prompt=Agent1Feature.get_batch_prompt(chunk, SW_31),
          system_instruction=Agent1Feature.SYSTEM_INSTRUCTION,
          response_schema=Agent1Feature.BATCH_SCHEMA,
      )
      res_map = {
          r["save_key"]: r["analysis"]
          for r in json.loads(raw).get("results", [])
      }
      for it in chunk:
        if it["save_key"] in res_map:
          _save_json(
              it["out_p"],
              it["tag"],
              it["meta"],
              it["fn"],
              it["save_key"],
              res_map[it["save_key"]],
          )
      with lock:
        done += len(chunk)
        if done % 200 == 0 or done >= len(valid_items):
          print(f"🚀 已省钱完成 [{done:,}/{len(valid_items):,}]")
    except Exception as e:
      print(f"❌ 批次失败: {e}")
      if "耗尽" in str(e):
        stop_ev.set()

  with ThreadPoolExecutor(max_workers=max_workers) as ex:
    for _ in as_completed([ex.submit(_worker, c) for c in chunks]):
      pass


def _save_json(out_p, tag, meta, fn, sk, res):
  tmp = out_p + ".tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(
        {
            "save_key": sk,
            "source_branch": tag,
            "fund_code": meta["fund_code"],
            "end_date": meta["end_date"],
            "report_type": meta["report_type"],
            "manager_name": meta["manager_name"],
            "source_filename": fn,
            "right_say_json": res,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )
  os.replace(tmp, out_p)


if __name__ == "__main__":
  run_llm_scoring_only(batch_size=10, max_workers=8)
