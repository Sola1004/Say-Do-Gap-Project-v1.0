import json, os, sys, time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
  sys.path.insert(0, PROJECT_ROOT)

from google import genai
from google.genai import types
from config import settings
from main import is_valid_json_file, parse_filename_metadata
from right_branch.agent1_feature import Agent1Feature

SW_31 = (
    "农林牧渔、基础化工、钢铁、有色金属、电子、汽车、家用电器、食品饮料、纺织服饰、"
    "轻工制造、医药生物、公用事业、交通运输、房地产、商贸零售、社会服务、银行、"
    "非银金融、综合、建筑材料、建筑装饰、电力设备、机械设备、国防军工、计算机、"
    "传媒、通信、煤炭、石油石化、环保、美容护理"
)

def _retry_call(fn, desc="API调用", max_tries=5):
  for i in range(max_tries):
    try:
      return fn()
    except Exception as e:
      err = str(e)
      if "402" in err or "prepayment credits are depleted" in err.lower():
        raise RuntimeError("❌ 预付费余额已耗尽 (402)，停止运行！")
      print(f"   ⚠️ [{desc}] 网络/代理波动 ({err[:80]})，5秒后第 {i+2} 次重试...")
      time.sleep(5)
  raise RuntimeError(f"❌ [{desc}] 连续 {max_tries} 次失败")

def run_chunked_50off_batches(
    oper_dir="data/raw/quarterly_reports/oper_text",
    view_dir="data/raw/quarterly_reports/view_text",
    details_json_folder="data/intermediate/alignment_details",
    batch_work_dir="data/intermediate/batch_50off_jobs",
    target_years=("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"),
    max_end_date="2026-06-30",
    mini_batch_size=10,
    max_chunks_per_job=200,  # 每批 2,000 份，彻底避开 Tier 1 瞬时速率墙
):
  os.makedirs(details_json_folder, exist_ok=True)
  os.makedirs(batch_work_dir, exist_ok=True)

  api_keys = [
      k.strip() for k in getattr(settings, "GEMINI_API_KEYS", []) if k.strip()
  ]
  clients = [genai.Client(api_key=k) for k in api_keys]
  model_name = getattr(settings, "DEFAULT_MODEL", "models/gemini-3.5-flash-lite")

  valid_items, skip = [], 0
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
      txt = open(os.path.join(d_path, fn), encoding="utf-8").read().strip()
      if (
          not txt
          or "未披露" in txt
          or "该章节未披露" in txt
          or "本报告期无" in txt
      ):
        _save_single_json(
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

  print(f"📋 已跳过 {skip:,} 份 | 剩余需走 5 折离线 Batch: {len(valid_items):,} 份")
  if not valid_items:
    return

  meta_lookup = {
      it["save_key"]: {
          "tag": it["tag"],
          "meta": it["meta"],
          "fn": it["fn"],
          "out_p": it["out_p"],
      }
      for it in valid_items
  }
  all_chunks = [
      valid_items[i : i + mini_batch_size]
      for i in range(0, len(valid_items), mini_batch_size)
  ]
  sub_jobs = [
      all_chunks[i : i + max_chunks_per_job]
      for i in range(0, len(all_chunks), max_chunks_per_job)
  ]
  print(
      f"✂️ 已拆分为 {len(sub_jobs)} 个高稳小批次（每批约 {max_chunks_per_job * mini_batch_size:,} 份）"
  )

  active_slots = [None] * len(clients)
  next_sub_idx = 0
  total_restored = 0
  completed_states = {
      "JOB_STATE_SUCCEEDED",
      "JOB_STATE_FAILED",
      "JOB_STATE_CANCELLED",
      "JOB_STATE_EXPIRED",
  }

  while next_sub_idx < len(sub_jobs) or any(
      s is not None for s in active_slots
  ):
    for key_idx in range(len(clients)):
      if active_slots[key_idx] is None and next_sub_idx < len(sub_jobs):
        sub_idx = next_sub_idx
        next_sub_idx += 1
        chunks = sub_jobs[sub_idx]

        jsonl_path = os.path.join(
            batch_work_dir, f"batch_part_{sub_idx+1:02d}.jsonl"
        )
        with open(jsonl_path, "w", encoding="utf-8") as jf:
          for c_idx, chunk in enumerate(chunks):
            req_line = {
                "key": f"p{sub_idx}_c{c_idx}",
                "request": {
                    "contents": [{
                        "parts": [{
                            "text": Agent1Feature.get_batch_prompt(chunk, SW_31)
                        }],
                        "role": "user",
                    }],
                    "systemInstruction": {
                        "parts": [{"text": Agent1Feature.SYSTEM_INSTRUCTION}]
                    },

                       "generationConfig": {
                        "responseMimeType": "application/json",
                        "responseSchema": Agent1Feature.BATCH_SCHEMA,
                        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                    },

                },
            }
            jf.write(json.dumps(req_line, ensure_ascii=False) + "\n")

        client = clients[key_idx]
        uploaded = _retry_call(
            lambda: client.files.upload(
                file=jsonl_path,
                config=types.UploadFileConfig(
                    display_name=f"sdg_p{sub_idx+1}", mime_type="jsonl"
                ),
            ),
            f"Key#{key_idx+1}上传第{sub_idx+1}批",
        )
        job = _retry_call(
            lambda: client.batches.create(
                model=model_name,
                src=uploaded.name,
                config={"display_name": f"sdg-50off-part-{sub_idx+1:02d}"},
            ),
            f"Key#{key_idx+1}创建第{sub_idx+1}批",
        )
        active_slots[key_idx] = (sub_idx, job.name)
        print(
            f"🚀 [Key#{key_idx+1}] 已提交第 {sub_idx+1}/{len(sub_jobs)} 批 -> {job.name}"
        )
        time.sleep(8)  # 错峰提交防撞速率墙

    time.sleep(25)

    for key_idx in range(len(clients)):
      slot = active_slots[key_idx]
      if slot is None:
        continue
      sub_idx, job_name = slot
      client = clients[key_idx]
      try:
        job = client.batches.get(name=job_name)
      except Exception as e:
        print(f"   ⚠️ 查询状态网络波动 ({str(e)[:60]})，下轮继续...")
        continue

      state = job.state.name
      if state in completed_states:
        active_slots[key_idx] = None
        if state == "JOB_STATE_SUCCEEDED":
          raw_bytes = _retry_call(
              lambda: client.files.download(file=job.dest.file_name),
              f"Key#{key_idx+1}下载第{sub_idx+1}批",
          )
          part_restored = 0
          first_err_logged = False
          for line in raw_bytes.decode("utf-8").splitlines():
            if not line.strip():
              continue
            try:
              text_out = json.loads(line)["response"]["candidates"][0][
                  "content"
              ]["parts"][0]["text"]
              for item in json.loads(text_out).get("results", []):
                sk = item.get("save_key")
                if sk in meta_lookup:
                  info = meta_lookup[sk]
                  _save_single_json(
                      info["out_p"],
                      info["tag"],
                      info["meta"],
                      info["fn"],
                      sk,
                      item["analysis"],
                  )
                  part_restored += 1
            except Exception:
              if not first_err_logged:
                print(f"   ⚠️ 样本行未返回正常结果: {line[:150]}")
                first_err_logged = True
          total_restored += part_restored
          print(
              f"🎉 [Key#{key_idx+1}] 第 {sub_idx+1}/{len(sub_jobs)} 批完成并落盘 {part_restored:,} 份！（累计新增: {total_restored:,}）"
          )
        else:
          print(
              f"❌ [Key#{key_idx+1}] 第 {sub_idx+1} 批异常结束 ({state}): {job.error}"
          )
      else:
        print(
            f"⏳ [{time.strftime('%H:%M:%S')}] Key#{key_idx+1} 第 {sub_idx+1}/{len(sub_jobs)} 批状态: {state}"
        )

  print(f"\n🏆 全部 5 折离线批次运行完毕！共新增落盘 {total_restored:,} 份结构化打分 JSON！")

def _save_single_json(out_p, tag, meta, fn, sk, res):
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
  run_chunked_50off_batches()
