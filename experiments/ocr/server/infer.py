"""Run the (fine-tuned) model on benchmark blocks and write predictions in the format of tools/ocr_bench.py.

  python infer.py --adapter runs/lora_r16/best --name qwen3-vl-8b-ft --split valid
  python infer.py --no-adapter --name qwen3-vl-8b-fp-up2 --split valid      # zero-shot baseline, same weights
  python infer.py --adapter runs/lora_r16/best --name qwen3-vl-8b-ft --split test   # once, after the choice on valid

Output: pred/<name>/<page stem>.json = {block index: {"text": ..., "sec": ...}}; resumable.
Copy pred/<name> into work/ocr/<name> of the main repository and score it with
`python tools/ocr_bench.py score --splits val --models <name>`.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from common import BASE_MODEL, FT_PROMPT, HERE, ZS_PROMPT, Crops, encode_example, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--adapter")
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--max-pixels", type=int, default=3_000_000)
    ap.add_argument("--max-new-tokens", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert bool(a.adapter) != a.no_adapter, "give --adapter PATH or --no-adapter"

    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    prompt = FT_PROMPT if a.adapter else ZS_PROMPT
    crops = Crops(HERE, a.scale, a.max_pixels)
    rows = read_jsonl(HERE / "data" / f"{a.split}.jsonl")
    rows = rows[:a.limit] if a.limit else rows
    out = HERE / "pred" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pages = {}
    for r in rows:
        pages.setdefault(r["page"], []).append(r)
    for page, rs in pages.items():
        f = out / (Path(page).stem + ".json")
        done = json.loads(f.read_text()) if f.exists() else {}
        t0 = time.time()
        for r in rs:
            k = str(r["block"])
            if k in done:
                continue
            t = time.time()
            enc = encode_example(processor, crops(r), prompt).to(model.device)
            with torch.no_grad():
                ids = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
            txt = processor.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            done[k] = {"text": txt, "sec": round(time.time() - t, 3)}
            f.write_text(json.dumps(done, ensure_ascii=False, indent=0))
        print(f"{a.name} {page}: {len(rs)} blocks, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
