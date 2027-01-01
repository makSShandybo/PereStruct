"""Merge a LoRA adapter into the base model and save a standalone checkpoint (bf16 safetensors + processor).

The merged folder needs no peft and can be converted to other formats (e.g. mlx 4-bit on a Mac):

  python merge_lora.py --adapter runs/ft_x1.5/best --out merged/qwen3-vl-8b-ft-x1.5
  python merge_lora.py --adapter runs/ft_x1.5/best --out merged/qwen3-vl-8b-ft-x1.5 --check 20

--check N compares the merged model with base + adapter on the first N validation blocks (greedy decoding)
and reports how many outputs are identical. Merging adds the low-rank update to bf16 weights, so rare
differences of a character are possible; many differences mean that something went wrong.

Peak memory: one copy of the model on the GPU (about 18 GB); with --check the adapter model is freed first.
"""
import argparse
import gc
from pathlib import Path

import torch

from common import BASE_MODEL, FT_PROMPT, HERE, Crops, encode_example, read_jsonl


def generate(model, processor, crops, rows, max_new_tokens):
    out = []
    for r in rows:
        enc = encode_example(processor, crops(r), FT_PROMPT).to(model.device)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        out.append(processor.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--check", type=int, default=0, help="compare with base + adapter on N validation blocks")
    ap.add_argument("--scale", type=float, default=1.5, help="crop upscaling for --check (as in training)")
    ap.add_argument("--max-pixels", type=int, default=3_000_000)
    ap.add_argument("--max-new-tokens", type=int, default=2000)
    a = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, a.adapter).eval()

    ref = rows = crops = None
    if a.check:
        crops = Crops(HERE, a.scale, a.max_pixels)
        rows = read_jsonl(HERE / "data" / "valid.jsonl")[:a.check]
        ref = generate(model, processor, crops, rows, a.max_new_tokens)

    model = model.merge_and_unload(safe_merge=True)      # safe_merge: fails on NaN instead of saving them
    left = [n for n, _ in model.named_parameters() if "lora_" in n]
    assert not left, f"adapter weights left after merging: {left[:3]}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    print(f"merged model saved to {out} ({size:.1f} GB of weights)", flush=True)

    if a.check:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForImageTextToText.from_pretrained(out, dtype=torch.bfloat16, device_map="auto").eval()
        got = generate(model, AutoProcessor.from_pretrained(out), crops, rows, a.max_new_tokens)
        same = sum(x == y for x, y in zip(ref, got))
        print(f"check: {same}/{len(rows)} outputs identical to base + adapter", flush=True)
        for r, x, y in zip(rows, ref, got):
            if x != y:
                print(f"  differs: page {r['page']} block {r['block']}\n    adapter: {x[:120]}\n    merged:  {y[:120]}", flush=True)


if __name__ == "__main__":
    main()
