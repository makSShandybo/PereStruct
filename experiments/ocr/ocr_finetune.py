"""Fine-tuning data for block OCR (LoRA on Qwen3-VL-8B with mlx-vlm), from the frozen gold.

Training rows: text blocks of the 87 training pages of split. Validation rows:
blocks of the 8 validation pages. Test pages are never touched here.

The target is the gold text as stored: one line per block, words hyphenated across lines already joined,
block-final hyphens kept. The prompt therefore asks for exactly that, and the same prompt must be used
at inference with the adapter (ocr_bench.py model "qwen3-vl-8b-ft").

  python experiments/ocr/ocr_finetune.py data --prep up2      # writes work/ocr_ft/data_up2/{train,valid}.jsonl
  python experiments/ocr/ocr_finetune.py cmd  --prep up2      # prints the training command
"""
import argparse
import json
import random
from pathlib import Path

import ocr_bench as ob

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "ocr_ft"
FT_PROMPT = ("Перепиши текст с изображения точно так, как он напечатан, одной строкой: слова, перенесённые "
             "на следующую строку, соединяй; орфографию, пунктуацию и регистр сохраняй. Ничего не исправляй "
             "и не добавляй. Выведи только текст.")


def rows(split, prep):
    out = []
    for page in ob.load_split([split]):
        for b in ob.text_blocks(page):
            gold = ob.strict(b.get("text_clean") or "")
            if not gold:
                continue
            out.append({"images": [str(ob.prep_path(page, b, prep))],
                        "messages": [{"role": "user", "content": FT_PROMPT}, {"role": "assistant", "content": gold}],
                        "page": page["img_path"], "block": b["index"]})
    return out


def cmd_data(a):
    d = OUT / f"data_{a.prep or 'raw'}"
    d.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        r = rows(split, a.prep)
        if name == "train":
            random.Random(0).shuffle(r)
        (d / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in r) + "\n", encoding="utf-8")
        n = [len(x["messages"][1]["content"]) for x in r]
        print(f"{name}: {len(r)} blocks, {sum(n)} characters, longest {max(n)}, pages {len({x['page'] for x in r})}")


def cmd_cmd(a):
    d = OUT / f"data_{a.prep or 'raw'}"
    print("python -m mlx_vlm.train --model", ob.MODELS["qwen3-vl-8b"]["repo"], "--data", d, "--train-type lora --lora-rank 16 --lora-alpha 32 "
          "--batch-size 1 --gradient-accumulation-steps 8 --epochs 2 --learning-rate 1e-4 --lr-schedule cosine_decay --warmup-steps 30 "
          "--grad-checkpoint --steps-per-eval 500 --val-batches 100 --steps-per-save 500 --output-path", OUT / f"adapter_{a.prep or 'raw'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("data", "cmd"):
        sub.add_parser(n).add_argument("--prep", default="up2", choices=("",) + ob.PREPS)
    a = ap.parse_args()
    {"data": cmd_data, "cmd": cmd_cmd}[a.cmd](a)
