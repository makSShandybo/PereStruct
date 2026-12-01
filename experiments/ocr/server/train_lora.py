"""LoRA fine-tuning of Qwen3-VL-8B-Instruct for block OCR of the PereStruct benchmark.

  python train_lora.py --out runs/lora_r16                      # audited training blocks only
  python train_lora.py --out runs/lora_r16 --resume             # continue from the last checkpoint

Checkpoints (adapter + optimizer + step) are written to <out>/last every --save-every optimizer steps;
the adapter with the lowest validation loss is kept in <out>/best. Model selection uses the validation
pages only; the test pages are not read by this script.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from common import BASE_MODEL, FT_PROMPT, HERE, Crops, encode_example, read_jsonl

SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def language_linear_names(model):
    """Linear layers of the language model only (the vision tower stays frozen unless --train-vision)."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in SUFFIXES and "visual" not in n and "vision" not in n]
    assert names, "no target modules found - print(model) and adjust SUFFIXES"
    return names


def to_device(enc, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}


@torch.no_grad()
def val_loss(model, processor, crops, rows, device):
    model.eval()
    tot = n = 0
    for r in rows:
        enc = to_device(encode_example(processor, crops(r), FT_PROMPT, r["text"]), device)
        k = int((enc["labels"] != -100).sum())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tot += float(model(**enc).loss) * k
        n += k
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--extra", nargs="*", default=[], help="additional training jsonl files")
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--scale", type=float, default=1.5, help="crop upscaling; use the same value at inference")
    ap.add_argument("--max-pixels", type=int, default=3_000_000)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8, help="blocks per optimizer step (batch size is 1)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--train-vision", action="store_true", help="also put LoRA on the vision tower linears")
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--val-blocks", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes 4-bit base (for GPUs under ~24 GB)")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training blocks (smoke test)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(a.model)
    kw = {"dtype": torch.bfloat16, "device_map": "auto"}
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(a.model, **kw)
    if a.load_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    last = out / "last"
    state = json.loads((last / "state.json").read_text()) if a.resume and (last / "state.json").exists() else None
    if state:
        model = PeftModel.from_pretrained(model, last, is_trainable=True)
    else:
        targets = language_linear_names(model)
        if a.train_vision:
            targets += [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ("visual" in n or "vision" in n)]
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                                 target_modules=targets, task_type="CAUSAL_LM"))
    if a.grad_checkpoint:
        # non-reentrant checkpointing keeps gradients flowing although the checkpointed inputs are frozen
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    model.train()

    train = read_jsonl(Path(a.data) / "train.jsonl")
    for f in a.extra:
        train += read_jsonl(f)
    if a.limit:
        train = train[:a.limit]
    valid = read_jsonl(Path(a.data) / "valid.jsonl")
    random.Random(a.seed).shuffle(valid)
    valid = sorted(valid[:a.val_blocks], key=lambda r: r["image"])
    crops, vcrops = Crops(HERE, a.scale, a.max_pixels), Crops(HERE, a.scale, a.max_pixels)

    total_steps = math.ceil(len(train) * a.epochs / a.accum)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) if s < a.warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total_steps - a.warmup))))
    step, best = 0, float("inf")
    if state:
        ck = torch.load(last / "trainer.pt", map_location="cpu")
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = state["step"], state["best"]
        print(f"resumed at optimizer step {step}/{total_steps}, best val loss {best:.4f}")
    log = (out / "log.jsonl").open("a")
    print(f"train blocks {len(train)}, val blocks {len(valid)}, optimizer steps {total_steps}, device {device}")

    def order(epoch):
        # pages in random order, blocks of a page together: each page image is opened once per epoch
        rnd = random.Random(a.seed + epoch)
        pages = {}
        for r in train:
            pages.setdefault(r["image"], []).append(r)
        keys = list(pages)
        rnd.shuffle(keys)
        seq = []
        for k in keys:
            rnd.shuffle(pages[k])
            seq += pages[k]
        return seq

    seq = [r for e in range(math.ceil(a.epochs)) for r in order(e)][: total_steps * a.accum]
    t0, run = time.time(), 0.0
    for i in range(step * a.accum, len(seq)):
        r = seq[i]
        enc = to_device(encode_example(processor, crops(r), FT_PROMPT, r["text"]), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(**enc).loss
        (loss / a.accum).backward()
        run += loss.item() / a.accum
        if (i + 1) % a.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "loss": round(run, 4), "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1)}
        run = 0.0
        if step % a.eval_every == 0 or step == total_steps:
            rec["val_loss"] = round(val_loss(model, processor, vcrops, valid, device), 4)
            if rec["val_loss"] < best:
                best = rec["val_loss"]
                model.save_pretrained(out / "best")
        if step % a.save_every == 0 or step == total_steps or "val_loss" in rec:
            model.save_pretrained(last)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, last / "trainer.pt")
            (last / "state.json").write_text(json.dumps({"step": step, "best": best, "args": vars(a)}))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or "val_loss" in rec:
            print(rec, flush=True)
    print("done; best val loss", best)


if __name__ == "__main__":
    main()
