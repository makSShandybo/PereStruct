"""Shared pieces of the server-side OCR fine-tuning scripts (PyTorch + transformers + peft)."""
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
# target = gold text as stored in the benchmark: one line per block, line-break hyphenation joined
FT_PROMPT = ("Перепиши текст с изображения точно так, как он напечатан, одной строкой: слова, перенесённые "
             "на следующую строку, соединяй; орфографию, пунктуацию и регистр сохраняй. Ничего не исправляй "
             "и не добавляй. Выведи только текст.")
# prompt of the zero-shot baseline (tools/ocr_bench.py); use it with --no-adapter runs
ZS_PROMPT = ("Перепиши текст с изображения точно так, как он напечатан: сохраняй орфографию, "
             "пунктуацию, регистр и разбиение на строки. Ничего не исправляй и не добавляй. "
             "Выведи только текст.")
Image.MAX_IMAGE_PIXELS = None


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class Crops:
    """Block crops exactly as the pipeline makes them (int-truncated box, no padding), then Lanczos
    upscaling by `scale`; the result is capped at `max_pixels` keeping the aspect ratio."""

    def __init__(self, root, scale=1.5, max_pixels=3_000_000):
        self.root, self.scale, self.max_pixels, self._page = Path(root), scale, max_pixels, (None, None)

    def __call__(self, row):
        if self._page[0] != row["image"]:
            self._page = (row["image"], Image.open(self.root / row["image"]).convert("RGB"))
        img = self._page[1]
        w, h = img.size
        x1, y1, x2, y2 = row["box"]
        c = img.crop((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))
        k = self.scale
        if c.width * c.height * k * k > self.max_pixels:
            k = (self.max_pixels / (c.width * c.height)) ** 0.5
        if abs(k - 1.0) > 1e-3:
            c = c.resize((max(28, round(c.width * k)), max(28, round(c.height * k))), Image.LANCZOS)
        return c


def chat_prompt(processor, prompt):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode_example(processor, image, prompt, target=None):
    """input_ids / attention_mask / pixel tensors for one block; with `target`, also labels where the
    prompt (including the image tokens) is masked out."""
    head = chat_prompt(processor, prompt)
    if target is None:
        return processor(text=[head], images=[image], return_tensors="pt")
    enc = processor(text=[head + target + "<|im_end|>\n"], images=[image], return_tensors="pt")
    n_head = processor(text=[head], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_head] = -100
    enc["labels"] = labels
    return enc
