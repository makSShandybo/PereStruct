"""Recognition of the text blocks: an open vision-language model run locally (Apple Silicon, MLX) or through
an OpenAI-compatible server (vLLM on a CUDA machine)."""
import base64
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

OUTPUT_JSON_PATH = "dataset_with_ocr.json"
OCR_TYPES = {"title", "plain text"}


def safe_save_json(data, filepath):
    """Atomically save JSON to file."""
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=dir_name if dir_name else '.',
        delete=False,
        suffix='.tmp'
    ) as tmp_file:
        json.dump(data, tmp_file, ensure_ascii=False, indent=2)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        temp_name = tmp_file.name

    os.replace(temp_name, filepath)


LOCAL_OCR_MODEL = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
LOCAL_OCR_PROMPT = (
    "Перепиши текст с изображения точно так, как он напечатан: сохраняй орфографию, "
    "пунктуацию, регистр и разбиение на строки. Ничего не исправляй и не добавляй. "
    "Выведи только текст."
)


# Qwen3-VL-8B fine-tuned on the training pages of the benchmark (LoRA merged, 4-bit MLX build).
# Trained on crops upscaled 1.5x (Lanczos) with the prompt below; both must be kept at inference.
FT_OCR_MODEL = os.environ.get("PERESTRUCT_OCR_MODEL", str(Path(__file__).resolve().parent / "model" / "qwen3-vl-8b-ft-x1.5-4bit"))
FT_OCR_PROMPT = (
    "Перепиши текст с изображения точно так, как он напечатан, одной строкой: слова, перенесённые "
    "на следующую строку, соединяй; орфографию, пунктуацию и регистр сохраняй. Ничего не исправляй "
    "и не добавляй. Выведи только текст."
)
FT_OCR_SCALE = 1.5


def crop_block(img, box):
    """Crop one block from a PIL image (normalised box coordinates)."""
    w, h = img.size
    c = box["box_coord"]
    return img.crop((int(c["x1"] * w), int(c["y1"] * h), int(c["x2"] * w), int(c["y2"] * h)))


def run_ocr_local(yolo_boxes_data, output_file=OUTPUT_JSON_PATH, model_repo=LOCAL_OCR_MODEL,
                  prompt=LOCAL_OCR_PROMPT, max_tokens=3000, scale=1.0):
    """OCR of text blocks with an open vision-language model running locally (Apple Silicon, MLX).

    Default: Qwen3-VL-8B-Instruct, 4-bit (Apache-2.0), selected on the validation pages of the
    benchmark. No API key and no network access are needed after the weights are downloaded.
    Resumable: blocks that already have "text" in `output_file` are skipped.
    """
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    dataset = yolo_boxes_data
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                dataset = json.load(f)
            print(f"Found progress file '{output_file}'.")
        except json.JSONDecodeError:
            dataset = yolo_boxes_data

    model, processor = load(model_repo)
    chat = apply_chat_template(processor, model.config, prompt, num_images=1)
    todo = sum(1 for p in dataset for b in p["labels"] if b["box_type"] in OCR_TYPES and b.get("text") is None)
    print(f"OCR ({model_repo}): {todo} blocks to process")

    with tempfile.TemporaryDirectory() as tmp, tqdm(total=todo, desc="OCR Progress") as bar:
        crop_file = os.path.join(tmp, "crop.png")
        for page in dataset:
            if not os.path.exists(page["img_path"]):
                print(f"File not found: {page['img_path']}. Skipping page.")
                continue
            with Image.open(page["img_path"]) as img:
                img = img.convert("RGB")
                for box in page["labels"]:
                    if box["box_type"] not in OCR_TYPES or box.get("text") is not None:
                        continue
                    crop = crop_block(img, box)
                    if crop.width == 0 or crop.height == 0:
                        box["text"] = ""
                    else:
                        if scale != 1.0:
                            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                                               Image.LANCZOS)
                        crop.save(crop_file)
                        res = generate(model, processor, chat, image=[crop_file], max_tokens=max_tokens,
                                       temperature=0.0, verbose=False)
                        box["text"] = res.text if hasattr(res, "text") else str(res)
                    bar.update(1)
            safe_save_json(dataset, output_file)
    return dataset


def run_ocr_server(dataset, url, model, prompt=FT_OCR_PROMPT, scale=FT_OCR_SCALE, max_tokens=3000, workers=16):
    """OCR of text blocks through an OpenAI-compatible server (vLLM on a CUDA machine) that serves the
    fine-tuned model in full precision. Same crop, 1.5x Lanczos upscaling, prompt and greedy decoding as the
    local backend; the blocks of a page are sent concurrently. Fills box["text"] in place."""
    def one(crop):
        if crop.width == 0 or crop.height == 0:
            return ""
        if scale != 1.0:
            crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
        buf = BytesIO()
        crop.save(buf, format="PNG")
        body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}},
            {"type": "text", "text": prompt}]}]}
        r = requests.post(url.rstrip("/") + "/chat/completions", json=body, timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    with ThreadPoolExecutor(workers) as ex:
        for page in dataset:
            with Image.open(page["img_path"]) as img:
                img = img.convert("RGB")
                todo = [b for b in page["labels"] if b["box_type"] in OCR_TYPES and b.get("text") is None]
                crops = [crop_block(img, b) for b in todo]
            for b, t in zip(todo, ex.map(one, crops)):
                b["text"] = t
    return dataset


def run_ocr(yolo_boxes_data, output_file=OUTPUT_JSON_PATH, backend="local-ft"):
    """Run OCR on text blocks. backend: "local-ft" (default: open model fine-tuned on the benchmark's
    training pages, 4-bit) or "local" (the same model without fine-tuning)."""
    if backend == "local":
        return run_ocr_local(yolo_boxes_data, output_file=output_file)
    if backend == "local-fp":  # the model WITHOUT fine-tuning, with the prompt and the 1.5x upscaling of the fine-tuned one
        return run_ocr_local(yolo_boxes_data, output_file=output_file, model_repo=LOCAL_OCR_MODEL,
                             prompt=FT_OCR_PROMPT, scale=FT_OCR_SCALE)
    if backend == "local-ft":
        if not Path(FT_OCR_MODEL).exists():
            raise FileNotFoundError(f"Fine-tuned OCR model not found: {FT_OCR_MODEL}. Put the weights there, set "
                                    "PERESTRUCT_OCR_MODEL, or use backend=\"local\" (the model without fine-tuning).")
        return run_ocr_local(yolo_boxes_data, output_file=output_file, model_repo=FT_OCR_MODEL,
                             prompt=FT_OCR_PROMPT, scale=FT_OCR_SCALE)
    raise ValueError(f"Unknown OCR backend: {backend}")
