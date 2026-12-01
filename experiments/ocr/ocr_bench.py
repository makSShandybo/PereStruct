"""OCR of gold text blocks (benchmark) with open models, and scoring against the audited gold text.

Input of every model is exactly what the pipeline sends to OCR: the crop of one block box.
Outputs are cached per block in work/ocr/<model>/<page stem>.json, so runs are resumable.

Run in the `perestruct-ocr` environment:
  python experiments/ocr/ocr_bench.py run --model paddleocr-vl --splits val
  python experiments/ocr/ocr_bench.py score --splits val
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("textpost", ROOT / "perestruct" / "textpost.py")
_textpost = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_textpost)
join_lines = _textpost.join_lines  # same post-processing as the pipeline
OUT = ROOT / "work" / "ocr"
TEXT_TYPES = ("plain text", "title")
CYR = "а-яёА-ЯЁ"

GENERIC_PROMPT = ("Перепиши текст с изображения точно так, как он напечатан: сохраняй орфографию, "
                  "пунктуацию, регистр и разбиение на строки. Ничего не исправляй и не добавляй. "
                  "Выведи только текст.")
# prompt of the fine-tuned model (experiments/ocr/server/common.py)
FT_PROMPT = ("Перепиши текст с изображения точно так, как он напечатан, одной строкой: слова, перенесённые "
             "на следующую строку, соединяй; орфографию, пунктуацию и регистр сохраняй. Ничего не исправляй "
             "и не добавляй. Выведи только текст.")
MODELS = {
    "tesseract": {"kind": "tesseract"},
    "ppocrv5-eslav": {"kind": "paddle"},
    "paddleocr-vl": {"kind": "mlx", "repo": "mlx-community/PaddleOCR-VL-1.6-4bit", "prompt": "OCR:"},
    "paddleocr-vl-bf16": {"kind": "mlx", "repo": "PaddlePaddle/PaddleOCR-VL-1.6", "prompt": "OCR:"},
    "glm-ocr": {"kind": "mlx", "repo": "mlx-community/GLM-OCR-bf16", "prompt": "Text Recognition:"},
    "qwen3-vl-8b": {"kind": "mlx", "repo": "mlx-community/Qwen3-VL-8B-Instruct-4bit", "prompt": GENERIC_PROMPT},
    "qwen3.8-27b": {"kind": "mlx", "repo": "mlx-community/Qwen3.8-27B-4bit", "prompt": GENERIC_PROMPT},
    # LoRA fine-tune (crops x1.5) merged into the base model and quantised locally with mlx_vlm convert -q --q-bits 4;
    # run with --prep up15, as in training
    "qwen3-vl-8b-ft-x1.5-4bit": {"kind": "mlx", "repo": str(ROOT / "work/ocr_models/qwen3-vl-8b-ft-x1.5-4bit"), "prompt": FT_PROMPT},
}


def load_split(splits):
    split = json.loads((ROOT / "perestruct_benchmark/split.json").read_text())
    names = {n for s in splits for n in split[s]}
    pages = [p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if p["img_path"] in names]
    return sorted(pages, key=lambda p: int(p["img_path"].split(".")[0]))


def text_blocks(page):
    return [b for b in page["labels"] if b["box_type"] in TEXT_TYPES]


def crop_path(page, block):
    """Crop exactly as perestruct/ocr.py does (int-truncated box, no padding); cached as PNG."""
    from PIL import Image
    f = OUT / "crops" / Path(page["img_path"]).stem / f"{block['index']}.png"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(ROOT / "perestruct_benchmark/images" / page["img_path"]) as img:
            w, h = img.size
            c = block["box_coord"]
            img.convert("RGB").crop((int(c["x1"] * w), int(c["y1"] * h), int(c["x2"] * w), int(c["y2"] * h))).save(f)
    return f


PREPS = ("up15", "up2", "gray", "clahe", "sharp", "pad", "bin", "up2clahe", "up2sharp")


def prep_path(page, block, prep):
    """Crop after an optional image filter (cached). Variants are compared on val only.
    up15/up2: Lanczos upscaling x1.5/x2; gray: greyscale; clahe: CLAHE on the L channel (clip 2, 8x8 tiles);
    sharp: unsharp mask (sigma 1.5, amount 1); pad: 16 px white border; bin: Sauvola-like adaptive threshold."""
    src = crop_path(page, block)
    if not prep:
        return src
    f = OUT / f"crops@{prep}" / Path(page["img_path"]).stem / f"{block['index']}.png"
    if not f.exists():
        import cv2
        f.parent.mkdir(parents=True, exist_ok=True)
        im = cv2.imread(str(src))
        for step in {"up2clahe": ("clahe", "up2"), "up2sharp": ("up2", "sharp")}.get(prep, (prep,)):
            if step in ("up15", "up2"):
                k = 1.5 if step == "up15" else 2.0
                im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4)
            elif step == "gray":
                im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            elif step == "clahe":
                lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
                lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
                im = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            elif step == "sharp":
                im = cv2.addWeighted(im, 2.0, cv2.GaussianBlur(im, (0, 0), 1.5), -1.0, 0)
            elif step == "pad":
                im = cv2.copyMakeBorder(im, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            elif step == "bin":
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                im = cv2.cvtColor(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15), cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(f), im)
    return f


# ---------------------------------------------------------------- backends
def make_backend(name):
    cfg = MODELS[name]
    if cfg["kind"] == "tesseract":
        import pytesseract
        from PIL import Image
        tess = f'--tessdata-dir "{ROOT / "work/ocr_models/tessdata"}" --psm 6'
        return lambda path: pytesseract.image_to_string(Image.open(path), lang="rus", config=tess)
    if cfg["kind"] == "paddle":
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(lang="ru", ocr_version="PP-OCRv5", use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)

        def run(path):
            res = ocr.predict(str(path))[0]
            items = sorted(zip(res["rec_boxes"], res["rec_texts"]), key=lambda x: (x[0][1] + x[0][3]) / 2)
            if not items:
                return ""
            # the detector returns word groups; rebuild lines: same line if the y-centre is within
            # half of the median box height of the line's first box, then left to right
            hmed = sorted(b[3] - b[1] for b, _ in items)[len(items) // 2]
            lines, cur, y0 = [], [], None
            for b, t in items:
                yc = (b[1] + b[3]) / 2
                if y0 is not None and yc - y0 > 0.5 * hmed:
                    lines.append(cur)
                    cur, y0 = [], None
                if y0 is None:
                    y0 = yc
                cur.append((b[0], t))
            lines.append(cur)
            return "\n".join(" ".join(t for _, t in sorted(l, key=lambda x: x[0])) for l in lines)
        return run
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(cfg["repo"])
    prompt = apply_chat_template(processor, model.config, cfg["prompt"], num_images=1)

    def run(path):
        r = generate(model, processor, prompt, image=[str(path)], max_tokens=3000, temperature=0.0, verbose=False)
        return r.text if hasattr(r, "text") else str(r)
    return run


def cmd_run(a):
    backend = make_backend(a.model)
    out = OUT / (a.model + (f"@{a.prep}" if a.prep else ""))
    out.mkdir(parents=True, exist_ok=True)
    for page in load_split(a.splits):
        f = out / (Path(page["img_path"]).stem + ".json")
        done = json.loads(f.read_text()) if f.exists() else {}
        blocks = text_blocks(page)[: a.limit] if a.limit else text_blocks(page)
        t0, n = time.time(), 0
        for b in blocks:
            k = str(b["index"])
            if k in done:
                continue
            t = time.time()
            try:
                txt = backend(prep_path(page, b, a.prep))
            except Exception as e:  # keep going, record the failure
                txt, done[k] = None, {"error": repr(e)[:300]}
            if txt is not None:
                done[k] = {"text": txt, "sec": round(time.time() - t, 3)}
            n += 1
            if n % 20 == 0:
                f.write_text(json.dumps(done, ensure_ascii=False, indent=0))
        f.write_text(json.dumps(done, ensure_ascii=False, indent=0))
        print(f"{a.model} {page['img_path']}: {n} new blocks in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- scoring
def strict(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def soft(t):
    t = strict(t).lower().replace("ё", "е")
    t = re.sub(r"[«»„“”\"]", '"', t)
    t = re.sub(r"[‘’`']", "'", t)
    t = re.sub(r"\s*[–—−]\s*", " - ", t)
    return re.sub(r"\s+", " ", t).strip()


def page_hyp(model, page):
    """Hypothesis text per block index for a model name, or the raw OCR output stored in the dataset."""
    if model == "dataset-raw":
        return {str(b["index"]): b.get("text") or "" for b in text_blocks(page)}
    f = OUT / model / (Path(page["img_path"]).stem + ".json")
    if not f.exists():
        return {}
    return {k: v.get("text") for k, v in json.loads(f.read_text()).items()}


def score(models, pages, hyp_of=page_hyp, post=join_lines):
    from rapidfuzz.distance import Levenshtein as L
    rows = {}
    for m in models:
        e_s = e_f = n_c = e_w = n_w = cat = empty = n = ins = dele = 0
        hyp_len = 0
        for page in pages:
            hyp = hyp_of(m, page)
            for b in text_blocks(page):
                g = strict(b["text_clean"])
                h = hyp.get(str(b["index"]))
                if h is None or not g:
                    continue
                h = post(h)
                d = L.distance(g, h)
                ops = L.editops(g, h)
                ins += sum(o.tag == "insert" for o in ops)
                dele += sum(o.tag == "delete" for o in ops)
                e_s += d
                e_f += L.distance(soft(g), soft(h))
                n_c += len(g)
                hyp_len += len(h)
                e_w += L.distance(g.split(), h.split())
                n_w += len(g.split())
                cat += d / len(g) > 0.2
                empty += not h
                n += 1
        if n:
            rows[m] = {"blocks": n, "cer": e_s / n_c, "cer_soft": e_f / n_c, "wer": e_w / n_w, "catastrophic": cat / n,
                       "empty": empty / n, "ins": ins / n_c, "del": dele / n_c, "len_ratio": hyp_len / n_c}
    return rows


def print_rows(rows):
    print(f"{'model':28s} {'blocks':>6s} {'CER':>7s} {'CERsoft':>8s} {'WER':>7s} {'CER>20%':>8s} {'empty':>6s} {'ins':>6s} {'del':>6s} {'len':>6s}")
    for m, r in sorted(rows.items(), key=lambda x: x[1]["cer"]):
        print(f"{m:28s} {r['blocks']:6d} {r['cer']*100:6.2f}% {r['cer_soft']*100:7.2f}% {r['wer']*100:6.2f}% {r['catastrophic']*100:7.1f}% "
              f"{r['empty']*100:5.1f}% {r['ins']*100:5.2f}% {r['del']*100:5.2f}% {r['len_ratio']:6.3f}")


def cmd_score(a):
    pages = load_split(a.splits)
    models = a.models or ["dataset-raw"] + sorted(d.name for d in OUT.iterdir() if d.is_dir() and not d.name.startswith("crops"))
    rows = score(models, pages)
    print(f"splits={a.splits}, gold, hypotheses after deterministic line joining")
    print_rows(rows)
    (OUT / f"scores_{'_'.join(a.splits)}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=list(MODELS))
    r.add_argument("--splits", nargs="+", default=["val"])
    r.add_argument("--prep", default="", choices=("",) + PREPS, help="image filter applied to the crop")
    r.add_argument("--limit", type=int, default=0, help="first N blocks per page (smoke test)")
    s = sub.add_parser("score")
    s.add_argument("--splits", nargs="+", default=["val"])
    s.add_argument("--models", nargs="*")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)
