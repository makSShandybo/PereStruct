"""PaddleOCR-VL 1.6 on the benchmark pages (8 validation + 15 test scans, all public).

    python run.py                 # all 23 pages, skips the ones already done
    python run.py --pages 5.jpg   # one page (try this first)
    python run.py --server-url http://127.0.0.1:8118/v1   # recognition through a vLLM server (see README)

Official pipeline with default settings (model card PaddlePaddle/PaddleOCR-VL-1.6, section "Usage"):
PaddleOCRVL(pipeline_version="v1.6") -> predict -> save_to_markdown. Nothing is tuned.
For every page it writes work/<page>.json = {"text": page Markdown, "seconds": ..., "error": ...}
and keeps everything the pipeline saved in raw/<page>/."""
import argparse
import json
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pages", nargs="*")
ap.add_argument("--force", action="store_true")
ap.add_argument("--server-url", help="vLLM server started with `paddleocr genai_server` (official fast route); the built-in engine is too slow for a newspaper page")
ap.add_argument("--api-model-name", help="model name the server answers to (when vLLM was started by hand with --served-model-name)")
a = ap.parse_args()

from paddleocr import PaddleOCRVL

kw = {"vl_rec_backend": "vllm-server", "vl_rec_server_url": a.server_url} if a.server_url else {}
if a.api_model_name:
    kw["vl_rec_api_model_name"] = a.api_model_name
pipeline = PaddleOCRVL(pipeline_version="v1.6", **kw)
pages = json.loads((HERE / "pages.json").read_text())
names = a.pages or pages["val"] + pages["test"]
(HERE / "work").mkdir(exist_ok=True)
for name in names:
    out = HERE / "work" / f"{name}.json"
    if out.exists() and not a.force:
        continue
    raw = HERE / "raw" / name
    raw.mkdir(parents=True, exist_ok=True)
    t, text, err = time.time(), "", None
    try:
        for res in pipeline.predict(str(HERE / "images" / name)):
            res.save_to_json(save_path=str(raw))
            res.save_to_markdown(save_path=str(raw))
        text = "\n\n".join(f.read_text(encoding="utf-8") for f in sorted(raw.rglob("*.md")))
    except Exception:
        err = traceback.format_exc()[-3000:]
    out.write_text(json.dumps({"text": text, "seconds": round(time.time() - t, 1), "error": err}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: {len(text)} chars, {time.time() - t:.0f}s" + ("  ERROR\n" + err if err else ""), flush=True)
