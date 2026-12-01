"""PP-StructureV3 on the benchmark pages (8 validation + 15 test scans, all public).

    python run_ppstructure.py --pages 5.jpg   # one page (try this first)
    python run_ppstructure.py                 # all 23 pages, skips the ones already done

Default pipeline of PaddleOCR 3.x; the only setting is the text recognition model, the East-Slavic one
(eslav_PP-OCRv5_mobile_rec: Russian, Belarusian, Ukrainian, English), because the default model does not
read Russian. On a 36 GB Mac the pipeline is killed for lack of memory (peak 63 GB on one page, CPU).
For every page it writes results_ppstructure/<page>.json = {"text", "seconds", "error"} and keeps what
the pipeline saved in raw_ppstructure/<page>/."""
import argparse
import json
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pages", nargs="*")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

from paddleocr import PPStructureV3

pipeline = PPStructureV3(text_recognition_model_name="eslav_PP-OCRv5_mobile_rec")
pages = json.loads((HERE / "pages.json").read_text())
names = a.pages or pages["val"] + pages["test"]
(HERE / "results_ppstructure").mkdir(exist_ok=True)
for name in names:
    out = HERE / "results_ppstructure" / f"{name}.json"
    if out.exists() and not a.force:
        continue
    raw = HERE / "raw_ppstructure" / name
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
