"""The whole system: layout detection -> block recognition -> text clean-up -> article assembly."""
import json
import tempfile
from pathlib import Path

from .assemble import ArticleAssembler
from .ocr import run_ocr
from .textpost import clean_file
from .yolo import get_yolo_boxes


def parse_papers(images_dir, output_dir, threshold=0.55, detector_weights="model/layout_detector.pt",
                 ocr_backend="local-ft", keep_intermediate=False):
    """Process every .jpg page of `images_dir`; write the final JSON and pictures of the articles to `output_dir`.

    threshold: cut of the article clustering (0.55 was chosen on the validation pages).
    detector_weights: detector weights, relative to the package directory.
    ocr_backend: "local-ft" (the fine-tuned recogniser, default) or "local" (the same model without fine-tuning).
    keep_intermediate: keep the JSON of every stage in `output_dir`.
    """
    images = Path(images_dir)
    if not images.exists():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out if keep_intermediate else Path(tempfile.mkdtemp())
    f_det, f_ocr, f_text = work / "01_detection.json", work / "02_recognition.json", work / "03_text.json"
    f_final = out / ("04_articles.json" if keep_intermediate else "final_result.json")

    print("[1/4] layout detection")
    boxes = get_yolo_boxes(str(images), model_weights=detector_weights, conf=0.05)
    if not boxes:
        raise ValueError("No images or blocks found.")
    f_det.write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      {len(boxes)} pages")
    print("[2/4] block recognition")
    run_ocr(boxes, output_file=str(f_ocr), backend=ocr_backend)
    print("[3/4] text clean-up")
    clean_file(str(f_ocr), str(f_text))
    print("[4/4] article assembly")
    result = ArticleAssembler(threshold=threshold).process_file(str(f_text), str(f_final), viz_output_dir=str(out / "visualizations"))
    print(f"done: {f_final.resolve()}")
    return result
