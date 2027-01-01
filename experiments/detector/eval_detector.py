"""Evaluate layout detectors on a split of benchmark (default: test).

Reports per-class AP and two means: over the four task classes used by the pipeline
(title, plain text, figure, figure_caption) and over all classes present in the split.

Usage: python experiments/detector/eval_detector.py [--split test] [--device mps] name=weights.pt ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not hasattr(np, "trapz"):  # doclayout_yolo 0.0.4 predates numpy 2.x
    np.trapz = np.trapezoid

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "yolo_prep" / "finetune" / "dataset.yaml"
TASK_CLASSES = ["title", "plain text", "figure", "figure_caption"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=None)
    ap.add_argument("models", nargs="+", help="name=path/to/weights.pt")
    a = ap.parse_args()

    from doclayout_yolo import YOLOv10

    rows = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        model = YOLOv10(path)
        r = model.val(data=str(DATA), split=a.split, imgsz=1024, batch=4, device=a.device, plots=False,
                      verbose=False, project=str(ROOT / "work" / "detector_runs" / "eval"),
                      name=f"{name}_{a.split}", exist_ok=True)
        per = {model.names[c]: {"ap50": float(x), "ap": float(y)}
               for c, x, y in zip(r.box.ap_class_index, r.box.ap50, r.box.ap)}
        task = [per[c] for c in TASK_CLASSES if c in per]
        rows[name] = {
            "per_class": per,
            "task4": {"map50": float(np.mean([t["ap50"] for t in task])), "map": float(np.mean([t["ap"] for t in task]))},
            "all_present": {"map50": float(r.box.map50), "map": float(r.box.map)},
        }

    print(f"\nsplit={a.split}")
    print(f"{'model':22s} {'task4 mAP50':>12s} {'task4 50-95':>12s} {'all mAP50':>10s} {'all 50-95':>10s}   per-class mAP50 / 50-95")
    for name, r in rows.items():
        pc = "  ".join(f"{c}: {v['ap50']:.3f}/{v['ap']:.3f}" for c, v in r["per_class"].items())
        print(f"{name:22s} {r['task4']['map50']:12.3f} {r['task4']['map']:12.3f} "
              f"{r['all_present']['map50']:10.3f} {r['all_present']['map']:10.3f}   {pc}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"split": a.split, "models": rows}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
