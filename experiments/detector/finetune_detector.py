"""Fine-tune the pre-trained layout detector on split (train -> early stopping on val).

Hyper-parameters are taken unchanged from the original run (work/args_finetune.yaml);
only paths and the device differ. The test split is never read here.

Usage: python experiments/detector/finetune_detector.py [--device mps] [--prepare-only]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

if not hasattr(np, "trapz"):  # doclayout_yolo 0.0.4 predates numpy 2.x
    np.trapz = np.trapezoid

ROOT = Path(__file__).resolve().parents[2]
# Training MUST use the vendored fork (v0.0.2, detection head reg_max=16), the one the checkpoints
# were trained with. The pip package doclayout_yolo==0.0.4 builds the head with reg_max=1, so the
# trainer silently drops the pretrained head weights and DFL loss (mAP collapses to ~0.01).
sys.path.insert(0, str(ROOT / "perestruct" / "DocLayout"))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # torch>=2.6 checkpoint loading
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
SRC = ROOT / "work" / "yolo_prep" / "data_perfect" / "yolo"
DST = ROOT / "work" / "yolo_prep" / "finetune"
PRETRAINED = (ROOT / "work" / "train_1" / "yolov10pretrain_datasets" / "train_1"
              / "dataset_epoch30_imgsz1024_bs32_pretrain_unknown" / "weights" / "best.pt")
ORIG_ARGS = ROOT / "work" / "args_finetune.yaml"
SPLIT = ROOT / "perestruct_benchmark" / "split.json"
KEEP = ["epochs", "patience", "batch", "imgsz", "optimizer", "seed", "deterministic", "rect", "cos_lr",
        "close_mosaic", "amp", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum",
        "warmup_bias_lr", "box", "cls", "dfl", "label_smoothing", "nbs", "hsv_h", "hsv_s", "hsv_v", "degrees",
        "translate", "scale", "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup", "copy_paste",
        "auto_augment", "erasing", "crop_fraction", "iou", "max_det", "pretrained", "save_period"]


def prepare():
    split = json.loads(SPLIT.read_text())
    for part in ("train", "val", "test"):
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            d = DST / part / kind
            d.mkdir(parents=True, exist_ok=True)
            for old in d.iterdir():
                if old.is_symlink() or old.suffix == ".cache":
                    old.unlink()
            for name in split[part]:
                stem = Path(name).stem
                os.symlink(SRC / kind / f"{stem}{ext}", d / f"{stem}{ext}")
    names = yaml.safe_load((SRC / "dataset.yaml").read_text())["names"]
    cfg = {"path": str(DST), "train": "train/images", "val": "val/images", "test": "test/images",
           "nc": len(names), "names": names}
    (DST / "dataset.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return DST / "dataset.yaml"


def patch_assigner_for_mps():
    """Run the task-aligned label assigner on CPU.

    On MPS the assigner's advanced indexing intermittently raises
    `AcceleratorError: index ... is out of bounds` (seen at epoch 3 with torch 2.10). The assigner is
    not differentiated through (it runs under no_grad), so computing it on CPU changes neither the
    loss definition nor the gradients; the network forward/backward stays on MPS.
    """
    import torch
    from doclayout_yolo.utils.tal import TaskAlignedAssigner

    original = TaskAlignedAssigner.forward

    def forward_on_cpu(self, *tensors):
        device = tensors[0].device
        if device.type != "mps":
            return original(self, *tensors)
        out = original(self, *[t.detach().cpu() if torch.is_tensor(t) else t for t in tensors])
        return tuple(o.to(device) if torch.is_tensor(o) else o for o in out)

    TaskAlignedAssigner.forward = forward_on_cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()
    data = prepare()
    print({p: len(list((DST / p / "images").iterdir())) for p in ("train", "val", "test")})
    if a.prepare_only:
        return
    orig = yaml.safe_load(ORIG_ARGS.read_text())
    args = {k: orig[k] for k in KEEP}
    from doclayout_yolo import YOLOv10
    if a.device == "mps":
        patch_assigner_for_mps()
    model = YOLOv10(str(PRETRAINED))
    assert model.model.model[-1].reg_max == 16
    run = ROOT / "work" / "detector_runs" / "seed0"
    try:
        model.train(data=str(data), device=a.device, workers=4, val=True, plots=False,
                    project=str(run.parent), name=run.name, exist_ok=True, **args)
    except AttributeError as e:
        # The fork's patched loader crashes in the trainer's *final* re-validation of best.pt
        # ('Conv' object has no attribute 'bn'); weights and results.csv are already written.
        if "bn" not in str(e) or not (run / "weights" / "best.pt").exists():
            raise
        print(f"[finetune] training finished; skipped the fork's final re-validation ({e})")


if __name__ == "__main__":
    main()
