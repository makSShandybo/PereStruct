"""Cache the detector 'continuity embedding' for every pair of text blocks of benchmark pages.

Same definition as perestruct/assemble.py::PairEmbedder (union crop of the
two boxes + 5 px, resized to 1024x1024, global-average-pooled output of layer 22, 576-d), but batched,
on MPS/CUDA, and written to disk so that classifier training and ablations never recompute it.
The embedding depends only on the image, the two boxes and the detector weights.

Output: <out>/<page stem>.npz with `pairs` (n,2 block indices, i<j) and `emb` (n,576 float16).
Usage: python experiments/assembly/embed_pairs.py --weights W.pt --out work/emb [--pages test val train]
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TEXT_TYPES = ("plain text", "title")


def load_pages():
    """Block geometry of all 110 pages of benchmark."""
    import os
    f = ROOT / "work/own/dataset_own.json" if os.environ.get("PERESTRUCT_OWN") == "1" else ROOT / "perestruct_benchmark/dataset.json"
    return {p["img_path"]: p for p in json.load(open(f))["pages"]}


def image_path(name):
    return ROOT / "perestruct_benchmark" / "images" / name


def union_crop(img, c1, c2, pad=5):
    h, w = img.shape[:2]
    b1 = [int(c1["x1"] * w), int(c1["y1"] * h), int(c1["x2"] * w), int(c1["y2"] * h)]
    b2 = [int(c2["x1"] * w), int(c2["y1"] * h), int(c2["x2"] * w), int(c2["y2"] * h)]
    x0, y0 = max(0, min(b1[0], b2[0])), max(0, min(b1[1], b2[1]))
    x1, y1 = min(w, max(b1[2], b2[2])), min(h, max(b1[3], b2[3]))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    return img[y0:y1, x0:x1]


class Embedder:
    def __init__(self, weights, device, imgsz=1024):
        from doclayout_yolo.nn.tasks import attempt_load_one_weight
        self.net, _ = attempt_load_one_weight(str(weights))
        self.net.to(device).eval()
        self.device, self.imgsz = device, imgsz

    @torch.no_grad()
    def __call__(self, rois):
        out = np.zeros((len(rois), 576), dtype=np.float32)
        ok = [k for k, r in enumerate(rois) if r.size and r.shape[0] >= 10 and r.shape[1] >= 10]
        if ok:
            x = np.stack([cv2.resize(rois[k], (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)[..., ::-1]
                          .transpose(2, 0, 1) for k in ok])
            x = torch.from_numpy(np.ascontiguousarray(x)).to(self.device).float() / 255.0
            e = torch.stack(self.net(x, augment=False, visualize=False, embed=[22]))
            out[ok] = e.float().cpu().numpy()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pages", nargs="+", default=["test", "val", "train"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--needed", help="JSON {page: [[i, j], ...]}: embed only these pairs")
    ap.add_argument("--all-pairs-for", nargs="*", default=["test"], help="splits embedded in full even with --needed")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "perestruct_benchmark/split.json").read_text())
    names = [n for part in a.pages for n in (split[part] if part in split else [part])]
    needed = json.load(open(a.needed)) if a.needed else {}
    full = {n for part in a.all_pairs_for for n in split.get(part, [])}
    pages = load_pages()
    emb = Embedder(a.weights, a.device)
    for k, name in enumerate(names):
        f = out / (Path(name).stem + ".npz")
        if f.exists():
            continue
        page = pages[name]
        blocks = {b["index"]: b["box_coord"] for b in page["labels"] if b["box_type"] in TEXT_TYPES}
        pairs = list(combinations(sorted(blocks), 2))
        if needed and name not in full:
            pairs = [tuple(x) for x in needed.get(name, [])]
        img = cv2.imread(str(image_path(name)))
        t = time.time()
        E = np.zeros((len(pairs), 576), dtype=np.float16)
        for s in range(0, len(pairs), a.batch):
            chunk = pairs[s:s + a.batch]
            E[s:s + len(chunk)] = emb([union_crop(img, blocks[i], blocks[j]) for i, j in chunk])
        tmp = out / (Path(name).stem + ".tmp.npz")
        np.savez_compressed(tmp, pairs=np.array(pairs, dtype=np.int32), emb=E)
        tmp.rename(f)
        print(f"[{k + 1}/{len(names)}] {name}: {len(pairs)} pairs in {time.time() - t:.0f}s ({len(pairs) / (time.time() - t):.1f}/s)", flush=True)


if __name__ == "__main__":
    main()
