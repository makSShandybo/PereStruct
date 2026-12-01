"""Build the self-contained package for OCR fine-tuning on a GPU server: work/ocr_ft/package/
(scripts, page images, data/{train,valid,test}.jsonl with block boxes and reference text) and the archive
work/server_packages/perestruct_ocr_ft.tar. Training rows cover all 87 training pages of benchmark
(70 public + 17 unreleased; each row carries a "public" flag), so the archive must stay private.

Usage: python experiments/ocr/server/build_package.py
"""
import json
import re
import shutil
import tarfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = ROOT / "work" / "ocr_ft" / "package"


def strict(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def rows(names, pages):
    out = []
    (P / "images").mkdir(parents=True, exist_ok=True)
    for n in sorted(names, key=lambda s: int(s.split(".")[0])):
        shutil.copy(ROOT / "perestruct_benchmark/images" / n, P / "images" / n)
        for b in pages[n]["labels"]:
            t = strict(b.get("text_clean"))
            if b["box_type"] in ("plain text", "title") and t:
                c = b["box_coord"]
                out.append({"image": f"images/{n}", "box": [c["x1"], c["y1"], c["x2"], c["y2"]], "text": t,
                            "page": n, "block": b["index"], "type": b["box_type"], "public": pages[n]["public"]})
    return out


def main():
    shutil.rmtree(P, ignore_errors=True)
    (P / "data").mkdir(parents=True)
    for f in ("common.py", "train_lora.py", "infer.py", "merge_lora.py", "requirements.txt", "README.md"):
        shutil.copy(HERE / f, P / f)
    sp = json.load(open(ROOT / "perestruct_benchmark/split.json"))
    pages = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
    for k, s in (("train", "train"), ("valid", "val"), ("test", "test")):
        r = rows(sp[s], pages)
        (P / "data" / f"{k}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in r) + "\n", encoding="utf-8")
        print(f"{k}: {len(r)} blocks, {len({x['page'] for x in r})} pages, {sum(len(x['text']) for x in r)} characters")
    tar = ROOT / "work" / "server_packages" / "perestruct_ocr_ft.tar"
    with tarfile.open(tar, "w") as t:
        t.add(P, arcname="perestruct_ocr_ft")
    print(tar.name, f"{tar.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
