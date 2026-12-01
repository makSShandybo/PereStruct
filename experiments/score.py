"""Scores of every system in results/ on the validation or test pages.

    python experiments/score.py test [system ...]

results/<system>/<page>.md holds the predicted articles of a page, separated by a line "=====".
Article BLEU: every reference article against the most similar predicted article. Strict article BLEU: one-to-one
matching, divided by the larger of the numbers of reference and predicted articles. Intervals: bootstrap over pages
(10,000 resamples, seed 0, 95 %). A page without a file counts as an empty answer."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "system"))
sys.path.insert(0, str(ROOT))
from evaluate import gold_articles_md, md_scores, md_scores_1to1


def load(system, name):
    f = ROOT / "results" / system / (Path(name).stem + ".md")
    if not f.exists():
        return []
    return [x.strip() for x in re.split(r"(?m)^=====[ \t]*$", f.read_text(encoding="utf-8")) if x.strip()]


def score(split, systems=None):
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
    pages = json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[split]
    idx = np.random.default_rng(0).integers(0, len(pages), size=(10000, len(pages)))
    out = {}
    for s in systems or sorted(d.name for d in (ROOT / "results").iterdir() if d.is_dir()):
        if not any((ROOT / "results" / s / (Path(n).stem + ".md")).exists() for n in pages):
            continue
        rows = []
        for n in pages:
            ref, hyp = gold_articles_md(gold[n]), load(s, n)
            rows.append({**md_scores(ref, hyp)[0], **md_scores_1to1(ref, hyp)})
        m = {k: np.array([r[k] for r in rows], float) for k in ("bleu", "bleu_sym", "art_ok90", "page_bleu", "page_recall")}
        out[s] = {k: (float(v.mean()), float(np.percentile(v[idx].mean(1), 2.5)), float(np.percentile(v[idx].mean(1), 97.5))) for k, v in m.items()}
        out[s]["n_pred"] = int(sum(r["n_pred"] for r in rows)); out[s]["n_gold"] = int(sum(r["n_gold"] for r in rows))
    return out


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    res = score(split, sys.argv[2:] or None)
    print(f"{split}: article BLEU [95 %] | strict article BLEU [95 %] | reconstructed | page BLEU | word recall | articles pred / gold")
    for s, o in sorted(res.items(), key=lambda x: -x[1]["bleu"][0]):
        print(f"{s:18s} {o['bleu'][0]:.3f} [{o['bleu'][1]:.3f}, {o['bleu'][2]:.3f}]   {o['bleu_sym'][0]:.3f} [{o['bleu_sym'][1]:.3f}, {o['bleu_sym'][2]:.3f}]   "
              f"{100 * o['art_ok90'][0]:5.1f} %   {o['page_bleu'][0]:.3f}   {100 * o['page_recall'][0]:5.1f} %   {o['n_pred']} / {o['n_gold']}")
