"""Pair classifiers on benchmark / split (text↔text and title-aware), with and without the
detector continuity embedding.

Reproduces the feature set and hyper-parameters of perestruct_classifier_train (TF-IDF char_wb 2-4,
15k features, 8 box coordinates, 20 geometric descriptors, 576-d embedding, 2 type flags for the
title-aware model; XGBoost hist) with these documented differences:
  * the split and the audited reference (text and article membership) of the benchmark;
  * blocks without an article ("?") no longer form a pseudo-article of positives; orphan titles
    are used as negatives, as the original code intended;
  * when a page has fewer cross-article pairs than positives, all of them are used (no cross-page
    negatives, whose "visual embedding" was a crop of an unrelated page region);
  * features are stored sparse and the booster is trained with missing=0 (the dense float16 matrix
    of the original does not fit in memory here); the same convention is used at inference.

Usage:
  python experiments/assembly/classifier.py pairs                 # sample pairs, list embeddings still needed
  python experiments/assembly/classifier.py train --emb work/emb
"""
import argparse
import json
import pickle
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import os
OWN = os.environ.get("PERESTRUCT_OWN") == "1"   # train / evaluate on the pipeline's own blocks (see own_blocks.py)
DATASET = ROOT / "work/own/dataset_own.json" if OWN else ROOT / "perestruct_benchmark/dataset.json"
OUT = ROOT / "work" / ("clf_own" if OWN else "clf")
TEXT_TYPES = ("plain text", "title")
VEC_CFG = dict(analyzer="char_wb", ngram_range=(2, 4), max_features=15000, min_df=3, max_df=0.85)
XGB = {
    "text": dict(n_estimators=300, max_depth=12, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                 colsample_bylevel=0.8, tree_method="hist", objective="binary:logistic", eval_metric="auc",
                 n_jobs=-1, random_state=42),
    "title": dict(n_estimators=400, max_depth=10, learning_rate=0.02, subsample=0.8, colsample_bytree=0.8,
                  colsample_bylevel=0.8, min_child_weight=2, tree_method="hist", objective="binary:logistic",
                  eval_metric="auc", n_jobs=-1, random_state=42),
}


SEP_FILE = ROOT / "work" / ("sep_own" if OWN else "sep") / "lines.json"
SEP = None  # {page: {"h": [...], "v": [...]}} when separator-rule features are switched on


def _sep_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("separators", ROOT / "perestruct" / "separators.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def use_sep():
    global SEP, sep_features
    SEP = json.loads(SEP_FILE.read_text())
    sep_features = _sep_module().pair_features


def cmd_lines(_):
    """Detect separator rules on every page (boxes of all layout blocks are erased first) and cache them."""
    import cv2
    m = _sep_module()
    pages, _part = load_pages()
    out = {}
    for name, p in sorted(pages.items(), key=lambda kv: int(kv[0].split(".")[0])):
        f = ROOT / "perestruct_benchmark" / "images" / name
        boxes = [tuple(b["box_coord"][k] for k in ("x1", "y1", "x2", "y2")) for b in p["labels"]]
        out[name] = m.detect_lines(cv2.imread(str(f)), boxes)
    SEP_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEP_FILE.write_text(json.dumps(out))
    print("pages", len(out), "rules per page: h %.1f  v %.1f" % (np.mean([len(v["h"]) for v in out.values()]), np.mean([len(v["v"]) for v in out.values()])))


def load_pages():
    """All 110 pages of benchmark (93 public + 17 unreleased training pages) and their split."""
    split = json.loads((ROOT / "perestruct_benchmark/split.json").read_text())
    part = {n: p for p in ("train", "val", "test") for n in split[p]}
    pages = {p["img_path"]: p for p in json.load(open(DATASET))["pages"]}
    return pages, {n: part[n] for n in pages}


def page_blocks(page):
    return [b for b in page["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()]


def sample_pairs(page, page_idx, kind):
    """Ordered (i, j, label) samples for one page; kind = 'text' or 'title'."""
    blocks = page_blocks(page)
    typ = {b["index"]: b["box_type"] for b in blocks}
    art = {b["index"]: str(b["article"]) for b in blocks}
    wanted = (lambda i, j: typ[i] == typ[j] == "plain text") if kind == "text" else \
             (lambda i, j: "title" in (typ[i], typ[j]))
    groups = {}
    for i in sorted(typ):
        if art[i] != "?":
            groups.setdefault(art[i], []).append(i)
    pos, neg = [], []
    for g in groups.values():
        for i, j in combinations(g, 2):
            if wanted(i, j):
                pos += [(i, j, 1), (j, i, 1)]
    keys = list(groups)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            for i in groups[keys[a]]:
                for j in groups[keys[b]]:
                    if wanted(i, j):
                        neg += [(i, j, 0), (j, i, 0)]
    random.seed(42 + page_idx)
    if kind == "title":
        in_article = [i for i in sorted(typ) if art[i] != "?"]
        for t in [i for i in sorted(typ) if art[i] == "?" and typ[i] == "title"]:
            for o in random.sample(in_article, min(5, len(in_article))):
                neg.append((t, o, 0))
    if not pos:
        return []
    if len(neg) > len(pos):
        neg = random.sample(neg, len(pos))
    return pos + neg


def cmd_pairs(_):
    pages, part = load_pages()
    names = sorted(pages, key=lambda s: int(s.split(".")[0]))
    out = {"text": {}, "title": {}}
    need = {}
    for k, name in enumerate(names):
        for kind in out:
            s = sample_pairs(pages[name], k, kind)
            out[kind][name] = s
            need.setdefault(name, set()).update((min(i, j), max(i, j)) for i, j, _ in s)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(OUT / "pairs.pkl", "wb"))
    json.dump({n: sorted(v) for n, v in need.items()}, open(OUT / "needed_pairs.json", "w"))
    for kind in out:
        for sp_ in ("train", "val", "test"):
            rows = [x for n, s in out[kind].items() if part[n] == sp_ for x in s]
            print(f"{kind:5s} {sp_:5s} samples {len(rows):7d} pos {sum(l for *_, l in rows):7d}")
    print("unordered pairs needing an embedding:", {sp_: sum(len(v) for n, v in need.items() if part[n] == sp_) for sp_ in ("train", "val", "test")})


class EmbCache:
    def __init__(self, folder):
        self.folder, self.pages = Path(folder), {}

    def get(self, name, i, j):
        if name not in self.pages:
            z = np.load(self.folder / (Path(name).stem + ".npz"))
            self.pages[name] = ({(int(a), int(b)): r for r, (a, b) in enumerate(z["pairs"])}, z["emb"])
        idx, emb = self.pages[name]
        return emb[idx[(min(i, j), max(i, j))]]


def geo(c1, c2):
    from perestruct.features import geo_features
    return geo_features(c1, c2).astype(np.float32)


def build(samples_by_page, pages, tfidf, row_of, emb, kind, visual):
    i1, i2, dense, y = [], [], [], []
    for name, samples in samples_by_page.items():
        blocks = {b["index"]: b for b in page_blocks(pages[name])}
        for i, j, label in samples:
            c1 = tuple(blocks[i]["box_coord"][k] for k in ("x1", "y1", "x2", "y2"))
            c2 = tuple(blocks[j]["box_coord"][k] for k in ("x1", "y1", "x2", "y2"))
            parts = [np.array(c1 + c2, dtype=np.float32), geo(c1, c2)]
            if SEP is not None:
                parts.append(sep_features(c1, c2, SEP[name]))
            if kind == "title":
                parts.append(np.array([blocks[i]["box_type"] == "title", blocks[j]["box_type"] == "title"], dtype=np.float32))
            parts.append(emb.get(name, i, j).astype(np.float32) if visual else np.zeros(576, dtype=np.float32))
            dense.append(np.concatenate(parts))
            i1.append(row_of[(name, i)])
            i2.append(row_of[(name, j)])
            y.append(label)
    X = sp.hstack([tfidf[i1], tfidf[i2], sp.csr_matrix(np.vstack(dense))], format="csr", dtype=np.float32)
    return X, np.array(y)


def memory_guard(limit_gb, swap_gb=6.0):
    """Abort the process if it outgrows the machine: resident memory above `limit_gb`, or system swap
    grown by more than `swap_gb` since start. Prints the peak at exit."""
    import atexit
    import os
    import threading
    import time
    import psutil
    proc, swap0, peak = psutil.Process(), psutil.swap_memory().used, [0.0]

    def watch():
        while True:
            rss = proc.memory_info().rss / 1e9
            peak[0] = max(peak[0], rss)
            grown = (psutil.swap_memory().used - swap0) / 1e9
            if rss > limit_gb or grown > swap_gb:
                print(f"MEMORY GUARD: rss {rss:.1f} GB, swap +{grown:.1f} GB - aborting", flush=True)
                os._exit(3)
            time.sleep(2)
    threading.Thread(target=watch, daemon=True).start()
    atexit.register(lambda: print(f"peak resident memory {peak[0]:.1f} GB", flush=True))


def cmd_train(a):
    memory_guard(a.mem_limit_gb)
    import xgboost as xgb
    from perestruct.features import preprocess_text
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    if a.sep:
        use_sep()
    pages, part = load_pages()
    pairs = pickle.load(open(OUT / "pairs.pkl", "rb"))
    emb = EmbCache(a.emb)
    cache = OUT / "preprocessed_texts.pkl"
    if cache.exists():
        texts = pickle.load(open(cache, "rb"))
    else:
        texts = {(n, b["index"]): preprocess_text(b["text_clean"]) for n, p in pages.items() for b in page_blocks(p)}
        pickle.dump(texts, open(cache, "wb"))
    keys = sorted(texts)
    row_of = {k: r for r, k in enumerate(keys)}
    report = {}
    # memory/speed knobs; left unset they reproduce the published hyper-parameters exactly
    extra = {k: v for k, v in (("max_bin", a.max_bin), ("max_cached_hist_node", a.max_cached_hist_node),
                               ("device", a.device), ("n_jobs", a.n_jobs), ("n_estimators", a.smoke_trees)) if v is not None}
    for kind in a.kinds:
        by = {s: {n: v for n, v in pairs[kind].items() if part[n] == s and v} for s in ("train", "val", "test")}
        # as in the original: the vectoriser is fitted on the texts of the training pairs
        fit_texts = [texts[(n, x)] for n, v in by["train"].items() for i, j, _ in v for x in (i, j)]
        vec = TfidfVectorizer(**VEC_CFG).fit(fit_texts)
        tfidf = vec.transform([texts[k] for k in keys]).tocsr().astype(np.float32)
        for visual in [v for v in (True, False) if ("visual" if v else "novisual") in a.variants]:
            tag = f"{kind}_{'visual' if visual else 'novisual'}{'_sep' if a.sep else ''}"
            Xtr, ytr = build(by["train"], pages, tfidf, row_of, emb, kind, visual)
            Xva, yva = build(by["val"], pages, tfidf, row_of, emb, kind, visual)
            Xte, yte = build(by["test"], pages, tfidf, row_of, emb, kind, visual)
            model = xgb.XGBClassifier(**{**XGB[kind], **extra}, missing=0.0, scale_pos_weight=(ytr == 0).sum() / max((ytr == 1).sum(), 1))
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            res = {}
            for sname, X, y in (("val", Xva, yva), ("test", Xte, yte)):
                p = model.predict_proba(X)[:, 1]
                res[sname] = {"n": int(len(y)), "pos": int(y.sum()), "auc": float(roc_auc_score(y, p)),
                              "acc": float(accuracy_score(y, p >= 0.5)), "f1": float(f1_score(y, p >= 0.5))}
            res["train_n"] = int(len(ytr))
            report[tag] = res
            print(tag, json.dumps(res), flush=True)
            if a.smoke_trees:
                continue  # memory/time probe only: nothing is saved
            pickle.dump(model, open(OUT / f"{tag}_model.pkl", "wb"))
            pickle.dump(vec, open(OUT / f"{kind}_vectorizer.pkl", "wb"))
            mf = OUT / "metrics.json"
            allm = json.load(open(mf)) if mf.exists() else {}
            allm.update(report)
            json.dump(allm, open(mf, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pairs")
    t = sub.add_parser("train")
    t.add_argument("--emb", default=str(ROOT / "work" / "emb"))
    t.add_argument("--variants", nargs="+", default=["visual", "novisual"])
    t.add_argument("--max-bin", type=int, help="histogram bins (xgboost default 256); lower = less memory, slightly different model")
    t.add_argument("--max-cached-hist-node", type=int, help="cap on cached node histograms (xgboost default 65536); lower = less memory, same model")
    t.add_argument("--device", help="cuda to train on a GPU")
    t.add_argument("--n-jobs", type=int)
    t.add_argument("--mem-limit-gb", type=float, default=22.0, help="abort above this resident memory")
    t.add_argument("--smoke-trees", type=int, help="train only N trees and save nothing (memory/time probe)")
    t.add_argument("--kinds", nargs="+", default=["text", "title"])
    t.add_argument("--sep", action="store_true", help="add separator-rule features (models are saved as *_sep)")
    sub.add_parser("lines")
    a = ap.parse_args()
    {"pairs": cmd_pairs, "train": cmd_train, "lines": cmd_lines}[a.cmd](a)
