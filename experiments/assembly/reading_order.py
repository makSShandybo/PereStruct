"""Reading order of blocks inside an article (benchmark: `articles[id]` lists blocks in reading order).

  baseline   the geometric rule (column bands left to right, top to bottom; headlines printed above the
             first text block go first) against the gold order
  train      pairwise "i is read before j" XGBoost on pairs of blocks of the same gold article
  eval       order by the trained model: blocks sorted by the number of pairwise "wins"

Metrics, over articles with at least two blocks: share of articles ordered exactly, mean Kendall tau,
and successor accuracy (share of blocks whose predicted next block is the gold next block).

  python experiments/assembly/reading_order.py baseline
  python experiments/assembly/reading_order.py train [--novisual] [--sep]
  python experiments/assembly/reading_order.py eval  [--novisual] [--sep] [--pred work/perestruct/test/04_articles.json]
"""
import argparse
import json
import pickle
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import classifier as C

OUT = C.ROOT / "work" / "order"
END_PUNCT = ".!?…»\")"


def coords(b):
    return tuple(b["box_coord"][k] for k in ("x1", "y1", "x2", "y2"))


def rule_order(blocks, x_tol=0.15):
    """Column bands by the left edge, top to bottom; then titles printed above the first text block first."""
    cols = defaultdict(list)
    for b in blocks:
        cols[round(b["box_coord"]["x1"] / x_tol)].append(b)
    o = [b for k in sorted(cols) for b in sorted(cols[k], key=lambda b: b["box_coord"]["y1"])]
    texts = [b for b in o if b["box_type"] == "plain text"]
    if texts:
        top = min(b["box_coord"]["y1"] for b in texts)
        head = sorted((b for b in o if b["box_type"] == "title" and b["box_coord"]["y2"] <= top + 0.005),
                      key=lambda b: (b["box_coord"]["y1"], b["box_coord"]["x1"]))
        o = head + [b for b in o if b not in head]
    return [b["index"] for b in o]


def kendall(gold, pred):
    pos = {b: k for k, b in enumerate(pred)}
    pairs = list(combinations(gold, 2))
    conc = sum(pos[a] < pos[b] for a, b in pairs)
    return 2 * conc / len(pairs) - 1


def score(items):
    """items: (gold order, predicted order of the same blocks)."""
    ex = tau = succ = nsucc = 0
    for g, p in items:
        ex += g == p
        tau += kendall(g, p)
        nxt = dict(zip(p, p[1:]))
        succ += sum(nxt.get(a) == b for a, b in zip(g, g[1:]))
        nsucc += len(g) - 1
    n = max(len(items), 1)
    return {"articles": len(items), "exact": ex / n, "kendall_tau": tau / n, "successor_acc": succ / max(nsucc, 1)}


def gold_articles(page):
    lab = {b["index"]: b for b in C.page_blocks(page)}
    for aid, idx in page["articles"].items():
        idx = [i for i in idx if i in lab]
        if len(idx) >= 2:
            yield aid, idx, lab


def show(name, r):
    print(f"{name:28s} articles {r['articles']:4d}  exact {r['exact']*100:5.1f}%  tau {r['kendall_tau']:.3f}  successor {r['successor_acc']*100:5.1f}%")


def cmd_baseline(_):
    pages, part = C.load_pages()
    res = {}
    for sp_ in ("train", "val", "test"):
        items = [(idx, rule_order([lab[i] for i in idx])) for n, p in pages.items() if part[n] == sp_ for _, idx, lab in gold_articles(p)]
        res[sp_] = score(items)
        show(f"rule / {sp_}", res[sp_])
        big = [(g, p) for g, p in items if len(g) >= 5]
        show(f"rule / {sp_}, 5+ blocks", score(big))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baseline.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- pairwise model
def text_cues(a, b):
    """Continuity of the text across the block boundary a -> b (raw reference/OCR text, not lemmatised)."""
    ta, tb = (a.get("text_clean") or "").strip(), (b.get("text_clean") or "").strip()
    la, fb = ta[-1:] or " ", tb[:1] or " "
    return np.array([la == "-", la in END_PUNCT, la.isalpha(), la in ",;:", fb.islower(), fb.isupper(), fb.isdigit(),
                     fb in "—-«\"", a["box_type"] == "title", b["box_type"] == "title",
                     len(ta) / 1000.0, len(tb) / 1000.0], dtype=np.float32)


def features(page, name, pairs, lab, tfidf, row_of, emb, visual):
    """One row per ordered pair (i, j): is i read before j?"""
    i1, i2, dense = [], [], []
    for i, j in pairs:
        c1, c2 = coords(lab[i]), coords(lab[j])
        parts = [np.array(c1 + c2, dtype=np.float32), C.geo(c1, c2), text_cues(lab[i], lab[j]), text_cues(lab[j], lab[i])]
        if C.SEP is not None:
            parts.append(C.sep_features(c1, c2, C.SEP[name]))
        parts.append(emb.get(name, i, j).astype(np.float32) if visual else np.zeros(576, dtype=np.float32))
        dense.append(np.concatenate(parts))
        i1.append(row_of[(name, i)])
        i2.append(row_of[(name, j)])
    return sp.hstack([tfidf[i1], tfidf[i2], sp.csr_matrix(np.vstack(dense))], format="csr", dtype=np.float32)


def tag(a):
    return ("novisual" if a.novisual else "visual") + ("_sep" if a.sep else "")


def setup(a):
    from perestruct.features import preprocess_text
    if a.sep:
        C.use_sep()
    pages, part = C.load_pages()
    cache = C.OUT / "preprocessed_texts.pkl"
    texts = pickle.load(open(cache, "rb")) if cache.exists() else \
        {(n, b["index"]): preprocess_text(b["text_clean"]) for n, p in pages.items() for b in C.page_blocks(p)}
    keys = sorted(texts)
    return pages, part, texts, keys, {k: r for r, k in enumerate(keys)}


def cmd_train(a):
    import xgboost as xgb
    from sklearn.feature_extraction.text import TfidfVectorizer
    C.memory_guard(a.mem_limit_gb)
    pages, part, texts, keys, row_of = setup(a)
    emb = C.EmbCache(a.emb)
    samples = {s: [] for s in ("train", "val")}   # (page, i, j, label)
    for n, p in pages.items():
        if part[n] not in samples:
            continue
        for _, idx, lab in gold_articles(p):
            for x, y in combinations(range(len(idx)), 2):       # idx[x] is read before idx[y]
                samples[part[n]] += [(n, idx[x], idx[y], 1), (n, idx[y], idx[x], 0)]
    vec = TfidfVectorizer(**C.VEC_CFG).fit([texts[(n, k)] for n, i, j, _ in samples["train"] for k in (i, j)])
    tfidf = vec.transform([texts[k] for k in keys]).tocsr().astype(np.float32)

    def build(rows):
        by = defaultdict(list)
        for n, i, j, l in rows:
            by[n].append((i, j, l))
        X, y = [], []
        for n, v in by.items():
            lab = {b["index"]: b for b in C.page_blocks(pages[n])}
            X.append(features(pages[n], n, [(i, j) for i, j, _ in v], lab, tfidf, row_of, emb, not a.novisual))
            y += [l for *_, l in v]
        return sp.vstack(X, format="csr"), np.array(y)
    Xtr, ytr = build(samples["train"])
    Xva, yva = build(samples["val"])
    print(f"order pairs: train {len(ytr)}, val {len(yva)}", flush=True)
    model = xgb.XGBClassifier(n_estimators=a.trees, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                              tree_method="hist", objective="binary:logistic", eval_metric="auc", n_jobs=a.n_jobs,
                              random_state=42, missing=0.0, max_cached_hist_node=64)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    acc = float(((model.predict_proba(Xva)[:, 1] >= 0.5) == yva).mean())
    print(f"order_{tag(a)}: val pair accuracy {acc:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump({"model": model, "vec": vec}, open(OUT / f"order_{tag(a)}.pkl", "wb"))


def model_order(model, X, idx, pairs):
    """Sort by the number of pairwise wins; P(i before j) is averaged with 1 - P(j before i)."""
    p = model.predict_proba(X)[:, 1]
    P = {pr: v for pr, v in zip(pairs, p)}
    wins = {i: 0.0 for i in idx}
    for i, j in combinations(idx, 2):
        s = 0.5 * (P[(i, j)] + 1.0 - P[(j, i)])
        wins[i] += s
        wins[j] += 1.0 - s
    return sorted(idx, key=lambda i: -wins[i])


def cmd_eval(a):
    C.memory_guard(a.mem_limit_gb)
    pages, part, texts, keys, row_of = setup(a)
    m = pickle.load(open(OUT / f"order_{tag(a)}.pkl", "rb"))
    emb = C.EmbCache(a.emb)
    tfidf = m["vec"].transform([texts[k] for k in keys]).tocsr().astype(np.float32)
    report = {}
    for sp_ in a.splits:
        items, rule = [], []
        for n, p in pages.items():
            if part[n] != sp_:
                continue
            for _, idx, lab in gold_articles(p):
                pairs = [(i, j) for i in idx for j in idx if i != j]
                X = features(p, n, pairs, lab, tfidf, row_of, emb, not a.novisual)
                items.append((idx, model_order(m["model"], X, sorted(idx), pairs)))
                rule.append((idx, rule_order([lab[i] for i in idx])))
        report[sp_] = {"model": score(items), "rule": score(rule)}
        show(f"model {tag(a)} / {sp_}", report[sp_]["model"])
        show(f"rule / {sp_}", report[sp_]["rule"])
        big = [k for k, (g, _) in enumerate(items) if len(g) >= 5]
        show(f"model / {sp_}, 5+ blocks", score([items[k] for k in big]))
        show(f"rule  / {sp_}, 5+ blocks", score([rule[k] for k in big]))
    (OUT / f"eval_{tag(a)}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baseline")
    for n in ("train", "eval"):
        s = sub.add_parser(n)
        s.add_argument("--novisual", action="store_true")
        s.add_argument("--sep", action="store_true")
        s.add_argument("--emb", default=str(C.ROOT / "work" / "emb_full"))
        s.add_argument("--mem-limit-gb", type=float, default=22.0)
        s.add_argument("--n-jobs", type=int, default=10)
        s.add_argument("--trees", type=int, default=300)
        s.add_argument("--splits", nargs="+", default=["val"])
    a = ap.parse_args()
    {"baseline": cmd_baseline, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)
