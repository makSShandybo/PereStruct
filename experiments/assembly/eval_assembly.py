"""Article assembly on gold boxes and gold text (benchmark): pairwise classifiers + average-linkage
clustering, exactly as perestruct/assemble.py (one prediction per unordered pair, the block that
comes first in the page's label list is the first argument; distance = 1 - p; cut at 1 - theta).

All text blocks of a page are clustered, as in the pipeline. Scores are computed on the blocks that
belong to a gold article; blocks without an article (masthead, imprint) are ignored when scoring.

Metrics per page, macro-averaged over pages: ARI, B-cubed P/R/F1, pairwise P/R/F1; pooled over pages:
exact-match article P/R/F1 (a predicted article counts if its block set equals a gold article).

Usage: python experiments/assembly/eval_assembly.py --variant novisual [--splits val test] [--thetas 0.5]
"""
import argparse
import json
import pickle
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from classifier import OUT, EmbCache, build, load_pages, page_blocks

ROOT = Path(__file__).resolve().parents[2]


def page_probs(name, page, models, vecs, emb, visual, texts):
    """Symmetric matrix of link probabilities for the text blocks of one page."""
    blocks = page_blocks(page)
    idx = [b["index"] for b in blocks]
    typ = {b["index"]: b["box_type"] for b in blocks}
    P = np.eye(len(idx), dtype=np.float32)
    pos = {i: k for k, i in enumerate(idx)}
    for kind in ("text", "title"):
        pairs = [(i, j, 0) for i, j in combinations(idx, 2)
                 if (typ[i] == typ[j] == "plain text") == (kind == "text")]
        if not pairs:
            continue
        keys = [(name, i) for i in idx]
        tfidf = vecs[kind].transform([texts[k] for k in keys]).tocsr().astype(np.float32)
        X, _ = build({name: pairs}, {name: page}, tfidf, {k: r for r, k in enumerate(keys)}, emb, kind, visual)
        p = models[kind].predict_proba(X)[:, 1]
        for (i, j, _), v in zip(pairs, p):
            P[pos[i], pos[j]] = P[pos[j], pos[i]] = v
    return idx, P


def cluster(P, theta):
    if len(P) == 1:
        return np.zeros(1, dtype=int)
    return AgglomerativeClustering(metric="precomputed", linkage="average", distance_threshold=1.0 - theta,
                                   n_clusters=None).fit_predict(1.0 - P)


def bcubed(gold, pred):
    g, p, gp = Counter(gold), Counter(pred), Counter(zip(gold, pred))
    prec = np.mean([gp[(a, b)] / p[b] for a, b in zip(gold, pred)])
    rec = np.mean([gp[(a, b)] / g[a] for a, b in zip(gold, pred)])
    return prec, rec, 2 * prec * rec / (prec + rec)


def pairwise(gold, pred):
    tp = fp = fn = 0
    for a, b in combinations(range(len(gold)), 2):
        sg, spd = gold[a] == gold[b], pred[a] == pred[b]
        tp += sg and spd
        fp += spd and not sg
        fn += sg and not spd
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return pr, rc, 2 * pr * rc / max(pr + rc, 1e-12)


def score_page(idx, labels, page):
    art = {b["index"]: str(b["article"]) for b in page_blocks(page)}
    keep = [k for k, i in enumerate(idx) if art[i] != "?"]
    gold = [art[idx[k]] for k in keep]
    pred = [int(labels[k]) for k in keep]
    gsets = defaultdict(set)
    psets = defaultdict(set)
    for k, a, c in zip(keep, gold, pred):
        gsets[a].add(idx[k])
        psets[c].add(idx[k])
    gs, ps = {frozenset(s) for s in gsets.values()}, {frozenset(s) for s in psets.values()}
    bp, br, bf = bcubed(gold, pred)
    pp, pr, pf = pairwise(gold, pred)
    return {"ari": adjusted_rand_score(gold, pred), "b3_p": bp, "b3_r": br, "b3_f1": bf,
            "pair_p": pp, "pair_r": pr, "pair_f1": pf,
            "n_gold": len(gs), "n_pred": len(ps), "n_exact": len(gs & ps)}


def aggregate(rows):
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("ari", "b3_p", "b3_r", "b3_f1", "pair_p", "pair_r", "pair_f1")}
    g, p, e = (sum(r[k] for r in rows) for k in ("n_gold", "n_pred", "n_exact"))
    out.update(n_gold=g, n_pred=p, n_exact=e, art_p=e / max(p, 1), art_r=e / max(g, 1), art_f1=2 * e / max(g + p, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["visual", "novisual", "visual_sep", "novisual_sep"])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--thetas", nargs="+", type=float, default=[0.5])
    ap.add_argument("--emb", default=str(ROOT / "work" / "emb"))
    a = ap.parse_args()
    visual = a.variant.startswith("visual")
    if a.variant.endswith("_sep"):
        import classifier
        classifier.use_sep()
    pages, part = load_pages()
    texts = pickle.load(open(OUT / "preprocessed_texts.pkl", "rb"))
    import os
    mdir = Path(os.environ["PERESTRUCT_MODELS"]).resolve() if os.environ.get("PERESTRUCT_MODELS") else OUT   # models trained elsewhere, applied to this dataset
    models = {k: pickle.load(open(mdir / f"{k}_{a.variant}_model.pkl", "rb")) for k in ("text", "title")}
    vecs = {k: pickle.load(open(mdir / f"{k}_vectorizer.pkl", "rb")) for k in ("text", "title")}
    emb = EmbCache(a.emb)
    tag = a.variant + ("" if mdir == OUT else "__models_" + mdir.name)
    cache_dir = OUT / "probs" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for sp_ in a.splits:
        names = sorted((n for n in pages if part[n] == sp_), key=lambda s: int(s.split(".")[0]))
        probs = {}
        for n in names:
            f = cache_dir / (Path(n).stem + ".npz")
            if f.exists():
                z = np.load(f)
                probs[n] = (z["idx"].tolist(), z["P"])
            else:
                probs[n] = page_probs(n, pages[n], models, vecs, emb, visual, texts)
                np.savez_compressed(f, idx=np.array(probs[n][0]), P=probs[n][1])
        for th in a.thetas:
            rows = {n: score_page(idx, cluster(P, th), pages[n]) for n, (idx, P) in probs.items()}
            agg = aggregate(list(rows.values()))
            report[f"{sp_}@{th}"] = {"mean": agg, "pages": rows}
            print(f"{tag:9s} {sp_:4s} theta={th:.2f}  ARI {agg['ari']:.3f}  B3 P/R/F1 {agg['b3_p']:.3f}/{agg['b3_r']:.3f}/{agg['b3_f1']:.3f}"
                  f"  pair F1 {agg['pair_f1']:.3f}  articles gold/pred/exact {agg['n_gold']}/{agg['n_pred']}/{agg['n_exact']}"
                  f"  art F1 {agg['art_f1']:.3f}", flush=True)
    (OUT / f"assembly_{tag}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
