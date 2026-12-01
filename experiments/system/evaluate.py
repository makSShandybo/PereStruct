"""Run of the whole system (detector -> local OCR -> deterministic clean-up -> assembly) on a
split of benchmark, and scoring against the gold annotation.

Stages are cached in work/perestruct/<split>/ (01_yolo.json, 02_ocr.json, 03_text.json, 04_articles.json).

Scoring. Predicted and gold blocks differ, so each gold text block is mapped to the predicted text
block that covers most of its area (>= 50 %); gold blocks with no such block are "missed" and form
singleton clusters. On this mapping we report
  * coverage: share of gold text blocks that were found;
  * article grouping: ARI / B-cubed / pairwise F1 over gold blocks that belong to a gold article;
  * text: CER / WER of the predicted block text against the gold text, over gold blocks whose predicted
    block is matched one-to-one (IoU >= 0.5); and page-level character recall is left to the
    article-level text metrics (command `text`).

  python experiments/system/evaluate.py run --split test
  python experiments/system/evaluate.py score --split test
  python experiments/system/evaluate.py order --split test
  python experiments/system/evaluate.py text --split test
  python experiments/system/evaluate.py md --split test      # BLEU / ROUGE per article and per page 
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "assembly"))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
TEXT_TYPES = ("plain text", "title")
TAG = ""   # suffix of the working folder, set by --tag (variants of detector settings)


def workdir(split):
    d = ROOT / "work" / "perestruct" / (split + TAG)
    (d / "images").mkdir(parents=True, exist_ok=True)
    return d


def cmd_run(a):
    from perestruct.assemble import ArticleAssembler
    from perestruct.textpost import clean_file
    from perestruct.ocr import run_ocr
    from perestruct.yolo import get_yolo_boxes

    d = workdir(a.split)
    for n in json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[a.split]:
        link = d / "images" / n
        if not link.exists():
            link.symlink_to(ROOT / "perestruct_benchmark/images" / n)
    f1, f2, f3, f4 = (d / x for x in ("01_yolo.json", "02_ocr.json", "03_text.json", "04_articles.json"))
    if not f1.exists():
        f1.write_text(json.dumps(get_yolo_boxes(str(d / "images"), model_weights="model/layout_detector.pt", imgsz=a.imgsz, conf=a.conf), ensure_ascii=False))
    run_ocr(json.loads(f1.read_text()), output_file=str(f2), backend=a.ocr)
    clean_file(str(f2), str(f3))
    ArticleAssembler(threshold=a.theta, visual=not a.novisual).process_file(str(f3), str(f4))


def area(b):
    return max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])


def inter(a, b):
    return max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])) * max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))


def cmd_score(a):
    from rapidfuzz.distance import Levenshtein as L

    from eval_assembly import aggregate, bcubed, pairwise
    from sklearn.metrics import adjusted_rand_score

    d = workdir(a.split)
    pred = {Path(p["img_path"]).name: p for p in json.loads((d / a.file).read_text())}
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if p["img_path"] in pred}
    rows, found, total, e_c, n_c, e_w, n_w, n_txt = [], 0, 0, 0, 0, 0, 0, 0
    for name, g in gold.items():
        pb = [b for b in pred[name]["labels"] if b["box_type"] in TEXT_TYPES]
        glab, plab = [], []
        gsets, psets = {}, {}
        for gb in [b for b in g["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()]:
            total += 1
            best = max(pb, key=lambda b: inter(gb["box_coord"], b["box_coord"]), default=None)
            cov = inter(gb["box_coord"], best["box_coord"]) / max(area(gb["box_coord"]), 1e-12) if best else 0.0
            ok = cov >= 0.5 and best.get("article_id") is not None
            found += ok
            if ok:
                iou = inter(gb["box_coord"], best["box_coord"]) / (area(gb["box_coord"]) + area(best["box_coord"]) - inter(gb["box_coord"], best["box_coord"]))
                if iou >= 0.5:
                    gt, ht = " ".join(gb["text_clean"].split()), " ".join((best.get("text_clean") or "").split())
                    e_c += L.distance(gt, ht)
                    n_c += len(gt)
                    e_w += L.distance(gt.split(), ht.split())
                    n_w += len(gt.split())
                    n_txt += 1
            if str(gb["article"]) == "?":
                continue
            lab = f"a{best['article_id']}" if ok else f"missed{gb['index']}"
            glab.append(str(gb["article"]))
            plab.append(lab)
            gsets.setdefault(str(gb["article"]), set()).add(gb["index"])
            psets.setdefault(lab, set()).add(gb["index"])
        gs, ps = {frozenset(s) for s in gsets.values()}, {frozenset(s) for s in psets.values()}
        bp, br, bf = bcubed(glab, plab)
        pp, pr, pf = pairwise(glab, plab)
        rows.append({"ari": adjusted_rand_score(glab, plab), "b3_p": bp, "b3_r": br, "b3_f1": bf, "pair_p": pp, "pair_r": pr,
                     "pair_f1": pf, "n_gold": len(gs), "n_pred": len(ps), "n_exact": len(gs & ps)})
    agg = aggregate(rows)
    agg.update(coverage=found / total, text_blocks_scored=n_txt, cer=e_c / max(n_c, 1), wer=e_w / max(n_w, 1))
    print(f"{a.split} / {a.file}: gold text blocks found {found}/{total} ({agg['coverage']*100:.1f}%)")
    print(f"  grouping: ARI {agg['ari']:.3f}  B3 P/R/F1 {agg['b3_p']:.3f}/{agg['b3_r']:.3f}/{agg['b3_f1']:.3f}  pair F1 {agg['pair_f1']:.3f}"
          f"  articles gold/pred/exact {agg['n_gold']}/{agg['n_pred']}/{agg['n_exact']} (F1 {agg['art_f1']:.3f})")
    print(f"  text on {n_txt} one-to-one blocks: CER {agg['cer']*100:.2f}%  WER {agg['wer']*100:.2f}%")
    (d / f"score_{Path(a.file).stem}.json").write_text(json.dumps(agg, indent=1))


def cmd_order(a):
    """Reading order end to end. A gold article (2+ blocks) is comparable when all its blocks are found,
    mapped to distinct predicted blocks, and those lie in one predicted article; its blocks are then
    ordered by the predicted position and compared with the gold order. The geometric rule is applied
    to the same predicted blocks for reference."""
    from reading_order import rule_order, score

    d = workdir(a.split)
    pred = {Path(p["img_path"]).name: p for p in json.loads((d / a.file).read_text())}
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if p["img_path"] in pred}
    total, model, rule = 0, [], []
    for name, g in gold.items():
        pb = [b for b in pred[name]["labels"] if b["box_type"] in TEXT_TYPES and b.get("article_id") is not None]
        glab = {b["index"]: b for b in g["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()}
        for idx in g["articles"].values():
            idx = [i for i in idx if i in glab]
            if len(idx) < 2:
                continue
            total += 1
            m = {}
            for i in idx:
                best = max(pb, key=lambda b: inter(glab[i]["box_coord"], b["box_coord"]), default=None)
                if best and inter(glab[i]["box_coord"], best["box_coord"]) / max(area(glab[i]["box_coord"]), 1e-12) >= 0.5:
                    m[i] = best
            if len(m) < len(idx) or len({id(b) for b in m.values()}) < len(idx) or len({b["article_id"] for b in m.values()}) > 1:
                continue
            model.append((idx, sorted(idx, key=lambda i: m[i]["order"])))
            back = {id(b): i for i, b in m.items()}
            byidx = {b["index"]: b for b in m.values()}
            rule.append((idx, [back[id(byidx[k])] for k in rule_order(list(m.values()))]))
    res = {"gold_articles_2plus": total, "comparable": len(model), "model": score(model), "rule": score(rule)}
    print(f"{a.split} / {a.file}: comparable gold articles {len(model)}/{total}")
    for k in ("model", "rule"):
        r = res[k]
        print(f"  {k:5s} exact {r['exact']*100:5.1f}%  tau {r['kendall_tau']:.3f}  successor {r['successor_acc']*100:5.1f}%")
    (d / f"order_{Path(a.file).stem}.json").write_text(json.dumps(res, indent=1))


def cmd_text(a):
    """Article-level text, independent of how the detector cuts a column into blocks.

    full:   the text of a predicted article (its blocks in the predicted order) against the text of a
            gold article (blocks in the gold order). Gold and predicted articles of a page are matched
            one-to-one so that the total edit distance is minimal; a gold article left without a match
            costs its whole length. Measures detection + OCR + grouping + reading order together.
            Predicted articles left without a match are not penalised (reported as a count).
    oracle: grouping and order are taken from the gold: every predicted text block goes to the gold
            block it overlaps most, the blocks of a gold article are read in the gold order (top to
            bottom inside one gold block). Measures detection + OCR only."""
    from rapidfuzz.distance import Levenshtein as L
    from scipy.optimize import linear_sum_assignment

    d = workdir(a.split)
    pred = {Path(p["img_path"]).name: p for p in json.loads((d / a.file).read_text())}
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if p["img_path"] in pred}
    norm = lambda s: " ".join((s or "").split())
    tot = {k: 0 for k in ("chars", "words", "full_c", "full_w", "or_c", "or_w", "gold", "unmatched_gold", "pred", "unmatched_pred")}
    pages = {}
    for name, g in gold.items():
        glab = {b["index"]: b for b in g["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()}
        arts = {k: [i for i in idx if i in glab] for k, idx in g["articles"].items()}
        arts = {k: idx for k, idx in arts.items() if idx}
        gtext = {k: norm(" ".join(glab[i]["text_clean"] for i in idx)) for k, idx in arts.items()}
        pb = [b for b in pred[name]["labels"] if b["box_type"] in TEXT_TYPES]
        # oracle grouping and order
        pos = {i: (k, n) for k, idx in arts.items() for n, i in enumerate(idx)}
        got = {k: [] for k in arts}
        for b in pb:
            i = max(pos, key=lambda i: inter(glab[i]["box_coord"], b["box_coord"]), default=None)
            if i is not None and inter(glab[i]["box_coord"], b["box_coord"]) > 0:
                got[pos[i][0]].append((pos[i][1], b["box_coord"]["y1"], b["box_coord"]["x1"], norm(b.get("text_clean"))))
        otext = {k: norm(" ".join(t[3] for t in sorted(v))) for k, v in got.items()}
        # predicted articles
        pa = {}
        for b in pb:
            if b.get("article_id") is not None:
                pa.setdefault(b["article_id"], []).append(b)
        ptext = [norm(" ".join(norm(b.get("text_clean")) for b in sorted(v, key=lambda b: b["order"]))) for v in pa.values()]
        keys = list(arts)
        cost = np.array([[L.distance(gtext[k], t) for t in ptext] + [len(gtext[k])] * len(keys) for k in keys])
        r, c = linear_sum_assignment(cost)
        pg = {k: 0 for k in ("chars", "full_c", "or_c")}
        for i, j in zip(r, c):
            k = keys[i]
            ht = ptext[j] if j < len(ptext) else ""
            v = dict(chars=len(gtext[k]), words=len(gtext[k].split()), full_c=int(cost[i, j]), full_w=L.distance(gtext[k].split(), ht.split()),
                     or_c=L.distance(gtext[k], otext[k]), or_w=L.distance(gtext[k].split(), otext[k].split()), gold=1, unmatched_gold=int(j >= len(ptext)))
            for x, y in v.items():
                tot[x] += y
            for x in pg:
                pg[x] += v[x]
        tot["pred"] += len(ptext)
        tot["unmatched_pred"] += len(ptext) - int(sum(j < len(ptext) for j in c))
        pages[name] = {"full_cer": pg["full_c"] / max(pg["chars"], 1), "oracle_cer": pg["or_c"] / max(pg["chars"], 1)}
    res = {"articles_gold": tot["gold"], "articles_pred": tot["pred"], "gold_unmatched": tot["unmatched_gold"], "pred_unmatched": tot["unmatched_pred"],
           "chars": tot["chars"], "full_cer": tot["full_c"] / tot["chars"], "full_wer": tot["full_w"] / tot["words"],
           "oracle_cer": tot["or_c"] / tot["chars"], "oracle_wer": tot["or_w"] / tot["words"], "pages": pages}
    print(f"{a.split} / {a.file}: article text, {tot['gold']} gold articles, {tot['chars']} chars")
    print(f"  oracle grouping+order (detector + OCR): CER {res['oracle_cer']*100:.2f}%  WER {res['oracle_wer']*100:.2f}%")
    print(f"  full pipeline: CER {res['full_cer']*100:.2f}%  WER {res['full_wer']*100:.2f}%  (gold unmatched {tot['unmatched_gold']}, predicted unmatched {tot['unmatched_pred']}/{tot['pred']})")
    (d / f"text_{Path(a.file).stem}.json").write_text(json.dumps(res, indent=1))


def article_markdown(blocks):
    """Markdown of one article: blocks in reading order, titles as headings (first "#", next "##")."""
    parts, seen = [], False
    for b in blocks:
        t = " ".join((b.get("text_clean") or "").split())
        if b["box_type"] == "title":
            parts.append(("## " if seen else "# ") + t)
            seen = True
        else:
            parts.append(t)
    return "\n\n".join(parts)


def page_key(blocks):
    """Position of an article on the page by column (x step 0.15), then y, then x of its first title
    (first text block when there is no title)."""
    c = min([b for b in blocks if b["box_type"] == "title"] or blocks, key=lambda b: (b["box_coord"]["x1"], b["box_coord"]["y1"]))["box_coord"]
    return (round(c["x1"] / 0.15), c["y1"], c["x1"])


MD_KEYS = ("bleu", "rouge1", "rouge2", "rougeL")
_MD = {}


def md_scores(ref, hyp):
    """BLEU / ROUGE-1 / ROUGE-2 / ROUGE-L (F1) of one page (same tokenizer,
    same libraries), at two levels. `ref` and `hyp` are lists of article texts (Markdown); only text is
    used, so the function applies to any system, with or without boxes.

    article: every gold article is compared with the predicted article that is most similar to it (maximum
             unigram F1; several gold articles may share one predicted article); zeros when nothing
             overlaps. The mean over the gold articles of the page.
    page:    all articles of the page as one text. Gold articles are in the given order; predicted articles
             are put in the order of the gold articles they are most similar to (those similar to none go
             last), so the score does not depend on the order in which a system lists the articles.
             Measures the text, almost blind to grouping errors.
    Also returned, all text-only:
      art_ok90 / art_ok95: share of gold articles reconstructed, i.e. whose predicted article has ROUGE-L F1 of
             at least 0.90 / 0.95 and is not closer to another gold article (a predicted article counts once);
      art_cer: character error rate of a gold article against its predicted article (edit distance over the
             length of the gold article, capped at 1; 1 without a match), mean over gold articles;
      page_recall / page_precision: share of the gold words found in the output / of the output words found
             in the gold (ROUGE-1 recall and precision of the page text): omissions vs. invented or extra text;
      n_gold / n_pred: number of gold and predicted articles.
    Line breaks become spaces.
    Returns (scores, number of gold articles without a match, number of predicted articles not used)."""
    import re
    from collections import Counter

    if not _MD:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
        from rouge_score.rouge_scorer import RougeScorer

        class Tok:
            def tokenize(self, text):
                return [t for t in (re.sub(r"^[^\w]+|[^\w]+$", "", x) for x in text.split()) if t]
        _MD.update(tok=Tok(), bleu=sentence_bleu, smooth=SmoothingFunction().method1,
                   rouge=RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False, tokenizer=Tok()))
    tok = _MD["tok"]

    def scores(r, h):
        rt, ht = tok.tokenize(r), tok.tokenize(h)
        if not rt or not ht:
            return dict.fromkeys(MD_KEYS + ("recall", "precision"), 0.0)
        x = _MD["rouge"].score(r, h)
        return {"bleu": _MD["bleu"]([rt], ht, smoothing_function=_MD["smooth"]), "rouge1": x["rouge1"].fmeasure,
                "rouge2": x["rouge2"].fmeasure, "rougeL": x["rougeL"].fmeasure,
                "recall": x["rouge1"].recall, "precision": x["rouge1"].precision}

    def uni_f1(x, y):
        o = sum((x & y).values())
        return 2 * o / (sum(x.values()) + sum(y.values())) if o else 0.0

    clean = lambda t: " ".join(re.sub(r"[*_~`#]", "", t).split())
    ref, hyp = [clean(x) for x in ref], [clean(x) for x in hyp]
    rc, hc = [Counter(tok.tokenize(x)) for x in ref], [Counter(tok.tokenize(x)) for x in hyp]
    sim = np.array([[uni_f1(x, y) for y in hc] for x in rc]).reshape(len(rc), len(hc))
    match = {i: int(sim[i].argmax()) for i in range(len(ref)) if len(hyp) and sim[i].max() > 0}
    from rapidfuzz.distance import Levenshtein as L
    rows = [scores(ref[i], hyp[match[i]]) if i in match else dict.fromkeys(MD_KEYS, 0.0) for i in range(len(ref))]
    res = {k: float(np.mean([x[k] for x in rows])) for k in MD_KEYS}
    own = lambda i: i in match and int(sim[:, match[i]].argmax()) == i
    for t in (90, 95):
        res[f"art_ok{t}"] = float(np.mean([own(i) and rows[i]["rougeL"] >= t / 100 for i in range(len(ref))]))
    res["art_cer"] = float(np.mean([min(1.0, L.distance(ref[i], hyp[match[i]]) / max(len(ref[i]), 1)) if i in match else 1.0 for i in range(len(ref))]))
    res["n_gold"], res["n_pred"] = len(ref), len(hyp)
    order = sorted(range(len(hyp)), key=lambda j: (int(sim[:, j].argmax()) if len(ref) and sim[:, j].max() > 0 else len(ref), j))
    res.update({"page_" + k: v for k, v in scores(" ".join(ref), " ".join(hyp[j] for j in order)).items()})
    return res, len(ref) - len(match), len(hyp) - len(set(match.values()))


def md_scores_1to1(ref, hyp):
    """Article scores with a one-to-one matching (added on 30 November 2026, after the test runs; the scores
    of md_scores are unchanged and stay the main ones).

    md_scores lets several gold articles take the same predicted article and ignores predicted articles that
    no gold article takes, so neither a merge of two articles nor spare output costs anything by itself.
    Here every predicted article can be given to one gold article only: the assignment that maximises the
    total unigram F1 (Hungarian algorithm; pairs without a common word are left unmatched). A gold article
    without a partner scores 0. No parameter is tuned. Same cleaning, tokenizer and libraries as md_scores.
      bleu_1to1 / rougeL_1to1: sum over the matched pairs divided by the number of gold articles
             (a merge now costs: only one of the merged gold articles keeps the predicted one);
      ok90_1to1: share of gold articles whose partner has ROUGE-L F1 >= 0.90;
      *_sym:  the same sums divided by max(gold, predicted): spare predicted articles cost as well.
    Returns the scores of one page."""
    import re
    from collections import Counter
    from scipy.optimize import linear_sum_assignment
    md_scores(["a"], ["a"])  # makes sure the tokenizer and the scorers are loaded
    tok = _MD["tok"]
    clean = lambda t: " ".join(re.sub(r"[*_~`#]", "", t).split())
    ref, hyp = [clean(x) for x in ref], [clean(x) for x in hyp]
    rc, hc = [Counter(tok.tokenize(x)) for x in ref], [Counter(tok.tokenize(x)) for x in hyp]

    def uni_f1(x, y):
        o = sum((x & y).values())
        return 2 * o / (sum(x.values()) + sum(y.values())) if o else 0.0

    sim = np.array([[uni_f1(x, y) for y in hc] for x in rc]).reshape(len(rc), len(hc))
    bleu = rl = ok = 0.0
    n_pairs = 0
    if len(ref) and len(hyp):
        for i, j in zip(*linear_sum_assignment(-sim)):
            if sim[i, j] <= 0:
                continue
            rt, ht = tok.tokenize(ref[i]), tok.tokenize(hyp[j])
            r = _MD["rouge"].score(ref[i], hyp[j])["rougeL"].fmeasure
            bleu += _MD["bleu"]([rt], ht, smoothing_function=_MD["smooth"])
            rl += r
            ok += r >= 0.90
            n_pairs += 1
    g, m = max(len(ref), 1), max(len(ref), len(hyp), 1)
    return {"bleu_1to1": bleu / g, "rougeL_1to1": rl / g, "ok90_1to1": ok / g,
            "bleu_sym": bleu / m, "rougeL_sym": rl / m, "ok90_sym": ok / m, "pairs": n_pairs, "n_gold": len(ref), "n_pred": len(hyp)}


def gold_articles_md(g):
    """Markdown of the gold articles of a page in page order."""
    glab = {b["index"]: b for b in g["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()}
    ga = [x for x in ([glab[i] for i in idx if i in glab] for idx in g["articles"].values()) if x]
    return [article_markdown(x) for x in sorted(ga, key=page_key)]


def md_report(title, pages, n_gold, n_pred, no_match, spare, out):
    res = {k: float(np.mean([v[k] for v in pages.values()])) for k in list(MD_KEYS) + ["page_" + k for k in MD_KEYS]}
    print(f"{title}: Markdown, {n_gold} gold articles on {len(pages)} pages "
          f"(gold without a match {no_match}, predicted articles not used {spare}/{n_pred})")
    for lvl, pre in (("article", ""), ("page", "page_")):
        print(f"  {lvl:7s} BLEU {res[pre+'bleu']:.3f}  ROUGE-1 {res[pre+'rouge1']:.3f}  ROUGE-2 {res[pre+'rouge2']:.3f}  ROUGE-L {res[pre+'rougeL']:.3f}")
    extra = ("art_ok90", "art_ok95", "art_cer", "page_recall", "page_precision")
    res.update({k: float(np.mean([v[k] for v in pages.values()])) for k in extra})
    print(f"  articles reconstructed (ROUGE-L >= 0.90 / 0.95): {res['art_ok90']*100:.1f}% / {res['art_ok95']*100:.1f}%   article CER {res['art_cer']*100:.1f}%"
          f"   page word recall {res['page_recall']*100:.1f}%  precision {res['page_precision']*100:.1f}%")
    Path(out).write_text(json.dumps({**res, "articles_gold": n_gold, "articles_pred": n_pred, "gold_unmatched": no_match,
                                     "pred_unmatched": spare, "pages": pages}, indent=1))
    return res


def cmd_md(a):
    """Article-level and page-level BLEU / ROUGE of the pipeline output (see md_scores)."""
    d = workdir(a.split)
    pred = {Path(p["img_path"]).name: p for p in json.loads((d / a.file).read_text())}
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if p["img_path"] in pred}
    for x in ("md_gold", "md_pred"):
        (d / x).mkdir(exist_ok=True)
    pages, n_gold, n_pred, no_match, spare = {}, 0, 0, 0, 0
    for name, g in gold.items():
        pa = {}
        for b in pred[name]["labels"]:
            if b["box_type"] in TEXT_TYPES and b.get("article_id") is not None and (b.get("text_clean") or "").strip():
                pa.setdefault(b["article_id"], []).append(b)
        ref = gold_articles_md(g)
        hyp = [article_markdown(x) for x in sorted((sorted(v, key=lambda b: b["order"]) for v in pa.values()), key=page_key)]
        (d / "md_gold" / f"{name}.md").write_text("\n\n".join(ref))
        (d / "md_pred" / f"{name}.md").write_text("\n\n".join(hyp))
        pages[name], nm, sp = md_scores(ref, hyp)
        n_gold, n_pred, no_match, spare = n_gold + len(ref), n_pred + len(hyp), no_match + nm, spare + sp
    md_report(f"{a.split} / {a.file}", pages, n_gold, n_pred, no_match, spare, d / f"md_{Path(a.file).stem}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--theta", type=float, default=0.55)
    r.add_argument("--novisual", action="store_true")
    r.add_argument("--imgsz", type=int, default=1024)
    r.add_argument("--ocr", default="local-ft", choices=["local", "local-ft", "local-fp"])
    r.add_argument("--conf", type=float, default=0.05)
    s = sub.add_parser("score")
    s.add_argument("--file", default="04_articles.json")
    o = sub.add_parser("order")
    o.add_argument("--file", default="04_articles.json")
    t = sub.add_parser("text")
    t.add_argument("--file", default="04_articles.json")
    m = sub.add_parser("md")
    m.add_argument("--file", default="04_articles.json")
    for p in (r, s, o, t, m):
        p.add_argument("--split", default="test")
        p.add_argument("--tag", default="")
    a = ap.parse_args()
    TAG = a.tag
    {"run": cmd_run, "score": cmd_score, "order": cmd_order, "text": cmd_text, "md": cmd_md}[a.cmd](a)
