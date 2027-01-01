"""What happens to every reference article: outcome classes for the systems in results/.

For every gold article the outcome is put into one class, from text only:
  ok       reconstructed (ROUGE-L >= 0.90 with its predicted article, which is not closer to another gold one)
  missing  less than half of its word bigrams occur anywhere in the page output (text omitted or replaced)
  merged   its predicted article contains it (bigram recall >= 0.8) but is mostly other text (precision < 0.7)
  split    its predicted article holds < 0.8 of it although >= 0.8 is somewhere in the page output
  text     found as a separate article (recall >= 0.8, precision >= 0.7) but ROUGE-L < 0.90: recognition
           or order errors inside the article
  partial  everything else (0.5-0.8 of the text present on the page)
Usage: python experiments/outcomes.py [val|test] [system ...]
"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "system"))
from evaluate import TEXT_TYPES, gold_articles_md, page_key
from rouge_score.rouge_scorer import RougeScorer
from rapidfuzz.distance import Levenshtein as L

split = sys.argv[1] if len(sys.argv) > 1 else "test"
sys.path.insert(0, str(ROOT / "experiments")); from score import load
# systems to analyse: the folders of results/ named on the command line, or these by default
SYSTEMS = sys.argv[2:] or ["qwen4-max", "gpt-6.2-sol", "perestruct", "claude-opus-5.5", "dots.mocr", "paddleocr-vl-1.6", "mineru"]
V = ROOT / "work"; V.mkdir(exist_ok=True)   # per-article table is written here

CLASSES = ["ok", "text", "merged", "split", "partial", "missing"]


class Tok:
    def tokenize(self, text):
        return [t for t in (re.sub(r"^[^\w]+|[^\w]+$", "", x) for x in text.split()) if t]
tok = Tok(); rouge = RougeScorer(["rougeL"], use_stemmer=False, tokenizer=tok)
clean = lambda t: " ".join(re.sub(r"[*_~`#]", "", t).split())
toks = lambda t: [x.lower() for x in tok.tokenize(clean(t))]
big = lambda w: Counter(zip(w, w[1:])) if len(w) > 1 else Counter((x,) for x in w)
ov = lambda a, b: sum((a & b).values())

gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
pages = json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[split]


def hyp_of(system, name):
    return load(system, name)


def gold_meta(g):
    """Per gold article (same order as gold_articles_md): words, text blocks, columns it spans, has a title."""
    glab = {b["index"]: b for b in g["labels"] if b["box_type"] in TEXT_TYPES and (b.get("text_clean") or "").strip()}
    ga = sorted([x for x in ([glab[i] for i in idx if i in glab] for idx in g["articles"].values()) if x], key=page_key)
    out = []
    for bl in ga:
        cols = len({round(b["box_coord"]["x1"] / 0.12) for b in bl if b["box_type"] == "plain text"}) or 1
        out.append({"blocks": len(bl), "cols": cols, "title": any(b["box_type"] == "title" for b in bl),
                    "title_text": next((b["text_clean"] for b in bl if b["box_type"] == "title"), "")})
    return out


rows = []   # one per (system, gold article)
pagestat = {}
for s in SYSTEMS:
    for name in pages:
        ref, meta, hyp = gold_articles_md(gold[name]), gold_meta(gold[name]), hyp_of(s, name)
        rw, hw = [toks(x) for x in ref], [toks(x) for x in hyp]
        ru, hu = [Counter(x) for x in rw], [Counter(x) for x in hw]
        rb, hb = [big(x) for x in rw], [big(x) for x in hw]
        allb = sum(hb, Counter())
        f1 = lambda x, y: (2 * ov(x, y) / (sum(x.values()) + sum(y.values()))) if ov(x, y) else 0.0
        sim = np.array([[f1(x, y) for y in hu] for x in ru]).reshape(len(ru), len(hu))
        goldb = sum(rb, Counter())
        pagestat[(s, name)] = {"n_gold": len(ref), "n_pred": len(hyp), "words_gold": sum(map(len, rw)), "words_pred": sum(map(len, hw)),
                               "extra_bigrams": 1 - ov(allb, goldb) / max(sum(allb.values()), 1)}
        for i in range(len(ref)):
            n = max(sum(rb[i].values()), 1)
            cov = ov(rb[i], allb) / n
            r = {"system": s, "page": name, "i": i, "words": len(rw[i]), **meta[i], "cov_page": cov, "rougeL": 0.0, "cer": 1.0, "rec": 0.0, "prec": 0.0, "bag": 0.0, "title_ok": False}
            if len(hyp) and sim[i].max() > 0:
                j = int(sim[i].argmax())
                own = int(sim[:, j].argmax()) == i
                r["own"] = bool(own)
                r["rougeL"] = rouge.score(clean(ref[i]), clean(hyp[j]))["rougeL"].fmeasure
                r["cer"] = min(1.0, L.distance(clean(ref[i]), clean(hyp[j])) / max(len(clean(ref[i])), 1))
                r["rec"], r["prec"], r["bag"] = ov(rb[i], hb[j]) / n, ov(rb[i], hb[j]) / max(sum(hb[j].values()), 1), float(sim[i, j])
                r["shared"] = int((sim[:, j] > 0).sum() and sum(int(sim[k].argmax()) == j for k in range(len(ref)) if sim[k].max() > 0))
                if meta[i]["title"]:
                    head = next((x.lstrip("# ").strip() for x in hyp[j].splitlines() if x.strip().startswith("#")), "")
                    gt = " ".join(toks(meta[i]["title_text"])); ht = " ".join(toks(head))
                    r["title_ok"] = bool(gt) and L.normalized_similarity(gt, ht) >= 0.8
                c = ("ok" if own and r["rougeL"] >= 0.9 else "missing" if cov < 0.5 else "merged" if r["rec"] >= 0.8 and r["prec"] < 0.7
                     else "split" if r["rec"] < 0.8 and cov >= 0.8 else "text" if r["rec"] >= 0.8 else "partial")
            else:
                c = "missing"
            r["cls"] = c
            rows.append(r)

json.dump({"rows": rows, "pages": {f"{k[0]}|{k[1]}": v for k, v in pagestat.items()}}, open(V / f"analysis_{split}.json", "w"), ensure_ascii=False)
S = list(SYSTEMS)
by = lambda s: [r for r in rows if r["system"] == s]
print(f"== {split}: {len(by(S[0]))} gold articles, {len(pages)} pages\n")
print("outcome of gold articles, % (pooled over articles)\n" + "system".ljust(18) + "".join(c.rjust(9) for c in CLASSES) + "   title ok   pred/gold articles   extra bigrams")
for s in S:
    R = by(s); c = Counter(r["cls"] for r in R)
    t = [r for r in R if r["title"]]
    ng = sum(pagestat[(s, p)]["n_gold"] for p in pages); npd = sum(pagestat[(s, p)]["n_pred"] for p in pages)
    ex = np.mean([pagestat[(s, p)]["extra_bigrams"] for p in pages])
    print(s.ljust(18) + "".join(f"{100 * c[k] / len(R):9.1f}" for k in CLASSES) + f"   {100 * np.mean([r['title_ok'] for r in t]):6.1f}     {npd:4d}/{ng}            {100 * ex:5.1f}")

print("\nshare reconstructed (ok) by article length in words")
bins = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 10 ** 6)]
print("system".ljust(18) + "".join(f"{a}-{b if b < 10 ** 6 else ''}".rjust(11) for a, b in bins))
print("n articles".ljust(18) + "".join(str(sum(a <= r["words"] < b for r in by(S[0]))).rjust(11) for a, b in bins))
for s in S[:5] + ["grok-4.7"]:
    print(s.ljust(18) + "".join((f"{100 * np.mean([r['cls'] == 'ok' for r in by(s) if a <= r['words'] < b]):.0f}" if any(a <= r["words"] < b for r in by(s)) else "-").rjust(11) for a, b in bins))

print("\nshare reconstructed by number of columns the article spans / by having a title")
grp = [("1 col", lambda r: r["cols"] == 1), ("2 cols", lambda r: r["cols"] == 2), ("3+ cols", lambda r: r["cols"] >= 3), ("title", lambda r: r["title"]), ("no title", lambda r: not r["title"])]
print("system".ljust(18) + "".join(g.rjust(10) for g, _ in grp)); print("n articles".ljust(18) + "".join(str(sum(f(r) for r in by(S[0]))).rjust(10) for _, f in grp))
for s in S[:5] + ["grok-4.7"]:
    print(s.ljust(18) + "".join(f"{100 * np.mean([r['cls'] == 'ok' for r in by(s) if f(r)]):.0f}".rjust(10) for _, f in grp))

print("\nCER of articles found as separate articles (classes ok + text): median / mean, %  -> recognition quality without grouping errors")
for s in S:
    x = [r["cer"] for r in by(s) if r["cls"] in ("ok", "text")]
    print(s.ljust(18) + (f"{100 * np.median(x):6.2f} / {100 * np.mean(x):6.2f}   n={len(x)}" if x else "   -"))

print("\nper page: share reconstructed (rows: pages; n gold articles; systems)")
print("page".ljust(9) + "n".rjust(4) + "".join(s[:9].rjust(10) for s in S[:5]) + "   classes of non-ok for " + S[0] + " | " + S[1])
for p in pages:
    line = p.ljust(9) + str(pagestat[(S[0], p)]["n_gold"]).rjust(4)
    for s in S[:5]:
        line += f"{100 * np.mean([r['cls'] == 'ok' for r in by(s) if r['page'] == p]):.0f}".rjust(10)
    line += "   " + " | ".join(str(dict(Counter(r["cls"] for r in by(s) if r["page"] == p and r["cls"] != "ok"))) + f" pred={pagestat[(s, p)]['n_pred']}" for s in S[:2])
    print(line)

ok = {s: np.array([r["cls"] == "ok" for r in by(s)]) for s in S}
