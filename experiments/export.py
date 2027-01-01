"""Write the final answer of a system in the common format of results/: one Markdown file per page,
results/<system>/<page>.md, with the predicted articles separated by a line "=====".

    python experiments/export.py perestruct --split test [--run test] [--name perestruct]
    python experiments/export.py vlm --split test --run qwen__qwen4-max/p1_rlow --name qwen4-max
    python experiments/export.py parser --split test --run dots --name dots.mocr

--run is the folder written by the run scripts under work/ (work/perestruct/<run>, work/vlm/<run>, work/parsers/<run>).
For a parser the page Markdown is cut into articles before every heading (the rule used for all parsers).
Any other system can be added to the comparison by writing files in the same format."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("system", "vlm", "parsers"):
    sys.path.insert(0, str(ROOT / "experiments" / d))
sys.path.insert(0, str(ROOT))
SEP = "\n\n=====\n\n"


def articles(kind, run, split, name):
    if kind == "perestruct":
        from evaluate import TEXT_TYPES, article_markdown, page_key
        page = next(p for p in json.loads((ROOT / "work/perestruct" / run / "04_articles.json").read_text()) if Path(p["img_path"]).name == name)
        arts = {}
        for b in page["labels"]:
            if b["box_type"] in TEXT_TYPES and b.get("article_id") is not None and (b.get("text_clean") or "").strip():
                arts.setdefault(b["article_id"], []).append(b)
        return [article_markdown(x) for x in sorted((sorted(v, key=lambda b: b["order"]) for v in arts.values()), key=page_key)]
    if kind == "vlm":
        from vlm_bench import parse_articles
        f = ROOT / "work/vlm" / run / f"{name}.json"
        return parse_articles(json.loads(f.read_text()).get("text") or "") if f.exists() else None
    from parsers_bench import to_articles
    f = ROOT / "work/parsers" / run / f"{name}.json"
    return to_articles(json.loads(f.read_text()).get("text") or "", "any") if f.exists() else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["perestruct", "vlm", "parser"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--run")
    ap.add_argument("--name")
    a = ap.parse_args()
    run = a.run or a.split
    out = ROOT / "results" / (a.name or ("perestruct" if a.kind == "perestruct" else Path(run).name))
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[a.split]:
        arts = articles(a.kind, run, a.split, name)
        if arts is None:
            continue
        (out / (Path(name).stem + ".md")).write_text(SEP.join(arts) + "\n", encoding="utf-8")
        n += 1
    print(f"{out.relative_to(ROOT)}: {n} pages of {a.split}")
