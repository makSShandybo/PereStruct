"""Open-source document parsers on the benchmark pages (scan as is, default settings, Russian where a
parser lets one choose the language).

    python parsers_bench.py run   --parser tesseract --split val [--pages 5.jpg]
    python parsers_bench.py score --parser tesseract --split val

Every parser runs in its own environment (work/parsers/envs/<name>) through its command line; the page
Markdown it returns is saved untouched in work/parsers/<name>/<page>.json ({"text", "seconds"}).

Scoring. No parser knows what an article is, so the article level needs a rule that we add and that is
the same for all parsers: the page Markdown is cut before headings. Two rules are reported, the choice
between them is made on validation per parser:
    h1   cut before first-level headings only ("# ");
    any  cut before a heading of any level.
Before scoring, HTML tags and image links are removed and words hyphenated at a line break are joined
(the rule of the pipeline, perestruct.textpost.join_lines). The page level needs no rule.
Pages of the 17 unreleased scans are never processed here (they are all in train; asserted)."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/system"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "work/parsers"
ENVS = OUT / "envs"
IMAGES = ROOT / "perestruct_benchmark/images"


def sh(cmd, **kw):
    kw.setdefault("timeout", 3600)  # one hour per page for every parser; a longer run is recorded as an error
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stderr[-2000:]}")
    return r


# ---- parsers: image path, scratch directory -> page Markdown -------------------------------------------

def p_tesseract(img, tmp):
    """Tesseract 5, Russian model, default page segmentation. Plain text: no headings."""
    sh(["tesseract", str(img), str(tmp / "out"), "-l", "rus", "--tessdata-dir", str(OUT / "tessdata")])
    return (tmp / "out.txt").read_text()


def p_docling(img, tmp):
    """Docling, standard pipeline, RapidOCR with its Cyrillic model (the default model does not read Russian)."""
    sh([str(ENVS / "docling/bin/docling"), "convert", str(img), "--to", "md", "--output", str(tmp),
        "--ocr-engine", "rapidocr", "--ocr-lang", "cyrillic", "--image-export-mode", "placeholder"])
    return next(tmp.glob("*.md")).read_text()


def p_glmocr(img, tmp):
    """GLM-OCR through its SDK (PP-DocLayout-V3 layout + recognition of every region), the official Apple
    Silicon route: a local mlx_vlm.server with mlx-community/GLM-OCR-bf16 on port 8091 must be running.
    work/parsers/glm_config.yaml is the default config with the cloud mode switched off."""
    sh([str(ENVS / "glmsdk/bin/glmocr"), "parse", str(img), "--config", str(OUT / "glm_config.yaml"), "--output", str(tmp)])
    return next(tmp.rglob("*.md")).read_text()


def mlx_page(model, prompt, img, tmp, **kw):
    cmd = [str(ENVS / "mlx/bin/python"), str(Path(__file__).with_name("mlx_page.py")), "--model", model,
           "--prompt-file", str(OUT / "prompts" / prompt), "--image", str(img), "--out", str(tmp / "out.txt")]
    for k, v in kw.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    sh(cmd)
    return (tmp / "out.txt").read_text()


def p_dots(img, tmp):
    """dots.mocr (rednote-hilab), MLX build without quantisation, the official prompt
    `prompt_layout_all_en` and the official pixel limit. The answer is a JSON list of layout elements in
    reading order. Markdown as in the official "no header/footer" output: Page-header, Page-footer and
    Picture are dropped; Title becomes "# ", Section-header "## " when the model did not mark it itself."""
    raw = mlx_page("mlx-community/dots.mocr-bf16", "dots_layout_all_en.txt", img, tmp, max_pixels=11289600)
    (tmp.parent / "raw").mkdir(exist_ok=True)
    (tmp.parent / "raw" / (img.name + ".txt")).write_text(raw)
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:  # answer cut or broken: keep the complete elements
        items = [json.loads(m) for m in re.findall(r'\{"bbox":.*?"\}(?=,\s*\{"bbox"|\s*\]|\s*$)', raw, flags=re.S) if _ok(m)]
    out = []
    for it in items:
        c, t = it.get("category"), (it.get("text") or "").strip()
        if not t or c in ("Page-header", "Page-footer", "Picture"):
            continue
        if c in ("Title", "Section-header") and not t.startswith("#"):
            t = ("# " if c == "Title" else "## ") + " ".join(t.split())
        out.append(t)
    return "\n\n".join(out)


def _ok(s):
    try:
        json.loads(s)
        return True
    except json.JSONDecodeError:
        return False


def p_marker(img, tmp):
    """Marker, default mode: on a machine without CUDA `auto` means `fast` (Indra ONNX layout and OCR)."""
    sh([str(ENVS / "marker/bin/marker_single"), str(img), "--output_dir", str(tmp), "--output_format", "markdown", "--disable_image_extraction"])
    return next(tmp.rglob("*.md")).read_text()


def p_chandra(img, tmp):
    """Chandra OCR 2, official command line, local model on MPS. The output limit is raised from the
    default 12 384 tokens, which cuts a newspaper page, to 32 000 (the limit used for the VLMs)."""
    sh([str(ENVS / "chandra/bin/chandra"), str(img), str(tmp), "--method", "hf", "--no-images", "--no-headers-footers"])
    return next(tmp.rglob("*.md")).read_text()


def p_mineru(img, tmp):
    """MinerU 4, tier `standard` (layout models on MPS + MinerU2.5-Pro VLM through llama.cpp), local only.
    Embedded images are removed from the Markdown before it is stored."""
    sh([str(ENVS / "mineru/bin/mineru-kit"), "parse", str(img), "-o", str(tmp), "--tier", "standard"])
    return re.sub(r"!\[[^\]]*\]\(data:[^)]*\)", "", next(tmp.rglob("*.md")).read_text())


def p_marker_vlm(img, tmp):
    """Marker, mode `accurate`: full-page Surya VLM OCR through a local llama.cpp server."""
    sh([str(ENVS / "marker/bin/marker_single"), str(img), "--output_dir", str(tmp), "--output_format", "markdown",
        "--disable_image_extraction", "--mode", "accurate"])
    return next(tmp.rglob("*.md")).read_text()


def p_server(img, tmp):
    """Run on the user's CUDA server (work/parsers/server_paddleocr_vl), results copied back; only scored here."""
    raise RuntimeError("this parser runs on the server, see work/parsers/server_paddleocr_vl/README.md")


PARSERS = {"paddleocr_vl": p_server, "ppstructure": p_server, "tesseract": p_tesseract, "docling": p_docling, "glmocr": p_glmocr, "dots": p_dots, "marker": p_marker, "chandra": p_chandra, "mineru": p_mineru, "marker_vlm": p_marker_vlm}


# ---- run / score ----------------------------------------------------------------------------------------

def split_pages(split):
    return json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[split]


def cmd_run(a):
    ds = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
    d = OUT / a.parser
    d.mkdir(parents=True, exist_ok=True)
    for name in a.pages or split_pages(a.split):
        assert ds[name]["public"] and ds[name]["split"] in ("val", "test"), name
        f = d / f"{name}.json"
        if f.exists() and not a.force:
            continue
        tmp = d / "tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        t = time.time()
        try:
            text, err = PARSERS[a.parser](IMAGES / name, tmp), None
        except Exception as e:  # recorded, the page counts as empty
            text, err = "", str(e)[-1500:]
        f.write_text(json.dumps({"text": text, "seconds": round(time.time() - t, 1), "error": err}, ensure_ascii=False, indent=1))
        print(f"{name}: {len(text)} chars, {time.time() - t:.0f}s" + (f"  ERROR {err[-300:]}" if err else ""), flush=True)
        shutil.rmtree(tmp, ignore_errors=True)


HEAD = re.compile(r"^\s{0,3}(#{1,6})\s+\S")


def clean(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)          # image links
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)        # placeholders
    return re.sub(r"</?[a-zA-Z][^>\n]*>", " ", text)           # HTML tags (tables, spans)


def to_articles(text, rule):
    from perestruct.textpost import join_lines
    arts, cur = [], []
    for x in clean(text).splitlines():
        m = HEAD.match(x)
        if m and (rule == "any" or len(m.group(1)) == 1) and "".join(cur).strip():
            arts.append(cur)
            cur = []
        cur.append(x)
    if "".join(cur).strip():
        arts.append(cur)
    return [join_lines("\n".join(c)) for c in arts]


def cmd_score(a):
    from evaluate import gold_articles_md, md_report, md_scores
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
    d = OUT / a.parser
    want = a.pages or split_pages(a.split)
    for rule in ("h1", "any"):
        pages, n_gold, n_pred, no_match, spare, secs, bad = {}, 0, 0, 0, 0, [], []
        for name in want:
            f = d / f"{name}.json"
            if not f.exists():
                bad.append(name)
                continue
            r = json.loads(f.read_text())
            if r.get("error"):
                bad.append(name + " (error, scored as empty)")
            secs.append(r["seconds"])
            ref, hyp = gold_articles_md(gold[name]), to_articles(r["text"], rule)
            pages[name], nm, sp = md_scores(ref, hyp)
            n_gold, n_pred, no_match, spare = n_gold + len(ref), n_pred + len(hyp), no_match + nm, spare + sp
        if bad:
            print("pages without an answer:", bad)
        if pages:
            md_report(f"{a.parser} / {a.split} / cut={rule} / {sum(secs) / len(secs):.0f}s per page", pages, n_gold, n_pred, no_match, spare,
                      d / f"md_{a.split}_{rule}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("run", "score"):
        p = sub.add_parser(n)
        p.add_argument("--parser", required=True, choices=sorted(PARSERS))
        p.add_argument("--split", default="val", choices=["val", "test"])
        p.add_argument("--pages", nargs="*")
        p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)
