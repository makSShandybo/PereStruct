"""HTML with the pipeline output on a split: predicted blocks coloured by predicted article, reading order
as numbers and arrows; the gold articles next to it. Usage: python experiments/system/visualize.py test"""
import base64, io, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[2]
split = sys.argv[1] if len(sys.argv) > 1 else "test"
D = ROOT / f"work/perestruct/{split}"
pred = {Path(p["img_path"]).name: p for p in json.load(open(D / "04_articles.json"))}
gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
md = json.load(open(D / "md_04_articles.json"))["pages"]; sc = json.load(open(D / "score_04_articles.json"))
TEXT = ("plain text", "title")
def colour(k):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb((k * 0.6180339) % 1, 0.85, 0.80); return (int(r * 255), int(g * 255), int(b * 255))

def draw(name, arts, other, width=980):
    """arts: list of lists of blocks in reading order; other: blocks outside articles."""
    im = Image.open(ROOT / "perestruct_benchmark/images" / name).convert("RGB"); W, H = im.size
    d = ImageDraw.Draw(im, "RGBA"); lw = max(4, W // 500); f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", W // 85)
    box = lambda b: [b["box_coord"]["x1"] * W, b["box_coord"]["y1"] * H, b["box_coord"]["x2"] * W, b["box_coord"]["y2"] * H]
    for b in other: d.rectangle(box(b), outline=(70, 70, 70, 255), width=max(2, lw // 2))
    for k, bl in enumerate(arts):
        c = colour(k)
        for b in bl: d.rectangle(box(b), outline=c + (255,), width=lw, fill=c + (40 if b["box_type"] != "title" else 95,))
        ctr = [((box(b)[0] + box(b)[2]) / 2, (box(b)[1] + box(b)[3]) / 2) for b in bl]
        for a, b2 in zip(ctr, ctr[1:]): d.line([a, b2], fill=c + (230,), width=max(3, lw - 1))
        for n, b in enumerate(bl):
            x, y = box(b)[:2]; t = f"{k + 1}.{n + 1}"; tw = d.textlength(t, font=f)
            d.rectangle([x, y, x + tw + 10, y + W // 70], fill=c + (255,)); d.text((x + 5, y), t, fill=(255, 255, 255, 255), font=f)
    im = im.resize((width, int(H * width / W)), Image.LANCZOS); b = io.BytesIO(); im.save(b, "JPEG", quality=62)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

cards = []
for name in sorted(pred, key=lambda s: int(s.split(".")[0])):
    p = pred[name]; pa = {}
    for b in p["labels"]:
        if b["box_type"] in TEXT and b.get("article_id") is not None: pa.setdefault(b["article_id"], []).append(b)
    arts = [sorted(v, key=lambda b: b["order"]) for v in pa.values()]
    arts.sort(key=lambda bl: (round(bl[0]["box_coord"]["x1"] / 0.15), bl[0]["box_coord"]["y1"]))
    other = [b for b in p["labels"] if not (b["box_type"] in TEXT and b.get("article_id") is not None)]
    g = gold[name]; L = {b["index"]: b for b in g["labels"]}
    ga = [[L[i] for i in idx if L[i]["box_type"] in TEXT] for idx in g["articles"].values()]; ga = [x for x in ga if x]
    ga.sort(key=lambda bl: (round(bl[0]["box_coord"]["x1"] / 0.15), bl[0]["box_coord"]["y1"]))
    ids = {b["index"] for x in ga for b in x}; go = [b for b in g["labels"] if b["index"] not in ids]
    m = md[name]; s = sc.get("pages", {}).get(name, {})
    pg = name.split(".")[0]
    cards.append(f'<section class="card"><h2>Страница {pg}</h2><p class="m">Статей: эталон {len(ga)}, пайплайн {len(arts)}'
                 + (f' · точно совпало {s["n_exact"]} · ARI {s["ari"]:.2f}' if s else "")
                 + f' · BLEU по статьям {m["bleu"]:.2f} · восстановлено {100 * m["art_ok90"]:.0f} % · BLEU по странице {m["page_bleu"]:.2f}</p>'
                 f'<div class="pair"><figure><figcaption>Пайплайн: найденные блоки, статьи и порядок чтения</figcaption><div><img alt="пайплайн" src="{draw(name, arts, other)}"></div></figure>'
                 f'<figure><figcaption>Reference</figcaption><div><img alt="эталон" src="{draw(name, ga, go)}"></div></figure></div></section>')
    print(name, flush=True)
CSS = """:root{--bg:#f6f4ef;--card:#fff;--ink:#1c1c1e;--mute:#66666c;--line:#dad6cc}@media (prefers-color-scheme: dark){:root{--bg:#16161a;--card:#202024;--ink:#ececee;--mute:#a2a2aa;--line:#36363c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif}main{max-width:1500px;margin:0 auto;padding:24px 16px 60px}
h1{font-size:26px;margin:0 0 8px}h2{font-size:19px;margin:0}.lead,.m{color:var(--mute);max-width:900px}.m{margin:4px 0 10px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:20px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:800px){.pair{grid-template-columns:1fr}}figure{margin:0;min-width:0}figure div{border:1px solid var(--line);border-radius:6px;overflow:auto;max-height:92vh}
img{display:block;width:100%;cursor:zoom-in}figure.z{grid-column:1/-1}figure.z img{width:200%;max-width:none;cursor:zoom-out}figcaption{font-size:13px;font-weight:600;margin-bottom:5px}"""
h = ('<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Пайплайн на test</title><style>' + CSS + '</style></head><body><main>'
     f'<h1>Результат пайплайна на {split}: блоки, статьи, порядок чтения</h1><p class="lead">Финальный прогон: детектор (вход 1024, порог 0,05), дообученное распознавание, сборка статей (порог 0,55), модель порядка чтения. '
     'Один цвет — одна статья; заголовки залиты плотнее. Метка «3.2» — статья 3, второй блок по порядку чтения; линии соединяют блоки в порядке чтения. Серые рамки — блоки вне статей (рисунки, подписи). '
     'Номера статей слева и справа не соответствуют друг другу. Клик по картинке увеличивает её.</p>' + "".join(cards) +
     "<script>document.querySelectorAll('figure').forEach(f=>f.onclick=()=>f.classList.toggle('z'))</script></main></body></html>")
out = ROOT / f"work/perestruct/pipeline_{split}_view.html"; out.write_text(h); print(out, round(out.stat().st_size / 1e6, 1), "MB")
