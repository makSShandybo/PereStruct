"""End-to-end baseline: a vision-language model gets the scan of a newspaper page and returns its articles.

One request per page through OpenRouter. The raw response of every request is stored in
work/vlm/<model>/<prompt>/<page>.json (not in git); finished pages are skipped on a rerun.
Scoring uses the same text-only metrics as the pipeline (experiments/system/evaluate.py, md_scores).

The API key is taken from the environment variable OPENROUTER_API_KEY (or from .env in the repository
root); it is never printed or stored.

  python experiments/vlm/vlm_bench.py run   --model google/gemini-3.8-flash --split val --pages 5.jpg
  python experiments/vlm/vlm_bench.py score --model google/gemini-3.8-flash --split val
  python experiments/vlm/vlm_bench.py cost
"""
import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "system"))
OUT = ROOT / "work" / "vlm"
URL = "https://openrouter.ai/api/v1/chat/completions"
SEP = "====="

PROMPTS = {
    # p1: full instructions (definition of an article, transcription rules, output format)
    "p1": (
        "На изображении — страница советской газеты. Восстанови все статьи страницы.\n\n"
        "Статья — это заголовок (если он есть) и весь относящийся к нему текст; заметки, объявления и "
        "подборки коротких сообщений без общего текста считай отдельными статьями. Текст статьи может идти "
        "в нескольких колонках и продолжаться в другом месте страницы — собери его в правильном порядке чтения.\n\n"
        "Текст переписывай точно так, как он напечатан: орфографию, пунктуацию и регистр сохраняй, ничего не "
        "исправляй, не сокращай и не добавляй. Слова, перенесённые на следующую строку, соединяй; строки одного "
        "абзаца пиши одной строкой. Название газеты, номер, дату, подписи к иллюстрациям и колонтитулы не включай.\n\n"
        "Формат ответа: статьи одна за другой, между статьями строка из пяти знаков равенства (=====). "
        "Заголовок статьи — строка, начинающаяся с «# »; подзаголовки — с «## »; далее абзацы текста, разделённые "
        "пустой строкой. Если у статьи нет заголовка, начинай сразу с текста. Никаких пояснений — только статьи."
    ),
    # p2: minimal instructions, the same output format
    "p2": (
        "Перепиши все статьи с этой газетной страницы. Между статьями ставь строку из пяти знаков равенства "
        "(=====). Заголовок статьи начинай с «# », подзаголовки — с «## ». Выведи только текст статей."
    ),
    # p3: the instructions of p1 as numbered steps, explicit rules for article boundaries, an example of the format
    "p3": (
        "На изображении — страница советской газеты. Нужно восстановить все её статьи. Действуй по шагам.\n\n"
        "1. Найди на странице все статьи. Статья — это заголовок и весь текст, который к нему относится. "
        "Подзаголовки внутри статьи не начинают новую статью. Если под общей рубрикой напечатано несколько "
        "коротких сообщений со своими заголовками, каждое из них — отдельная статья. Объявления, заметки без "
        "заголовка, сводки и подборки — тоже отдельные статьи.\n"
        "2. Для каждой статьи определи порядок чтения: колонки слева направо, в колонке сверху вниз; текст может "
        "продолжаться в другом месте страницы.\n"
        "3. Перепиши текст каждой статьи целиком и точно так, как он напечатан: орфографию, пунктуацию и регистр "
        "сохраняй, ничего не исправляй, не пропускай, не сокращай и не добавляй. Слова, перенесённые на следующую "
        "строку, соединяй; абзац пиши одной строкой.\n"
        "4. Не включай название газеты, номер, дату, подписи к иллюстрациям и колонтитулы.\n\n"
        "Формат ответа — только статьи, без пояснений. Между статьями строка =====. Пример:\n\n"
        "# ЗАГОЛОВОК ПЕРВОЙ СТАТЬИ\n\n## Подзаголовок\n\nПервый абзац текста.\n\nВторой абзац текста.\n\n=====\n\n"
        "Текст заметки без заголовка.\n\n=====\n\n# ЗАГОЛОВОК СЛЕДУЮЩЕЙ СТАТЬИ\n\nТекст статьи."
    ),
}


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() in ("OPENROUTER_API_KEY", "OPENROUTER_KEY"):
                key = value.strip().strip("'\"")
    if not key:
        sys.exit("No API key: set OPENROUTER_API_KEY in the environment or in .env")
    return key


def image_url(path, max_side, max_mb=0):
    """The scan as a data URL; downscaled (Lanczos, JPEG 85) when its longer side exceeds max_side. With max_mb,
    a file larger than that is downscaled in steps of 10 % until it fits (for endpoints with a size limit)."""
    from PIL import Image
    raw = path.read_bytes()
    if max_mb and len(raw) > max_mb * 1e6:
        Image.MAX_IMAGE_PIXELS = None
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        k = 1.0
        while len(raw) > max_mb * 1e6:
            k *= 0.9
            buf = io.BytesIO()
            img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS).save(buf, "JPEG", quality=85)
            raw = buf.getvalue()
        print(f"{path.name}: over {max_mb} MB, downscaled to {k:.2f} of its size ({len(raw) / 1e6:.1f} MB)")
    if max_side:
        Image.MAX_IMAGE_PIXELS = None
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if max(img.size) > max_side:
            k = max_side / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=85)
            raw = buf.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode(), len(raw)


def split_pages(split):
    return json.loads((ROOT / "perestruct_benchmark/split.json").read_text())[split]


def folder(a):
    tag = a.prompt + (f"_s{a.max_side}" if a.max_side else "") + (f"_r{a.reasoning}" if a.reasoning != "default" else "") + ("_strict" if a.strict_provider else "") + (f"_run{a.run}" if getattr(a, "run", 1) > 1 else "")
    return OUT / a.model.replace("/", "__") / tag


def cmd_run(a):
    import requests
    pages = a.pages or split_pages(a.split)
    unreleased = {p["img_path"] for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"] if not p.get("public", True)}
    assert not unreleased & set(pages), "unreleased scans must not be sent to an external service"
    d = folder(a)
    d.mkdir(parents=True, exist_ok=True)
    key = api_key()
    for name in pages:
        f = d / f"{name}.json"
        if f.exists() and json.loads(f.read_text()).get("text"):
            continue
        url, size = image_url(ROOT / "perestruct_benchmark/images" / name, a.max_side, a.max_mb)
        content = [{"type": "text", "text": PROMPTS[a.prompt]}, {"type": "image_url", "image_url": {"url": url}}]
        body = {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens, "usage": {"include": True},
                "messages": [{"role": "user", "content": content}]}
        if a.reasoning == "none":
            body["reasoning"] = {"enabled": False}
        elif a.reasoning != "default":
            body["reasoning"] = {"effort": a.reasoning}
        if a.strict_provider:      # only providers that honour every parameter of the request (max_tokens, reasoning)
            body["provider"] = {"require_parameters": True}
        attempts = []
        for n in range(1 + a.retries):
            t = time.time()
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=a.timeout)
                status = r.status_code
                try:
                    j = r.json()
                except ValueError:
                    j = {"error": r.text[:2000]}
            except requests.RequestException as e:
                status, j = 0, {"error": f"{type(e).__name__}"}
            ch = (j.get("choices") or [{}])[0]
            rec = {"page": name, "model": a.model, "prompt": a.prompt, "reasoning": a.reasoning, "max_tokens": a.max_tokens,
                   "max_side": a.max_side, "strict_provider": a.strict_provider, "image_bytes": size, "sec": round(time.time() - t, 1),
                   "status": status, "response": j, "text": (ch.get("message") or {}).get("content") or "",
                   "finish_reason": ch.get("finish_reason"), "usage": j.get("usage") or {}}
            u = rec["usage"]
            print(f"{name} (attempt {n + 1}): status {status}, {rec['sec']} s, finish {rec['finish_reason']}, provider {j.get('provider')}, image {size/1e6:.1f} MB, "
                  f"tokens in {u.get('prompt_tokens')} out {u.get('completion_tokens')} (reasoning {(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}), "
                  f"cost ${u.get('cost')}, chars {len(rec['text'])}"
                  + (f", error {json.dumps(j.get('error'), ensure_ascii=False)[:300]}" if j.get("error") else ""), flush=True)
            if rec["text"].strip() and rec["finish_reason"] == "stop":
                break
            attempts.append({k: rec[k] for k in ("status", "sec", "finish_reason", "usage")} | {"chars": len(rec["text"]), "error": j.get("error"), "provider": j.get("provider")})
        # the last attempt is kept as the answer (even if empty or cut); failed attempts before it are listed
        rec["failed_attempts"] = attempts[:-1] if (attempts and len(attempts) == 1 + a.retries) else attempts
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=1))


def parse_articles(text):
    """Articles of a model answer. An article ends at a separator line (three or more "=") and also before a
    first-level heading ("# ..."): some models put the headings but leave the separators out. Code fences
    are dropped."""
    arts, cur = [], []

    def flush():
        if "".join(cur).strip():
            arts.append("\n".join(cur).strip())
        cur.clear()

    for x in text.splitlines():
        t = x.strip()
        if t.startswith("```"):
            continue
        if len(t) >= 3 and t.strip("=") == "":
            flush()
            continue
        if t.startswith("# "):
            flush()
        cur.append(x)
    flush()
    return arts


def cmd_score(a):
    from evaluate import gold_articles_md, md_report, md_scores
    d = folder(a)
    gold = {p["img_path"]: p for p in json.load(open(ROOT / "perestruct_benchmark/dataset.json"))["pages"]}
    want = a.pages or split_pages(a.split)
    pages, n_gold, n_pred, no_match, spare, missing = {}, 0, 0, 0, 0, []
    for name in want:
        f = d / f"{name}.json"
        text = json.loads(f.read_text()).get("text", "") if f.exists() else ""
        if not f.exists():
            missing.append(name)
            if not a.partial:
                continue
        ref, hyp = gold_articles_md(gold[name]), parse_articles(text)
        pages[name], nm, sp = md_scores(ref, hyp)
        n_gold, n_pred, no_match, spare = n_gold + len(ref), n_pred + len(hyp), no_match + nm, spare + sp
    if missing:
        print(f"pages without an answer: {missing}" + (" (scored as empty)" if a.partial else " (skipped: the numbers are NOT for the whole split)"))
    md_report(f"{a.model} / {d.name} / {a.split}", pages, n_gold, n_pred, no_match, spare, d / f"md_{a.split}.json")


def cmd_cost(a):
    total = 0.0
    for f in sorted(OUT.glob("*/*/*.json")):
        if f.name.startswith("md_"):
            continue
        rec = json.loads(f.read_text())
        total += float((rec.get("usage") or {}).get("cost") or 0)
        total += sum(float((x.get("usage") or {}).get("cost") or 0) for x in rec.get("failed_attempts") or [])
    print(f"spent so far (as reported by OpenRouter in the responses): ${total:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--prompt", default="p1", choices=sorted(PROMPTS))
        p.add_argument("--split", default="val", choices=["val", "test"])
        p.add_argument("--pages", nargs="*")
        p.add_argument("--max-side", type=int, default=0, help="downscale the scan so that its longer side is at most this (0: send as is)")
        p.add_argument("--max-tokens", type=int, default=32000, help="limit of the answer, reasoning included")
        p.add_argument("--reasoning", default="default", choices=["default", "none", "minimal", "low", "medium", "high"],
                       help="reasoning mode sent to OpenRouter (default: nothing is sent, the provider decides)")
        p.add_argument("--timeout", type=int, default=900)
        p.add_argument("--partial", action="store_true")
        p.add_argument("--retries", type=int, default=0, help="extra attempts when the answer is empty or cut")
        p.add_argument("--max-mb", type=float, default=0, help="downscale only the scans whose file is larger than this (endpoint size limit)")
        p.add_argument("--run", type=int, default=1, help="number of the repeat with identical settings (answers go to a folder with the suffix _runN)")
        p.add_argument("--strict-provider", action="store_true", help="route only to providers that support all request parameters")
    sub.add_parser("cost")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "cost": cmd_cost}[a.cmd](a)
