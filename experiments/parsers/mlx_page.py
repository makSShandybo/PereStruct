"""One page image through a document-parsing VLM with mlx-vlm (runs in work/parsers/envs/mlx).

    python mlx_page.py --model mlx-community/dots.mocr-bf16 --prompt-file p.txt --image page.jpg --out out.txt

The scan is downscaled (Lanczos) only when it has more pixels than --max-pixels, the limit the model's own
code uses. Greedy decoding."""
import argparse
import math
import time
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-pixels", type=int, default=0)
ap.add_argument("--factor", type=int, default=28)
ap.add_argument("--max-tokens", type=int, default=32000)
ap.add_argument("--repetition-penalty", type=float, default=0)
a = ap.parse_args()

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

im = Image.open(a.image).convert("RGB")
w, h = im.size
if a.max_pixels and w * h > a.max_pixels:
    k = math.sqrt(a.max_pixels / (w * h))
    w2, h2 = (max(a.factor, int(w * k) // a.factor * a.factor), max(a.factor, int(h * k) // a.factor * a.factor))
    im = im.resize((w2, h2), Image.LANCZOS)
tmp = Path(a.out).with_suffix(".input.png")
im.save(tmp)
model, processor = load(a.model, trust_remote_code=True)
prompt = apply_chat_template(processor, load_config(a.model, trust_remote_code=True), Path(a.prompt_file).read_text(), num_images=1)
t = time.time()
kw = {"repetition_penalty": a.repetition_penalty} if a.repetition_penalty else {}
r = generate(model, processor, prompt, [str(tmp)], max_tokens=a.max_tokens, temperature=0.0, verbose=False, **kw)
text = r if isinstance(r, str) else r.text
Path(a.out).write_text(text)
print(f"input {im.size[0]}x{im.size[1]}, {getattr(r, 'prompt_tokens', '?')} prompt tokens, {getattr(r, 'generation_tokens', '?')} generated, {time.time() - t:.0f}s")
tmp.unlink()
