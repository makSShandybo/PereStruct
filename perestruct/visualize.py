"""Picture of a page with its assembled articles."""
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def visualize_articles(articles, img_path_full, output_path, max_width=1200):
    """Generates a visualization of assembled articles on the page image."""
    if not articles or not img_path_full or not Path(img_path_full).exists():
        return

    img = Image.open(img_path_full).convert("RGB")
    orig_w, orig_h = img.size

    scale = 1.0
    if orig_w > max_width:
        scale = max_width / orig_w
        img = img.resize(
            (int(orig_w * scale), int(orig_h * scale)), Image.Resampling.LANCZOS
        )

    draw = ImageDraw.Draw(img)
    palette = [
        "#FF5733",
        "#33FF57",
        "#3357FF",
        "#F333FF",
        "#FF33A8",
        "#33FFF5",
        "#F5FF33",
        "#FF8C33",
    ]
    colors = {i: palette[i % len(palette)] for i in range(len(articles))}

    font_size = max(10, int(img.width / 60))
    font = ImageFont.load_default()
    for path in ["Arial.ttf", "DejaVuSans.ttf"]:
        try:
            font = ImageFont.truetype(path, font_size)
            break
        except OSError:
            continue

    article_font_size = max(14, int(img.width / 40))
    article_font = None
    for path in ["Arial.ttf", "DejaVuSans.ttf"]:
        try:
            article_font = ImageFont.truetype(path, article_font_size)
            break
        except OSError:
            continue
    if article_font is None:
        article_font = font

    for art_id, blocks in enumerate(articles):
        color = colors[art_id]
        rgb = tuple(int(color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
        article_num = art_id + 1

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        o_draw = ImageDraw.Draw(overlay)

        for b in blocks:
            x1 = int(b["coords"][0] * orig_w * scale)
            y1 = int(b["coords"][1] * orig_h * scale)
            x2 = int(b["coords"][2] * orig_w * scale)
            y2 = int(b["coords"][3] * orig_h * scale)
            o_draw.rectangle([x1, y1, x2, y2], fill=(*rgb, 40))

        img = Image.alpha_composite(img.convert("RGBA"), overlay)
        draw = ImageDraw.Draw(img)

        for b in blocks:
            x1 = int(b["coords"][0] * orig_w * scale)
            y1 = int(b["coords"][1] * orig_h * scale)
            x2 = int(b["coords"][2] * orig_w * scale)
            y2 = int(b["coords"][3] * orig_h * scale)

            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            b_type = b.get("box_type", "plain text")
            t_short = "T" if b_type == "title" else "P"
            block_lbl = f"{t_short}#{b['index']}"

            bbox = draw.textbbox((x1, y1 - font_size - 2), block_lbl, font=font)
            draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], fill="black")
            draw.text((x1, y1 - font_size - 2), block_lbl, fill="white", font=font)

            num_text = str(article_num)
            num_bbox = draw.textbbox((0, 0), num_text, font=article_font)
            num_w = num_bbox[2] - num_bbox[0]
            num_h = num_bbox[3] - num_bbox[1]

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            pos_x = cx - num_w // 2
            pos_y = cy - num_h // 2

            padding = 4
            bg_box = [
                pos_x - padding,
                pos_y - padding,
                pos_x + num_w + padding,
                pos_y + num_h + padding,
            ]
            draw.rectangle(bg_box, fill=(*rgb, 200))
            draw.rectangle(bg_box, outline="white", width=1)
            draw.text((pos_x, pos_y), num_text, fill="white", font=article_font)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    img.save(output_path, optimize=True, quality=85)
