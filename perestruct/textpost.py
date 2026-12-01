"""Deterministic clean-up of raw OCR output (no language model).

Applied to the output of every recogniser in exactly the same way.
"""
import json
import re
import unicodedata

CYR = "а-яёА-ЯЁ"
LOOKALIKE = "AaBCcEeHKkMmOoPpTXxy"
LAT2CYR = str.maketrans(LOOKALIKE, "АаВСсЕеНКкМмОоРрТХху")
RE_LAT_TOKEN = re.compile(r"[A-Za-z]+")


def fix_homoglyphs(text):
    """OCR engines often emit Latin look-alikes inside Russian text. A run of Latin letters made only
    of visually identical letters is mapped to Cyrillic; runs with any other Latin letter (real Latin
    words) are left alone."""
    def sub(m):
        w = m.group()
        return w.translate(LAT2CYR) if all(ch in LOOKALIKE for ch in w) else w
    return RE_LAT_TOKEN.sub(sub, text)


def join_lines(text):
    """NFC, Latin look-alikes -> Cyrillic, join words hyphenated at a line break when the next line
    starts with a lowercase letter, turn the remaining line breaks into spaces."""
    t = fix_homoglyphs(unicodedata.normalize("NFC", text or ""))
    t = re.sub(rf"([{CYR}])[-­‐]\s*\n\s*([а-яё])", r"\1\2", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_file(input_path, output_path, ocr_types=("title", "plain text")):
    """Write `text_clean` = join_lines(`text`) for every title and text block of a pipeline JSON file."""
    with open(input_path, encoding="utf-8") as f:
        dataset = json.load(f)
    for page in dataset:
        for box in page.get("labels", []):
            if box.get("box_type") in ocr_types:
                box["text_clean"] = join_lines(box.get("text") or "")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    return dataset
