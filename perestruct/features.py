"""Features of a pair of blocks that do not depend on a trained model: geometry of the two boxes and the
text normalisation applied before TF-IDF."""
import string

import nltk
import numpy as np
import pymorphy3
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

for _res in ("stopwords", "punkt", "punkt_tab"):
    nltk.download(_res, quiet=True)

_stop_words = set(stopwords.words("russian"))
_punctuation = set(string.punctuation)
_morph = pymorphy3.MorphAnalyzer()


def geo_features(c1, c2):
    """20 geometric features of two boxes given as (x1, y1, x2, y2) in normalised page coordinates."""
    x1, y1, x1b, y1b = c1
    x2, y2, x2b, y2b = c2
    w1, h1 = x1b - x1, y1b - y1
    w2, h2 = x2b - x2, y2b - y2
    cx1, cy1 = x1 + w1 / 2, y1 + h1 / 2
    cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2
    dx, dy = cx1 - cx2, cy1 - cy2
    return np.array([
        np.sqrt(dx ** 2 + dy ** 2),
        abs(dx) + abs(dy),
        max(abs(dx), abs(dy)),
        abs(dx),
        abs(dy),
        float(cy1 < cy2),
        float(cx1 < cx2),
        float(cx1 > cx2) * 2 + float(cy1 > cy2),
        float(abs(dx) < min(w1, w2) / 2),
        float(abs(dy) < min(h1, h2) / 2),
        w1,
        h1,
        w2,
        h2,
        w1 / (w2 + 1e-8),
        h1 / (h2 + 1e-8),
        abs(w1 * h1 - w2 * h2),
        (w1 * h1) / (w2 * h2 + 1e-8),
        max(0, x2 - x1b) if x2 > x1b else max(0, x1 - x2b),
        max(0, y2 - y1b) if y2 > y1b else max(0, y1 - y2b),
    ], dtype=np.float16)


def preprocess_text(text):
    """Lower-case, tokenise, drop Russian stop words and punctuation, lemmatise."""
    if not text:
        return ""
    words = [w for w in word_tokenize(text.lower()) if w not in _stop_words and w not in _punctuation]
    return " ".join(_morph.parse(w)[0].normal_form if w.isalpha() else w for w in words)
