"""Article assembly: pairwise gradient-boosted classifiers on TF-IDF of the block texts, geometry, a visual
embedding of the crop that covers both blocks (detector backbone) and printed separator rules; average-linkage
clustering; reading order inside an article from a pairwise "i is read before j" model."""
import json
import pickle
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.cluster import AgglomerativeClustering

from . import separators
from .features import geo_features as _geo, preprocess_text
from .visualize import visualize_articles

MODEL_DIR = Path(__file__).resolve().parent / "model"

TEXT_TYPES = ("plain text", "title")
END_PUNCT = ".!?…»\")"


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class PairEmbedder:
    """576-d global-average-pooled output of detector layer 22 on the 1024x1024 union crop of two boxes."""

    def __init__(self, weights, device=None, imgsz=1024, batch=8):
        from doclayout_yolo.nn.tasks import attempt_load_one_weight
        self.device = device or pick_device()
        self.net, _ = attempt_load_one_weight(str(weights))
        self.net.to(self.device).eval()
        self.imgsz, self.batch = imgsz, batch

    @staticmethod
    def union_crop(img, c1, c2, pad=5):
        h, w = img.shape[:2]
        b1 = [int(c1[0] * w), int(c1[1] * h), int(c1[2] * w), int(c1[3] * h)]
        b2 = [int(c2[0] * w), int(c2[1] * h), int(c2[2] * w), int(c2[3] * h)]
        x0, y0 = max(0, min(b1[0], b2[0])), max(0, min(b1[1], b2[1]))
        x1, y1 = min(w, max(b1[2], b2[2])), min(h, max(b1[3], b2[3]))
        return img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]

    @torch.no_grad()
    def __call__(self, img, coord_pairs):
        out = np.zeros((len(coord_pairs), 576), dtype=np.float32)
        for s in range(0, len(coord_pairs), self.batch):
            rois = [self.union_crop(img, a, b) for a, b in coord_pairs[s:s + self.batch]]
            ok = [k for k, r in enumerate(rois) if r.size and r.shape[0] >= 10 and r.shape[1] >= 10]
            if not ok:
                continue
            x = np.stack([cv2.resize(rois[k], (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)[..., ::-1]
                          .transpose(2, 0, 1) for k in ok])
            x = torch.from_numpy(np.ascontiguousarray(x)).to(self.device).float() / 255.0
            e = torch.stack(self.net(x, augment=False, visualize=False, embed=[22]))
            out[[s + k for k in ok]] = e.float().cpu().numpy()
        return out


def _text_cues(a, b):
    """Continuity of the text across the block boundary a -> b (same as experiments/assembly/reading_order.py)."""
    ta, tb = (a.get("text_clean") or "").strip(), (b.get("text_clean") or "").strip()
    la, fb = ta[-1:] or " ", tb[:1] or " "
    return np.array([la == "-", la in END_PUNCT, la.isalpha(), la in ",;:", fb.islower(), fb.isupper(), fb.isdigit(),
                     fb in "—-«\"", a["box_type"] == "title", b["box_type"] == "title",
                     len(ta) / 1000.0, len(tb) / 1000.0], dtype=np.float32)


class ArticleAssembler:
    def __init__(self, threshold=0.55, visual=True, sep=True, order_model=True, model_dir=MODEL_DIR, device=None):
        """Defaults are the configuration selected on the validation pages of split: detector embedding
        + separator-rule features, threshold 0.55 (0.50 for visual without separator features).
        order_model: order blocks inside an article with the pairwise model (needs visual and sep);
        otherwise blocks are sorted top to bottom, left to right."""
        self.threshold, self.visual, self.sep = threshold, visual, sep
        tag = ("visual" if visual else "novisual") + ("_sep" if sep else "")
        model_dir = Path(model_dir)
        self.order = pickle.load(open(model_dir / "order_visual_sep.pkl", "rb")) if order_model and visual and sep else None
        self.models = {k: pickle.load(open(model_dir / f"{k}_{tag}_model.pkl", "rb")) for k in ("text", "title")}
        self.vecs = {k: pickle.load(open(model_dir / f"{k}_vectorizer.pkl", "rb")) for k in ("text", "title")}
        self.embedder = PairEmbedder(model_dir / "layout_detector.pt", device) if visual else None

    def link_probabilities(self, page):
        """Blocks used for assembly and the symmetric matrix of link probabilities."""
        blocks = [b for b in page.get("labels", [])
                  if b.get("box_type") in TEXT_TYPES and (b.get("text_clean") or "").strip()]
        n = len(blocks)
        P = np.eye(n, dtype=np.float32)
        if n < 2:
            return blocks, P
        coords = [tuple(float(b["box_coord"][k]) for k in ("x1", "y1", "x2", "y2")) for b in blocks]
        is_title = [b["box_type"] == "title" for b in blocks]
        texts = [preprocess_text(b["text_clean"]) for b in blocks]
        pairs = list(combinations(range(n), 2))
        emb = np.zeros((len(pairs), 576), dtype=np.float32)
        lines = None
        if self.visual or self.sep:
            img = cv2.imread(str(page["img_path"]))
            if img is None:
                raise FileNotFoundError(page["img_path"])
            if self.visual:
                emb = self.embedder(img, [(coords[i], coords[j]) for i, j in pairs])
            if self.sep:   # rules are searched outside all layout boxes of the page, not only text ones
                lines = separators.detect_lines(img, [tuple(float(b["box_coord"][k]) for k in ("x1", "y1", "x2", "y2"))
                                                      for b in page.get("labels", [])])
        self._ctx = {"coords": coords, "texts": texts, "lines": lines,
                     "emb": {p: emb[r] for r, p in enumerate(pairs)}, "pos": {id(b): k for k, b in enumerate(blocks)}}
        for kind in ("text", "title"):
            rows = [r for r, (i, j) in enumerate(pairs) if (not is_title[i] and not is_title[j]) == (kind == "text")]
            if not rows:
                continue
            tfidf = self.vecs[kind].transform(texts).tocsr().astype(np.float32)
            dense = []
            for r in rows:
                i, j = pairs[r]
                parts = [np.array(coords[i] + coords[j], dtype=np.float32), _geo(coords[i], coords[j]).astype(np.float32)]
                if self.sep:
                    parts.append(separators.pair_features(coords[i], coords[j], lines))
                if kind == "title":
                    parts.append(np.array([is_title[i], is_title[j]], dtype=np.float32))
                parts.append(emb[r])
                dense.append(np.concatenate(parts))
            X = sp.hstack([tfidf[[pairs[r][0] for r in rows]], tfidf[[pairs[r][1] for r in rows]],
                           sp.csr_matrix(np.vstack(dense))], format="csr", dtype=np.float32)
            for r, p in zip(rows, self.models[kind].predict_proba(X)[:, 1]):
                i, j = pairs[r]
                P[i, j] = P[j, i] = p
        return blocks, P

    def read_order(self, art):
        """Blocks of one article in reading order: sorted by the number of pairwise "read before" wins."""
        if self.order is None or len(art) < 2:
            return sorted(art, key=lambda b: (b["box_coord"]["y1"], b["box_coord"]["x1"]))
        c = self._ctx
        ks = [c["pos"][id(b)] for b in art]
        blk = dict(zip(ks, art))
        pairs = [(i, j) for i in ks for j in ks if i != j]
        tfidf = self.order["vec"].transform([c["texts"][k] for k in ks]).tocsr().astype(np.float32)
        row = {k: r for r, k in enumerate(ks)}
        dense = [np.concatenate([np.array(c["coords"][i] + c["coords"][j], dtype=np.float32),
                                 _geo(c["coords"][i], c["coords"][j]).astype(np.float32),
                                 _text_cues(blk[i], blk[j]), _text_cues(blk[j], blk[i]),
                                 separators.pair_features(c["coords"][i], c["coords"][j], c["lines"]),
                                 c["emb"][(min(i, j), max(i, j))]]) for i, j in pairs]
        X = sp.hstack([tfidf[[row[i] for i, _ in pairs]], tfidf[[row[j] for _, j in pairs]],
                       sp.csr_matrix(np.vstack(dense))], format="csr", dtype=np.float32)
        P = dict(zip(pairs, self.order["model"].predict_proba(X)[:, 1]))
        wins = {k: 0.0 for k in ks}
        for i, j in combinations(ks, 2):
            s = 0.5 * (P[(i, j)] + 1.0 - P[(j, i)])
            wins[i] += s
            wins[j] += 1.0 - s
        return [blk[k] for k in sorted(ks, key=lambda k: -wins[k])]

    def assemble_page(self, page):
        """Writes `article_id` and `order` (position inside the article) into the page's text blocks;
        returns articles as lists of blocks in reading order."""
        blocks, P = self.link_probabilities(page)
        if not blocks:
            return []
        if len(blocks) == 1:
            labels = np.zeros(1, dtype=int)
        else:
            labels = AgglomerativeClustering(metric="precomputed", linkage="average", n_clusters=None,
                                             distance_threshold=1.0 - self.threshold).fit_predict(1.0 - P)
        groups = {}
        for b, c in zip(blocks, labels):
            groups.setdefault(int(c), []).append(b)
        articles = sorted(groups.values(), key=lambda a: min(b["box_coord"]["y1"] for b in a))
        articles = [self.read_order(art) for art in articles]
        for new_id, art in enumerate(articles):
            for k, b in enumerate(art):
                b["article_id"], b["order"] = new_id, k
        return articles

    def process_file(self, input_json_path, output_json_path, viz_output_dir=None):
        dataset = json.load(open(input_json_path, encoding="utf-8"))
        for k, page in enumerate(dataset):
            articles = self.assemble_page(page)
            if viz_output_dir and articles and Path(page["img_path"]).exists():
                Path(viz_output_dir).mkdir(parents=True, exist_ok=True)
                view = [[{"index": b["index"], "box_type": b["box_type"],
                          "coords": tuple(b["box_coord"][c] for c in ("x1", "y1", "x2", "y2"))} for b in a] for a in articles]
                visualize_articles(view, page["img_path"],
                                   Path(viz_output_dir) / f"{Path(page['img_path']).stem}_articles.png")
            print(f"Assembled {k + 1}/{len(dataset)} pages: {len(articles)} articles")
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        return dataset
