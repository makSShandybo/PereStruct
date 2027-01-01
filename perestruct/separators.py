"""Printed separator rules (horizontal / vertical lines between articles and columns) and pair features
built on them. Classical image processing only: adaptive threshold + morphological opening with long
thin kernels, a few milliseconds per page on CPU.

Lines are returned in page-normalised coordinates, so they can be cached and combined with block boxes.
"""
import cv2
import numpy as np

WORK_W = 2000          # the page is resized to this width before filtering
MIN_LEN_H = 0.035      # minimal length of a horizontal rule, fraction of page width
MIN_LEN_V = 0.030      # minimal length of a vertical rule, fraction of page height
MAX_THICK = 0.006      # rules thicker than this (fraction of the page side) are picture edges, not rules
N_FEATS = 8


def detect_lines(img, boxes=()):
    """img: BGR or grey page; boxes: normalised (x1, y1, x2, y2) of all detected layout blocks. Their
    interiors are erased first, so that text lines and pictures cannot be mistaken for rules: separator
    rules lie between blocks. Returns {"h": [[x1, y1, x2, y2], ...], "v": [...]}, normalised coordinates."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = WORK_W / g.shape[1]
    g = cv2.resize(g, (WORK_W, int(round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    H, W = g.shape
    ink = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 12)
    for x1, y1, x2, y2 in boxes:
        ink[max(0, int(y1 * H)):int(np.ceil(y2 * H)), max(0, int(x1 * W)):int(np.ceil(x2 * W))] = 0
    out = {}
    for key, klen, close, tol in (("h", int(MIN_LEN_H * W), (9, 1), (1, 7)), ("v", int(MIN_LEN_V * H), (1, 9), (3, 1))):
        horizontal = key == "h"
        # tolerate slight skew / broken print: thicken across the line, bridge small gaps along it
        m = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, tol))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, close))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1) if horizontal else (1, klen)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        lines = []
        for x, y, w, h, _a in stats[1:n]:
            length, thick = (w, h) if horizontal else (h, w)
            if length < klen or thick > MAX_THICK * (H if horizontal else W) + 4 or thick * 8 > length:
                continue
            lines.append([x / W, y / H, (x + w) / W, (y + h) / H])
        out[key] = [[round(float(v), 5) for v in l] for l in lines]
    return out


def _arr(lines):
    return np.asarray(lines, dtype=np.float32).reshape(-1, 4)


def pair_features(c1, c2, lines):
    """8 features for an ordered pair of boxes (x1, y1, x2, y2), symmetric in the two boxes.

    0 h_gap_cover   best coverage of the common x-range by a horizontal rule lying in the vertical gap
    1 h_gap_count   number of horizontal rules in that gap covering >= 30 % of the common x-range
    2 v_gap_cover   best coverage of the common y-range by a vertical rule lying in the horizontal gap
    3 v_gap_count   number of vertical rules in that gap covering >= 30 % of the common y-range
    4 h_cross       horizontal rules crossed by the segment joining the box centres
    5 v_cross       vertical rules crossed by that segment
    6 h_long_between  longest horizontal rule (page fraction) between the boxes in y that overlaps their union in x
    7 v_long_between  longest vertical rule between the boxes in x that overlaps their union in y
    """
    f = np.zeros(N_FEATS, dtype=np.float32)
    Hh, Vv = _arr(lines["h"]), _arr(lines["v"])
    ax1, ay1, ax2, ay2 = c1
    bx1, by1, bx2, by2 = c2
    cx1, cy1, cx2, cy2 = (ax1 + ax2) / 2, (ay1 + ay2) / 2, (bx1 + bx2) / 2, (by1 + by2) / 2
    eps = 0.002
    # --- horizontal rules in the vertical gap
    gy1, gy2 = min(ay2, by2) - eps, max(ay1, by1) + eps
    ox1, ox2 = max(ax1, bx1), min(ax2, bx2)
    ux1, ux2 = min(ax1, bx1), max(ax2, bx2)
    if len(Hh) and gy2 > gy1:
        ym = (Hh[:, 1] + Hh[:, 3]) / 2
        inside = (ym >= gy1) & (ym <= gy2)
        if inside.any():
            L = Hh[inside]
            if ox2 > ox1:
                cov = np.clip(np.minimum(L[:, 2], ox2) - np.maximum(L[:, 0], ox1), 0, None) / (ox2 - ox1)
                f[0], f[1] = cov.max(), (cov >= 0.3).sum()
            ov = np.minimum(L[:, 2], ux2) - np.maximum(L[:, 0], ux1) > 0
            if ov.any():
                f[6] = (L[ov, 2] - L[ov, 0]).max()
    # --- vertical rules in the horizontal gap
    gx1, gx2 = min(ax2, bx2) - eps, max(ax1, bx1) + eps
    oy1, oy2 = max(ay1, by1), min(ay2, by2)
    uy1, uy2 = min(ay1, by1), max(ay2, by2)
    if len(Vv) and gx2 > gx1:
        xm = (Vv[:, 0] + Vv[:, 2]) / 2
        inside = (xm >= gx1) & (xm <= gx2)
        if inside.any():
            L = Vv[inside]
            if oy2 > oy1:
                cov = np.clip(np.minimum(L[:, 3], oy2) - np.maximum(L[:, 1], oy1), 0, None) / (oy2 - oy1)
                f[2], f[3] = cov.max(), (cov >= 0.3).sum()
            ov = np.minimum(L[:, 3], uy2) - np.maximum(L[:, 1], uy1) > 0
            if ov.any():
                f[7] = (L[ov, 3] - L[ov, 1]).max()
    # --- rules crossed by the centre-to-centre segment
    if len(Hh) and abs(cy2 - cy1) > 1e-6:
        ym = (Hh[:, 1] + Hh[:, 3]) / 2
        t = (ym - cy1) / (cy2 - cy1)
        x = cx1 + t * (cx2 - cx1)
        f[4] = ((t > 0) & (t < 1) & (x >= Hh[:, 0]) & (x <= Hh[:, 2])).sum()
    if len(Vv) and abs(cx2 - cx1) > 1e-6:
        xm = (Vv[:, 0] + Vv[:, 2]) / 2
        t = (xm - cx1) / (cx2 - cx1)
        y = cy1 + t * (cy2 - cy1)
        f[5] = ((t > 0) & (t < 1) & (y >= Vv[:, 1]) & (y <= Vv[:, 3])).sum()
    return f
