import argparse
import importlib.util
import os
import struct
import subprocess
import sys
import zlib


def _bootstrap():
    """Install the two core packages automatically if they are missing."""
    need = [pip for mod, pip in (("numpy", "numpy"), ("PIL", "pillow")) if importlib.util.find_spec(mod) is None]
    if need:
        print("Installing missing packages: " + ", ".join(need))
        cmd = [sys.executable, "-m", "pip", "install", *need]
        if subprocess.call(cmd) != 0 and sys.platform != "win32":
            subprocess.check_call(cmd + ["--break-system-packages"])


_bootstrap()

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
except Exception:
    cv2 = None

Image.MAX_IMAGE_PIXELS = None

NORM, MUL, SCRN, LLIT = b"norm", b"mul ", b"scrn", b"lLit"


# layers and groups (lists always run from bottom to top)
class Layer:
    def __init__(self, name, rgb, alpha=None, blend=NORM, opacity=100, visible=True):
        self.name = name
        self.rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = self.rgb.shape[:2]
        if alpha is None:
            self.alpha = np.full((h, w), 255, np.uint8)
        else:
            a = np.asarray(alpha)
            if a.dtype != np.uint8:
                a = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
            self.alpha = np.ascontiguousarray(a)
        self.blend, self.opacity, self.visible = blend, opacity, visible


class Group:
    def __init__(self, name, children, visible=True, opened=True):
        self.name, self.children, self.visible, self.opened = name, children, visible, opened

#  psd writer (adobe format v1, RGB 8-bit, per-layer alpha channel)
def _pascal(name):
    b = name.encode("latin-1", "replace")[:255]
    s = bytes([len(b)]) + b
    return s + b"\0" * (-len(s) % 4)


def _block(key, data):
    data += b"\0" * (-len(data) % 4)
    return b"8BIM" + key + struct.pack(">I", len(data)) + data


def _record(name, bounds, lens, blend, opacity, visible, blocks):
    r = struct.pack(">iiii", *bounds) + struct.pack(">H", 4)
    for cid, n in zip((0, 1, 2, -1), lens):
        r += struct.pack(">hI", cid, n)
    flags = 0x08 | (0 if visible else 0x02)
    r += b"8BIM" + blend + struct.pack(">BBBB", int(round(opacity * 2.55)), 0, flags, 0)
    uni = struct.pack(">I", len(name)) + name.encode("utf-16-be")
    extra = struct.pack(">II", 0, 0) + _pascal(name) + _block(b"luni", uni) + b"".join(blocks)
    return r + struct.pack(">I", len(extra)) + extra


def _chan(arr, compress):
    raw = np.ascontiguousarray(arr).tobytes()
    return struct.pack(">H", 2) + zlib.compress(raw, 6) if compress else struct.pack(">H", 0) + raw


def _group_rec(name, kind, visible):
    # kind: 1 = open folder, 2 = closed folder, 3 = end-of-folder divider
    data = struct.pack(">I", kind) + (b"8BIM" + b"pass" if kind != 3 else b"")
    blend = NORM if kind == 3 else b"pass"
    rec = _record(name, (0, 0, 0, 0), [2] * 4, blend, 100, visible, [_block(b"lsct", data)])
    return rec, struct.pack(">H", 0) * 4


def _layer_rec(L, compress):
    ys = np.flatnonzero(L.alpha.any(1))
    xs = np.flatnonzero(L.alpha.any(0))
    if len(ys) == 0:
        return None
    t, b, l, r = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    rgb, a = L.rgb[t:b, l:r], L.alpha[t:b, l:r]
    ch = [_chan(rgb[..., i], compress) for i in range(3)] + [_chan(a, compress)]
    rec = _record(L.name, (t, l, b, r), [len(c) for c in ch], L.blend, L.opacity, L.visible, [])
    return rec, b"".join(ch)


def _flatten(items, compress, recs):
    for it in items:
        if isinstance(it, Group):
            recs.append(_group_rec("</Layer group>", 3, True))
            _flatten(it.children, compress, recs)
            recs.append(_group_rec(it.name, 1 if it.opened else 2, it.visible))
        else:
            r = _layer_rec(it, compress)
            if r:
                recs.append(r)


def write_psd(path, canvas, items, compress=True):
    h, w = canvas.shape[:2]
    if max(h, w) > 30000:
        raise ValueError("Image too large for the PSD format (max 30000 px per side).")
    recs = []
    _flatten(items, compress, recs)
    li = struct.pack(">h", len(recs)) + b"".join(r for r, _ in recs) + b"".join(d for _, d in recs)
    li += b"\0" * (len(li) % 2)
    lm = struct.pack(">I", len(li)) + li + struct.pack(">I", 0)
    with open(path, "wb") as f:
        f.write(b"8BPS" + struct.pack(">H", 1) + b"\0" * 6 + struct.pack(">HIIHH", 3, h, w, 8, 3))
        f.write(struct.pack(">I", 0))          # color mode data
        f.write(struct.pack(">I", 0))          # image resources
        f.write(struct.pack(">I", len(lm)) + lm)
        f.write(struct.pack(">H", 0))          # uncompressed composite
        f.write(np.ascontiguousarray(canvas.transpose(2, 0, 1)).tobytes())


def composite(items, h, w):
    """Flatten the layers the way Photoshop would (normal / multiply / screen / linear light)."""
    out = np.full((h, w, 3), 255, np.float32)

    def run(lst):
        nonlocal out
        for it in lst:
            if isinstance(it, Group):
                if it.visible:
                    run(it.children)
                continue
            if not it.visible:
                continue
            s = it.rgb.astype(np.float32)
            a = (it.alpha.astype(np.float32) / 255 * it.opacity / 100)[..., None]
            if it.blend == MUL:
                bl = out * s / 255
            elif it.blend == SCRN:
                bl = 255 - (255 - out) * (255 - s) / 255
            elif it.blend == LLIT:
                bl = np.clip(out + 2 * s - 255, 0, 255)
            else:
                bl = s
            out = out * (1 - a) + bl * a

    run(items)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


#  Decomposition methods
def _lum(img):
    f = img.astype(np.float32)
    return (f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114) / 255.0


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _stick_break(ws):
    """Weights (top to bottom, summing to 1) -> alphas to stack with 'normal' so that the
    layers cover exactly those weights. The sum of the layers rebuilds the photo with no holes."""
    covered = np.zeros_like(ws[0])
    out = []
    for w in ws:
        rem = 1 - covered
        out.append(np.where(rem > 1e-5, np.clip(w / np.maximum(rem, 1e-5), 0, 1), 0))
        covered = covered + w
    return out


def m_tones(img, **_):
    L = _lum(img)
    sh = 1 - _smooth(L, 0.15, 0.50)
    hi = _smooth(L, 0.50, 0.85)
    mid = np.clip(1 - sh - hi, 0, 1)
    a_hi, a_mid, a_sh = _stick_break([hi, mid, sh])
    return [Layer("Shadows", img, a_sh), Layer("Midtones", img, a_mid), Layer("Highlights", img, a_hi)]


def _kmeans(x, k):
    try:
        from sklearn.cluster import KMeans
        return KMeans(k, n_init=3, random_state=0).fit(x).cluster_centers_.astype(np.float32)
    except Exception:
        pass
    rng = np.random.default_rng(0)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(25):
        lab = (-2 * x @ c.T + (c ** 2).sum(1)).argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def _label_stats(img, labels, k):
    px = img.reshape(-1, 3)
    cnt = np.bincount(labels.ravel(), minlength=k)
    mean = np.stack([np.bincount(labels.ravel(), weights=px[:, c], minlength=k) for c in range(3)], 1)
    return mean / np.maximum(cnt, 1)[:, None], cnt


def m_colors(img, k=6, flat_colors=False, smooth=5, **_):
    h, w = img.shape[:2]
    feat = (cv2.cvtColor(img, cv2.COLOR_RGB2LAB) if cv2 is not None else img).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(0)
    sample = feat[rng.choice(len(feat), min(60000, len(feat)), replace=False)]
    k = max(2, min(int(k), 32, len(np.unique(sample, axis=0))))
    cen = _kmeans(sample, k)
    labels = np.empty(len(feat), np.uint8)
    c2 = (cen ** 2).sum(1)
    for s in range(0, len(feat), 200000):
        labels[s:s + 200000] = (-2 * feat[s:s + 200000] @ cen.T + c2).argmin(1)
    labels = labels.reshape(h, w)
    mean, _c = _label_stats(img, labels, k)
    order = np.argsort(mean @ np.array([0.299, 0.587, 0.114]))       # darkest to lightest
    remap = np.empty(k, np.uint8)
    remap[order] = np.arange(k)
    labels = remap[labels]
    if smooth and cv2 is not None:
        labels = cv2.medianBlur(labels, smooth if smooth % 2 else smooth + 1)   # removes speckles
    mean, cnt = _label_stats(img, labels, k)
    out = []
    for j in range(k):
        if cnt[j] == 0:
            continue
        col = tuple(int(v) for v in np.clip(mean[j] + 0.5, 0, 255))
        rgb = np.full(img.shape, col, np.uint8) if flat_colors else img
        name = "Color %d #%02X%02X%02X (%d%%)" % (j + 1, *col, round(100 * cnt[j] / labels.size))
        out.append(Layer(name, rgb, (labels == j).astype(np.uint8) * 255))
    return out


def _subject_alpha(img, rect=None):
    h, w = img.shape[:2]
    try:
        from rembg import remove
        return np.asarray(remove(Image.fromarray(img)).convert("RGBA"))[..., 3].astype(np.float32) / 255
    except Exception:
        pass
    if cv2 is None:
        return None
    sc = min(1.0, 800 / max(h, w))
    small = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    rx, ry, rw, rh = rect or (0.06, 0.06, 0.88, 0.88)
    r = (int(rx * sw), int(ry * sh), max(1, int(rw * sw)), max(1, int(rh * sh)))
    mask = np.zeros((sh, sw), np.uint8)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, r,
                np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 6, cv2.GC_INIT_WITH_RECT)
    m = ((mask == 1) | (mask == 3)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.GaussianBlur(m, (0, 0), 1.2), 0, 1)


def m_subject(img, rect=None, **_):
    a = _subject_alpha(img, rect)
    if a is None:
        return None
    return [Layer("Background", img), Layer("Subject", img, a)]


def m_edges(img, **_):
    g = np.asarray(Image.fromarray(img).convert("L"))
    if cv2 is not None:
        e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.0), 50, 150)
        e = cv2.GaussianBlur(e, (0, 0), 0.7)
    else:
        e = np.asarray(ImageOps.autocontrast(Image.fromarray(g).filter(ImageFilter.FIND_EDGES)))
    return [Layer("Photo", img), Layer("Lines", np.zeros_like(img), e, blend=MUL)]


def m_channels(img, **_):
    out = [Layer("Black", np.zeros_like(img))]
    for i, n in enumerate(("Red", "Green", "Blue")):
        c = np.zeros_like(img)
        c[..., i] = img[..., i]
        out.append(Layer(n, c, blend=SCRN))
    return out


def m_frequency(img, radius=None, **_):
    h, w = img.shape[:2]
    radius = radius or max(2.0, max(h, w) / 250)
    low = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius)))
    high = np.clip((img.astype(np.float32) - low) / 2 + 128, 0, 255).astype(np.uint8)
    return [Layer("Color (low frequencies)", low), Layer("Texture (high frequencies)", high, blend=LLIT)]


METHODS = {
    "subject": ("Subject & background", m_subject),
    "tones": ("Tones", m_tones),
    "colors": ("Colors", m_colors),
    "edges": ("Lines", m_edges),
    "channels": ("RGB channels", m_channels),
    "frequency": ("Frequencies", m_frequency),
}
STANDALONE = {"channels", "frequency"}


def parse_methods(s):
    ms = []
    for m in (s or "flat").lower().replace(" ", "").split(","):
        if m == "all":
            ms += ["subject", "tones", "colors", "edges"]
        elif m == "flat" or m in METHODS:
            ms.append(m)
        else:
            raise ValueError("Unknown method: %s" % m)
    ms = [m for i, m in enumerate(ms) if m not in ms[:i]]
    if "flat" in ms and len(ms) > 1:
        ms.remove("flat")
    if len(ms) > 1 and STANDALONE & set(ms):
        raise ValueError("'channels' and 'frequency' must be used on their own.")
    return ms


def build_items(img, methods, with_original=True, **opts):
    """Returns (layers bottom to top, notes)."""
    notes = []
    if methods == ["flat"]:
        return [Layer("Photo", img)], notes
    groups = []
    for m in methods:
        title, fn = METHODS[m]
        layers = fn(img, **opts)
        if layers is None:
            notes.append("'%s' skipped: needs opencv-python (pip install opencv-python) or rembg." % m)
            continue
        groups.append((title, layers))
    items = []
    if with_original:
        items.append(Layer("Original (hidden)", img, visible=False))
    if len(groups) == 1:
        items += groups[0][1]
    else:
        gs = [Group(t, ls, visible=(i == 0), opened=(i == 0)) for i, (t, ls) in enumerate(groups)]
        items += gs[::-1]          # the first group ends up on top of the layers panel
    return items, notes


#  image replacement
def _load_rgba(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGBA"))


def _need_cv2():
    if cv2 is None:
        raise RuntimeError("Replacing an image needs opencv-python:  pip install opencv-python")


def _nms(cands, max_matches):
    cands.sort(key=lambda c: -c[0])
    keep = []
    for sc, x, y, w, h in cands:
        ok = True
        for _, X, Y, W, H in keep:
            iw = min(x + w, X + W) - max(x, X)
            ih = min(y + h, Y + H) - max(y, Y)
            if iw > 0 and ih > 0 and iw * ih / min(w * h, W * H) > 0.4:
                ok = False
                break
        if ok:
            keep.append((sc, x, y, w, h))
            if len(keep) >= max_matches:
                break
    return keep


def _match_template(g, tg, threshold, max_matches):
    """Multi-scale template matching. g, tg = grayscale. Returns ([(score,x,y,w,h)], best score)."""
    th, tw = tg.shape
    gh, gw = g.shape
    smax = min(gw / tw, gh / th, 8.0)
    s = max(14.0 / min(tw, th), 0.04)
    cands, best = [], -1.0
    while s <= smax:
        size = (max(1, round(tw * s)), max(1, round(th * s)))
        if 12 <= size[0] <= gw and 12 <= size[1] <= gh:
            t = cv2.resize(tg, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            if t.std() > 2:
                res = np.nan_to_num(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED), nan=0.0, posinf=0.0, neginf=0.0)
                best = max(best, float(res.max()))
                ys, xs = np.where(res >= threshold)
                if len(ys) > 300:
                    top = np.argsort(res[ys, xs])[-300:]
                    ys, xs = ys[top], xs[top]
                cands += [(float(res[y, x]), int(x), int(y), size[0], size[1]) for y, x in zip(ys, xs)]
        s *= 1.1
    return _nms(cands, max_matches), best


def _match_sift(g, tg, max_inst=8):
    """Plan B for rotated / perspective copies: SIFT + homography. Returns [(score, H template->g)]."""
    try:
        sift = cv2.SIFT_create()
    except Exception:
        return []
    kt, dt = sift.detectAndCompute(tg, None)
    ki, di = sift.detectAndCompute(g, None)
    if dt is None or di is None or len(kt) < 8 or len(ki) < 8:
        return []
    th, tw = tg.shape
    corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
    bf, alive, out = cv2.BFMatcher(), np.ones(len(ki), bool), []
    for _ in range(max_inst):
        idx = np.flatnonzero(alive)
        if len(idx) < 8:
            break
        pairs = [p for p in bf.knnMatch(dt, di[idx], k=2) if len(p) == 2]
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            break
        src = np.float32([kt[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([ki[idx[m.trainIdx]].pt for m in good]).reshape(-1, 1, 2)
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if Hm is None or int(inl.sum()) < 8:
            break
        quad = cv2.perspectiveTransform(corners, Hm).reshape(4, 2).astype(np.float32)
        if cv2.isContourConvex(quad) and 100 < cv2.contourArea(quad) < 1.5 * g.shape[0] * g.shape[1]:
            out.append((min(1.0, float(inl.sum()) / 25), Hm))
        alive[[idx[good[i].trainIdx] for i in range(len(good)) if inl[i]]] = False
    return out


def find_matches(img, tpl, threshold=0.62, max_matches=30):
    """Look for tpl (RGBA) inside img (RGB). Returns ([{'H','score','how'}], best similarity).
    H maps template pixel coordinates to image coordinates."""
    _need_cv2()
    H, W = img.shape[:2]
    ds = min(1.0, 1600 / max(H, W))
    small = cv2.resize(img, (max(1, round(W * ds)), max(1, round(H * ds))), interpolation=cv2.INTER_AREA) if ds < 1 else img
    a = tpl[..., 3:4].astype(np.float32) / 255
    t = (tpl[..., :3] * a + 128 * (1 - a)).astype(np.uint8)       # transparent -> neutral gray
    tg = cv2.cvtColor(t, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), 0.7)
    th, tw = tg.shape
    boxes, best = _match_template(g, tg, threshold, max_matches)
    res = []
    for sc, x, y, w, h in boxes:
        Hm = np.array([[w / tw / ds, 0, x / ds], [0, h / th / ds, y / ds], [0, 0, 1]], np.float64)
        res.append({"H": Hm, "score": sc, "how": "template"})
    if not res:
        for sc, Hs in _match_sift(g, tg):
            res.append({"H": np.diag([1 / ds, 1 / ds, 1.0]) @ Hs, "score": sc, "how": "sift"})
            best = max(best, sc)
    return res, best


def apply_replacements(img, pairs, threshold=0.62, stretch=False, clean=True, log=print):
    """pairs = [(image to find, new image)]. Returns the list of layers (Cleanup / New image)."""
    _need_cv2()
    Hh, Ww = img.shape[:2]
    cleaned = img.copy() if clean else None
    layers, n = [], 0
    for old_p, new_p in pairs:
        tpl, new = _load_rgba(old_p), _load_rgba(new_p)
        ms, best = find_matches(img, tpl, threshold)
        if not ms:
            log("  ! '%s' not found (best similarity %.2f, threshold %.2f): try lowering the threshold."
                % (os.path.basename(old_p), max(best, 0), threshold))
            continue
        th, tw = tpl.shape[:2]
        nh, nw = new.shape[:2]
        fx, fy = (tw / nw, th / nh) if stretch else (min(tw / nw, th / nh),) * 2
        T = np.array([[fx, 0, (tw - nw * fx) / 2], [0, fy, (th - nh * fy) / 2], [0, 0, 1]], np.float64)
        corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]).reshape(-1, 1, 2)
        for m in ms:
            n += 1
            Hm = m["H"]
            quad = cv2.perspectiveTransform(corners, Hm).reshape(4, 2)
            log("  found #%d  similarity %.2f (%s)" % (n, m["score"], m["how"]))
            # 1) area of the old logo (+ margin) -> Cleanup layer
            if tpl[..., 3].min() < 250:
                mask = (cv2.warpPerspective(tpl[..., 3], Hm, (Ww, Hh)) > 20).astype(np.uint8)
            else:
                mask = np.zeros((Hh, Ww), np.uint8)
                cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 1)
            k = max(2, int(0.03 * min(np.ptp(quad[:, 0]), np.ptp(quad[:, 1]))))
            mask = cv2.dilate(mask, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
            if clean and len(rows):
                y0, y1 = max(0, rows[0] - 8), min(Hh, rows[-1] + 9)
                x0, x1 = max(0, cols[0] - 8), min(Ww, cols[-1] + 9)
                roi = cv2.cvtColor(cleaned[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
                fixed = cv2.inpaint(roi, mask[y0:y1, x0:x1] * 255, 3, cv2.INPAINT_TELEA)
                cleaned[y0:y1, x0:x1] = cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB)
                al = np.zeros((Hh, Ww), np.uint8)
                soft = cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32) * 255, (0, 0), 1.0)
                al[y0:y1, x0:x1] = np.clip(soft, 0, 255).astype(np.uint8)
                layers.append(Layer("Cleanup %d" % n, cleaned, al))
            # 2) the new image, warped onto the same area -> New image layer
            Hn = Hm @ T
            r = float(np.sqrt(abs(np.linalg.det(Hn[:2, :2]))))
            src = new.astype(np.float32)
            src[..., :3] *= src[..., 3:4] / 255                          # premultiplied alpha
            if r < 0.8:
                rw, rh = max(1, round(nw * r)), max(1, round(nh * r))
                src = cv2.resize(src, (rw, rh), interpolation=cv2.INTER_AREA)
                Hn = Hn @ np.diag([nw / rw, nh / rh, 1.0])
            sh_, sw_ = src.shape[:2]
            qn = cv2.perspectiveTransform(np.float32([[0, 0], [sw_, 0], [sw_, sh_], [0, sh_]]).reshape(-1, 1, 2), Hn).reshape(4, 2)
            x0, x1 = max(0, int(np.floor(qn[:, 0].min())) - 2), min(Ww, int(np.ceil(qn[:, 0].max())) + 2)
            y0, y1 = max(0, int(np.floor(qn[:, 1].min())) - 2), min(Hh, int(np.ceil(qn[:, 1].max())) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            Tr = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
            wp = cv2.warpPerspective(src, Tr @ Hn, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            a = np.clip(wp[..., 3], 0, 255)
            rgb = np.zeros((Hh, Ww, 3), np.uint8)
            alpha = np.zeros((Hh, Ww), np.uint8)
            rgb[y0:y1, x0:x1] = np.clip(wp[..., :3] / np.maximum(a[..., None] / 255, 1e-4), 0, 255).astype(np.uint8)
            alpha[y0:y1, x0:x1] = (a + 0.5).astype(np.uint8)
            layers.append(Layer("New image %d" % n, rgb, alpha))
    return layers


#  Converting a file
def load_image(path):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    return np.asarray(im.convert("RGB"))


def convert(path, out=None, method="flat", k=6, flat_colors=False, radius=None, rect=None,
            with_original=True, compress=True, max_side=None, log=print,
            replace=None, threshold=0.62, stretch=False, clean=True):
    methods = parse_methods(method)
    img = load_image(path)
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = np.asarray(Image.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s)), Image.LANCZOS))
    out = out or os.path.splitext(path)[0] + ".psd"
    if os.path.abspath(out) == os.path.abspath(path):          # never overwrite the source file
        out = os.path.splitext(path)[0] + "_edited.psd"
    if replace:
        if methods != ["flat"]:
            log("  ! the split method is ignored when replacing an image")
        layers = apply_replacements(img, replace, threshold, stretch, clean, log)
        if not layers:
            raise RuntimeError("Nothing was replaced.")
        items = [Layer("Photo", img), Group("Replacements", layers)]
        notes = []
        canvas = composite(items, *img.shape[:2])
    else:
        items, notes = build_items(img, methods, with_original, k=k, flat_colors=flat_colors, radius=radius, rect=rect)
        canvas = img if methods == ["flat"] else composite(items, *img.shape[:2])
    write_psd(out, canvas, items, compress)
    for n in notes:
        log("  ! " + n)
    return out, items


def _count(items):
    return sum(_count(i.children) if isinstance(i, Group) else 1 for i in items)


#  interface (tkinter)
def run_gui():
    import json
    import queue
    import threading
    import tkinter as tk
    from tkinter import filedialog, ttk
    from tkinter import font as tkfont

    if sys.platform == "win32":                       # crisp text on high-DPI screens
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    LIGHT = dict(bg="#F4F5F7", card="#FFFFFF", border="#E3E5EA", text="#1B1F27", muted="#6B7280",
                 accent="#4F46E5", hover="#4338CA", on_accent="#FFFFFF", tile_sel="#EEF2FF",
                 field="#F3F4F6", off="#CBD5E1", ok="#15803D", err="#DC2626", warn="#B45309",
                 disabled="#A5A8F0")
    DARK = dict(bg="#0E1014", card="#171A21", border="#262B36", text="#E8EAF0", muted="#8B93A3",
                accent="#6366F1", hover="#818CF8", on_accent="#FFFFFF", tile_sel="#1F2347",
                field="#1D212B", off="#3A4150", ok="#4ADE80", err="#F87171", warn="#FBBF24",
                disabled="#3C3F73")
    MODES = [("flat", "PSD only", "One editable layer"),
             ("all", "Everything", "Subject, tones, colors, lines"),
             ("subject", "Subject", "Cut-out + background"),
             ("tones", "Tones", "Shadows, mids, highlights"),
             ("colors", "Colors", "One layer per color"),
             ("channels", "Channels", "Red, green, blue"),
             ("frequency", "Frequencies", "Color + texture"),
             ("edges", "Lines", "Outlines layer"),
             ("replace", "Replace logo", "Find a logo or image anywhere and swap it")]
    IMGTYPES = [("Images", "*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp *.psd"), ("All files", "*.*")]
    cfg_path = os.path.join(os.path.expanduser("~"), ".psd_maker_gui.json")

    def load_dark():
        try:
            with open(cfg_path, encoding="utf-8") as fh:
                return json.load(fh).get("theme") == "dark"
        except Exception:
            return False

    def save_dark(dark):
        try:
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump({"theme": "dark" if dark else "light"}, fh)
        except Exception:
            pass

    root = tk.Tk()
    root.title("PSD Maker")
    sc = max(1.0, root.winfo_fpixels("1i") / 96.0)

    def S(v):
        return int(round(v * sc))

    fams = set(tkfont.families(root))
    FAM = next((f for f in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Noto Sans", "DejaVu Sans", "Arial") if f in fams), "Helvetica")
    MONO = next((f for f in ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier New") if f in fams), "Courier")

    def F(size, bold=False):
        return (FAM, size, "bold") if bold else (FAM, size)

    class FlatButton(tk.Label):
        """Flat, hover-aware button (a Label, so colors work on every OS)."""

        def __init__(self, master, text, command, bg, fg, hover, font, ghost=False, **kw):
            kw.setdefault("padx", S(16))
            kw.setdefault("pady", S(8))
            super().__init__(master, text=text, bg=bg, fg=fg, font=font, cursor="hand2",
                             highlightthickness=1 if ghost else 0, highlightbackground=T["border"], **kw)
            self._bg, self._hover, self._cmd, self._on = bg, hover, command, True
            self.bind("<Enter>", lambda e: self._on and self.config(bg=self._hover))
            self.bind("<Leave>", lambda e: self.config(bg=self._bg if self._on else T["disabled"]))
            self.bind("<Button-1>", lambda e: self._cmd() if self._on else None)

        def set_state(self, on, text=None):
            self._on = on
            self.config(bg=self._bg if on else T["disabled"], cursor="hand2" if on else "arrow")
            if text is not None:
                self.config(text=text)

    class Toggle(tk.Canvas):
        """Small pill switch bound to a BooleanVar."""

        def __init__(self, master, var):
            super().__init__(master, width=S(42), height=S(24), bg=T["card"], highlightthickness=0, cursor="hand2")
            self.var = var
            self.bind("<Button-1>", self._click)
            self._draw()

        def _click(self, _e):
            self.var.set(not self.var.get())
            self._draw()

        def _draw(self):
            on = self.var.get()
            w, h, c = S(42), S(24), (T["accent"] if on else T["off"])
            self.delete("all")
            self.create_oval(0, 0, h, h, fill=c, outline="")
            self.create_oval(w - h, 0, w, h, fill=c, outline="")
            self.create_rectangle(h // 2, 0, w - h // 2, h, fill=c, outline="")
            x = w - h + S(3) if on else S(3)
            self.create_oval(x, S(3), x + h - S(6), h - S(3), fill="#FFFFFF", outline="")

    T = {}
    state = {"dark": load_dark(), "busy": False, "last": None}
    files, full = [], {}
    mode = tk.StringVar(value="flat")
    kvar, orig, flatc = tk.IntVar(value=6), tk.BooleanVar(value=True), tk.BooleanVar(value=False)
    outdir, oldname, newname = tk.StringVar(value=""), tk.StringVar(value=""), tk.StringVar(value="")
    thr = tk.DoubleVar(value=0.62)
    q, loglines, ui = queue.Queue(), [], {}

    def short(path, n=30):
        b = os.path.basename(path.rstrip("/\\")) or path
        return b if len(b) <= n else b[:n - 1] + "…"

    # log
    def log_add(text, tag="plain", remember=True):
        if remember:
            loglines.append((text, tag))
        lg = ui.get("log")
        if lg is None:
            return
        lg.config(state="normal")
        lg.insert("end", text + "\n", tag)
        lg.see("end")
        lg.config(state="disabled")

    # actions
    def pick():
        sel = filedialog.askopenfilenames(title="Choose photos", filetypes=IMGTYPES)
        if sel:
            files[:] = sel
            refresh_photos()

    def pick_to(var, key):
        p = filedialog.askopenfilename(title="Choose image", filetypes=IMGTYPES)
        if p:
            var.set(os.path.basename(p))
            full[key] = p
            refresh_options()

    def pick_out():
        d = filedialog.askdirectory(title="Output folder")
        if d:
            outdir.set(d)
            refresh_options()

    def select(key):
        mode.set(key)
        refresh_modes()
        refresh_options()

    def open_folder():
        p = state["last"]
        if not p:
            return
        d = os.path.dirname(os.path.abspath(p))
        try:
            if sys.platform == "win32":
                os.startfile(d)
            elif sys.platform == "darwin":
                subprocess.call(["open", d])
            else:
                subprocess.call(["xdg-open", d])
        except Exception:
            pass

    def toggle_theme():
        state["dark"] = not state["dark"]
        save_dark(state["dark"])
        build()

    def set_busy(on):
        state["busy"] = on
        btn, bar = ui.get("btn"), ui.get("bar")
        if btn is not None:
            btn.set_state(not on, "Working…" if on else "Create PSD")
        if bar is not None:
            bar.start(14) if on else bar.stop()

    def work(paths, a, out):
        for p in paths:
            try:
                o = os.path.join(out, os.path.splitext(os.path.basename(p))[0] + ".psd") if out else None
                o, items = convert(p, o, a["method"], k=a["k"], flat_colors=a["flat_colors"],
                                   with_original=a["with_original"], log=lambda s: q.put(("log", s)),
                                   replace=a["replace"], threshold=a["threshold"])
                q.put(("ok", "Saved  %s  (%d layers)" % (o, _count(items)), o))
            except Exception as e:
                q.put(("err", "%s: %s" % (os.path.basename(p), e)))
        q.put(("done",))

    def go():
        if state["busy"]:
            return
        if not files:
            pick()
        if not files:
            return
        m, rep = mode.get(), None
        if m == "replace":
            if not (full.get("old") and full.get("new")):
                log_add("Choose both the image to find and the new image.", "warn")
                return
            rep, m = [(full["old"], full["new"])], "flat"
        try:
            k = int(kvar.get())
        except Exception:
            k = 6
        try:
            th = round(float(thr.get()), 2)
        except Exception:
            th = 0.62
        a = dict(method=m, k=k, flat_colors=bool(flatc.get()) and m == "colors", with_original=orig.get(), replace=rep, threshold=th)
        del loglines[:]
        if ui.get("log") is not None:
            ui["log"].config(state="normal")
            ui["log"].delete("1.0", "end")
            ui["log"].config(state="disabled")
        set_busy(True)
        threading.Thread(target=work, args=(list(files), a, outdir.get()), daemon=True).start()

    def poll():
        try:
            while True:
                msg = q.get_nowait()
                if msg[0] == "log":
                    log_add(msg[1], "warn" if msg[1].strip().startswith("!") else "plain")
                elif msg[0] == "ok":
                    log_add(msg[1], "ok")
                    state["last"] = msg[2]
                    ob = ui.get("open")
                    if ob is not None and not ob.winfo_ismapped():
                        ob.pack(anchor="w", padx=S(16), pady=(0, S(14)))
                elif msg[0] == "err":
                    log_add(msg[1], "err")
                elif msg[0] == "done":
                    log_add("Done.", "muted")
                    set_busy(False)
        except queue.Empty:
            pass
        root.after(150, poll)

    # building blocks
    def card(parent, title):
        f = tk.Frame(parent, bg=T["card"], highlightthickness=1, highlightbackground=T["border"])
        tk.Label(f, text=title.upper(), font=F(8, True), bg=T["card"], fg=T["muted"]).pack(
            anchor="w", padx=S(16), pady=(S(14), S(6)))
        return f

    def opt_row(parent, label):
        r = tk.Frame(parent, bg=T["card"])
        r.pack(fill="x", pady=S(5))
        tk.Label(r, text=label, font=F(10), bg=T["card"], fg=T["text"], anchor="w").pack(side="left")
        return r

    def ghost(parent, text, cmd):
        return FlatButton(parent, text, cmd, bg=T["card"], fg=T["text"], hover=T["field"], font=F(9),
                          ghost=True, padx=S(12), pady=S(5))

    def refresh_photos():
        body = ui["photos"]
        for w in body.winfo_children():
            w.destroy()
        zone = tk.Frame(body, bg=T["field"], highlightthickness=1, highlightbackground=T["border"], cursor="hand2")
        zone.pack(fill="x")
        inner = tk.Frame(zone, bg=T["field"])
        inner.pack(fill="x", padx=S(14), pady=S(14))
        hit = [zone, inner]
        thumb = None
        if files:
            try:
                from PIL import ImageTk
                im = Image.open(files[0])
                try:
                    im.draft("RGB", (256, 256))
                except Exception:
                    pass
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((S(64), S(64)))
                thumb = ImageTk.PhotoImage(im)
            except Exception:
                thumb = None
        if thumb is not None:
            lab = tk.Label(inner, image=thumb, bg=T["field"])
            lab.image = thumb
            lab.pack(side="left", padx=(0, S(12)))
            hit.append(lab)
        txt = tk.Frame(inner, bg=T["field"])
        txt.pack(side="left", fill="x", expand=True)
        title = "Choose photos" if not files else (short(files[0]) if len(files) == 1 else "%d photos selected" % len(files))
        sub = "JPG, PNG, WEBP, TIFF, BMP, PSD" if not files else "Click to change"
        t1 = tk.Label(txt, text=title, font=F(11, True), bg=T["field"], fg=T["text"], anchor="w")
        t2 = tk.Label(txt, text=sub, font=F(9), bg=T["field"], fg=T["muted"], anchor="w")
        t1.pack(fill="x")
        t2.pack(fill="x")
        for w in hit + [txt, t1, t2]:
            w.bind("<Button-1>", lambda e: pick())

    def refresh_modes():
        grid = ui["modes"]
        for w in grid.winfo_children():
            w.destroy()
        grid.columnconfigure(0, weight=1, uniform="tile")
        grid.columnconfigure(1, weight=1, uniform="tile")
        for i, (key, title, desc) in enumerate(MODES):
            sel = mode.get() == key
            bg = T["tile_sel"] if sel else T["card"]
            wide = i == len(MODES) - 1 and len(MODES) % 2 == 1
            f = tk.Frame(grid, bg=bg, highlightthickness=2, cursor="hand2",
                         highlightbackground=T["accent"] if sel else T["border"])
            f.grid(row=i // 2, column=i % 2, columnspan=2 if wide else 1, sticky="nsew", padx=S(4), pady=S(4))
            t = tk.Label(f, text=title, font=F(11, True), bg=bg, fg=T["text"], anchor="w")
            d = tk.Label(f, text=desc, font=F(9), bg=bg, fg=T["muted"], anchor="w", justify="left", wraplength=S(190))
            t.pack(fill="x", padx=S(12), pady=(S(9), 0))
            d.pack(fill="x", padx=S(12), pady=(0, S(9)))
            for w in (f, t, d):
                w.bind("<Button-1>", lambda e, k=key: select(k))

    def refresh_options():
        body = ui["opts"]
        for w in body.winfo_children():
            w.destroy()
        m = mode.get()
        if m in ("colors", "all"):
            r = opt_row(body, "Number of colors")
            tk.Spinbox(r, from_=2, to=32, textvariable=kvar, width=4, justify="center", relief="flat",
                       bg=T["field"], fg=T["text"], buttonbackground=T["field"], insertbackground=T["text"],
                       highlightthickness=1, highlightbackground=T["border"], highlightcolor=T["accent"],
                       font=F(10)).pack(side="right")
        if m == "colors":
            Toggle(opt_row(body, "Flat color layers"), flatc).pack(side="right")
        if m == "replace":
            r = opt_row(body, "Image to find")
            ghost(r, oldname.get() and short(oldname.get(), 22) or "Choose…", lambda: pick_to(oldname, "old")).pack(side="right")
            r = opt_row(body, "New image")
            ghost(r, newname.get() and short(newname.get(), 22) or "Choose…", lambda: pick_to(newname, "new")).pack(side="right")
            r = opt_row(body, "Minimum similarity")
            val = tk.Label(r, text="%.2f" % thr.get(), font=F(10, True), bg=T["card"], fg=T["accent"])
            val.pack(side="right")
            tk.Scale(body, from_=0.30, to=0.95, resolution=0.01, orient="horizontal", variable=thr, showvalue=False,
                     bg=T["card"], fg=T["text"], troughcolor=T["border"], highlightthickness=0, bd=0,
                     sliderrelief="flat", activebackground=T["accent"], length=S(240),
                     command=lambda v: val.config(text="%.2f" % float(v))).pack(fill="x")
            tk.Label(body, text="Lower it if nothing is found, raise it if too much gets replaced.",
                     font=F(9), bg=T["card"], fg=T["muted"], anchor="w", justify="left",
                     wraplength=S(300)).pack(fill="x", pady=(S(2), S(4)))
        if m not in ("flat", "replace"):
            Toggle(opt_row(body, "Include original photo (hidden)"), orig).pack(side="right")
        r = opt_row(body, "Save to")
        ghost(r, outdir.get() and short(outdir.get(), 24) or "Same folder as photo", pick_out).pack(side="right")

    # window
    def build():
        T.clear()
        T.update(DARK if state["dark"] else LIGHT)
        for w in root.winfo_children():
            w.destroy()
        ui.clear()
        root.configure(bg=T["bg"])
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("Acc.Horizontal.TProgressbar", troughcolor=T["border"], background=T["accent"],
                     bordercolor=T["bg"], lightcolor=T["accent"], darkcolor=T["accent"], thickness=S(4))
        outer = tk.Frame(root, bg=T["bg"])
        outer.pack(fill="both", expand=True, padx=S(24), pady=S(20))

        head = tk.Frame(outer, bg=T["bg"])
        head.pack(fill="x", pady=(0, S(16)))
        titles = tk.Frame(head, bg=T["bg"])
        titles.pack(side="left")
        tk.Label(titles, text="PSD Maker", font=F(20, True), bg=T["bg"], fg=T["text"]).pack(anchor="w")
        tk.Label(titles, text="Turn any photo into editable layers", font=F(10), bg=T["bg"], fg=T["muted"]).pack(anchor="w")
        FlatButton(head, "Light mode" if state["dark"] else "Dark mode", toggle_theme, bg=T["card"], fg=T["text"],
                   hover=T["border"], font=F(9), ghost=True, padx=S(12), pady=S(5)).pack(side="right")

        body = tk.Frame(outer, bg=T["bg"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1, uniform="col")
        body.columnconfigure(1, weight=1, uniform="col")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=T["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, S(10)))
        right = tk.Frame(body, bg=T["bg"])
        right.grid(row=0, column=1, sticky="nsew", padx=(S(10), 0))

        pc = card(left, "Photos")
        pc.pack(fill="x", pady=(0, S(14)))
        ui["photos"] = tk.Frame(pc, bg=T["card"])
        ui["photos"].pack(fill="x", padx=S(16), pady=(0, S(16)))
        refresh_photos()

        mc = card(left, "What do you want?")
        mc.pack(fill="both", expand=True)
        ui["modes"] = tk.Frame(mc, bg=T["card"])
        ui["modes"].pack(fill="both", expand=True, padx=S(12), pady=(0, S(12)))
        refresh_modes()

        oc = card(right, "Options")
        oc.pack(fill="x", pady=(0, S(14)))
        ui["opts"] = tk.Frame(oc, bg=T["card"])
        ui["opts"].pack(fill="x", padx=S(16), pady=(0, S(14)))
        refresh_options()

        ac = card(right, "Activity")
        ac.pack(fill="both", expand=True, pady=(0, S(14)))
        lg = tk.Text(ac, height=6, wrap="word", relief="flat", bd=0, bg=T["field"], fg=T["text"], font=(MONO, 9),
                     padx=S(10), pady=S(8), highlightthickness=1, highlightbackground=T["border"],
                     insertbackground=T["text"], state="disabled")
        lg.pack(fill="both", expand=True, padx=S(16), pady=(0, S(12)))
        for tag, col in (("ok", T["ok"]), ("err", T["err"]), ("warn", T["warn"]), ("muted", T["muted"]), ("plain", T["text"])):
            lg.tag_configure(tag, foreground=col)
        ui["log"] = lg
        for text, tag in loglines:
            log_add(text, tag, remember=False)
        ui["open"] = ghost(ac, "Open output folder", open_folder)
        if state["last"]:
            ui["open"].pack(anchor="w", padx=S(16), pady=(0, S(14)))

        run = tk.Frame(right, bg=T["bg"])
        run.pack(fill="x")
        ui["bar"] = ttk.Progressbar(run, style="Acc.Horizontal.TProgressbar", mode="indeterminate")
        ui["bar"].pack(fill="x", pady=(0, S(10)))
        ui["btn"] = FlatButton(run, "Create PSD", go, bg=T["accent"], fg=T["on_accent"], hover=T["hover"],
                               font=F(12, True), pady=S(12))
        ui["btn"].pack(fill="x")
        if state["busy"]:
            set_busy(True)

    build()
    root.update_idletasks()
    w, h = S(1000), S(720)
    root.geometry("%dx%d+%d+%d" % (w, h, max(0, (root.winfo_screenwidth() - w) // 2), max(0, (root.winfo_screenheight() - h) // 3)))
    root.minsize(S(900), S(640))
    poll()
    root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Photo -> editable PSD", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Methods: flat, subject, tones, colors, edges, channels, frequency, all.\n"
                                        "Run with no arguments to open the window.")
    ap.add_argument("inputs", nargs="*", help="one or more images")
    ap.add_argument("-m", "--method", default="flat", help="flat, subject, tones, colors, edges, channels, frequency, all")
    ap.add_argument("-o", "--output", help="output file (single photo only) or folder")
    ap.add_argument("-k", type=int, default=6, help="number of colors for 'colors'")
    ap.add_argument("--flat-colors", action="store_true", help="solid-color layers instead of the original pixels")
    ap.add_argument("--radius", type=float, help="blur radius for 'frequency'")
    ap.add_argument("--rect", help="subject area x,y,w,h as fractions 0-1 (e.g. 0.2,0.1,0.6,0.8)")
    ap.add_argument("--no-original", action="store_true", help="do not include the hidden original photo")
    ap.add_argument("--raw", action="store_true", help="no compression (bigger files, maximum compatibility)")
    ap.add_argument("--max-side", type=int, help="resize the long side to N pixels")
    ap.add_argument("--replace", nargs=2, action="append", metavar=("TO_FIND", "NEW"),
                    help="find TO_FIND in the photo (all copies) and replace it with NEW; repeatable")
    ap.add_argument("--threshold", type=float, default=0.62, help="minimum similarity 0-1 for --replace (default 0.62)")
    ap.add_argument("--stretch", action="store_true", help="--replace: fill the area ignoring proportions")
    ap.add_argument("--no-clean", action="store_true", help="--replace: do not erase the old logo")
    a = ap.parse_args(argv)
    if not a.inputs:
        try:
            return run_gui()
        except ImportError:
            ap.print_help()
            return 1
    rect = tuple(float(v) for v in a.rect.split(",")) if a.rect else None
    code = 0
    for p in a.inputs:
        out = None
        if a.output:
            out = os.path.join(a.output, os.path.splitext(os.path.basename(p))[0] + ".psd") if (len(a.inputs) > 1 or os.path.isdir(a.output)) else a.output
        try:
            o, items = convert(p, out, a.method, a.k, a.flat_colors, a.radius, rect, not a.no_original, not a.raw, a.max_side,
                               replace=[tuple(r) for r in a.replace] if a.replace else None,
                               threshold=a.threshold, stretch=a.stretch, clean=not a.no_clean)
            print("OK  %s  (%d layers)" % (o, _count(items)))
        except Exception as e:
            print("ERROR %s: %s" % (p, e))
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
