# Builder for PK-Traffic_Defense_Video_v3.mp4 (Python + Pillow + OpenCV + ffmpeg).
# Set CLIPS / RAW / LOGO / FONT_DIR below to local copies of the clips, logo and the Inter font before running.
# Usage: python build_video3.py preview   |   python build_video3.py render
"""PK-Traffic FYP defense video, v2 (professional cut with the FCCU logo).
python3 build_video2.py preview   -> key frames in ./prev
python3 build_video2.py render    -> out/PK-Traffic_Defense_Video_v2.mp4
All numbers come from the verified Subset B results.
"""
import os, sys, math, subprocess, wave
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS = "clips_v3/"            # tracked demo clips and vehicle photo crops
RAW = "street_clips/"           # original street clips (title background)
LOGO = "fccu_logo.png"          # official FCCU logo (transparent PNG)
FONT_DIR = "/usr/share/fonts/opentype/inter/"
W, H, FPS = 1920, 1080, 30
XF = 0.6                      # crossfade between scenes (s)

NAVY = (11, 22, 44)
CREAM = (245, 242, 235)
MUTED = (150, 166, 190)
DIM = (96, 112, 138)
LINE = (44, 62, 92)
CARD = (17, 31, 57)
GOLD = (240, 182, 64)
RED = (240, 86, 92)
YEL = (255, 210, 63)
GREEN = (88, 208, 138)
TEAL = (58, 208, 194)
MCOL = {"gpt4o": (167, 139, 250), "claude": (226, 140, 94), "qwen2": (140, 192, 255), "qwen3": (84, 162, 255), "yolo26": (88, 208, 138)}
MNAME = {"gpt4o": "GPT-4o", "claude": "Claude", "qwen2": "Qwen v2", "qwen3": "Qwen v3", "yolo26": "YOLO26"}

_fc = {}
def F(w, s):
    if (w, s) not in _fc:
        _fc[(w, s)] = ImageFont.truetype(FONT_DIR + f"Inter-{w}.otf", s)
    return _fc[(w, s)]

def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(x):
    x = clamp(x); return 1 - (1 - x) ** 3
def ease_io(x):
    x = clamp(x); return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2
def ramp(t, t0, d=0.7): return ease((t - t0) / d)

# ------------------------------------------------------------------ drawing with true alpha blending
def _put(base, mask, origin, fill, a):
    if a <= 0.003: return
    if a < 0.997: mask = mask.point(lambda v, a=a: int(v * a))
    base.paste(Image.new("RGB", mask.size, fill), origin, mask)

def txt(base, xy, s, font, fill, a=1.0, anchor="la", rise=16):
    if a <= 0 or not s: return
    l, t, r, b = font.getbbox(s, anchor=anchor)
    m = Image.new("L", (r - l + 4, b - t + 4), 0)
    ImageDraw.Draw(m).text((-l + 2, -t + 2), s, font=font, fill=255, anchor=anchor)
    _put(base, m, (int(xy[0] + l - 2), int(xy[1] + t - 2 + (1 - a) * rise)), fill, a)

def head(base, xy, s, font, fill, t, t0, step=0.07):
    x, y = xy
    for i, w in enumerate(s.split(" ")):
        a = ramp(t, t0 + i * step, 0.45)
        txt(base, (x, y), w, font, fill, a, rise=22)
        x += font.getlength(w + " ")

def wrap(s, font, maxw):
    out, cur = [], ""
    for w in s.split():
        tst = (cur + " " + w).strip()
        if font.getlength(tst) <= maxw: cur = tst
        else: out.append(cur); cur = w
    if cur: out.append(cur)
    return out

def tracked(base, xy, s, font, fill, a=1.0, track=3):
    x, y = xy
    for ch in s:
        txt(base, (x, y), ch, font, fill, a, rise=0)
        x += font.getlength(ch) + track
    return x

def shape(base, kind, box, fill, a=1.0, r=0, width=0, outline=False):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    if x1 <= x0 or y1 <= y0 or a <= 0: return
    pad = 2
    m = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
    d = ImageDraw.Draw(m); bb = [pad, pad, pad + x1 - x0, pad + y1 - y0]
    if kind == "rect": d.rectangle(bb, fill=None if outline else 255, outline=255 if outline else None, width=width or 1)
    elif kind == "rrect": d.rounded_rectangle(bb, r, fill=None if outline else 255, outline=255 if outline else None, width=width or 1)
    elif kind == "ellipse": d.ellipse(bb, fill=255)
    _put(base, m, (x0 - pad, y0 - pad), fill, a)

def hline(base, x0, x1, y, fill, a=1.0, w=2): shape(base, "rect", [x0, y - w / 2, x1, y + w / 2], fill, a)
def vline(base, x, y0, y1, fill, a=1.0, w=2): shape(base, "rect", [x - w / 2, y0, x + w / 2, y1], fill, a)

# ------------------------------------------------------------------ assets
def make_bg():
    y = np.linspace(0, 1, H)[:, None]; x = np.linspace(0, 1, W)[None, :]
    top, bot = np.array([13, 26, 52]), np.array([6, 13, 28])
    img = top * (1 - y[..., None]) + bot * y[..., None]
    img = np.broadcast_to(img, (H, W, 3)).copy()
    r = np.sqrt((x - .5) ** 2 * 1.2 + (y - .45) ** 2)
    img *= (1 - 0.35 * np.clip(r - .25, 0, 1))[..., None]
    g = np.zeros((H, W)); g[::64, :] = 1; g[:, ::64] = 1
    img += g[..., None] * 5
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
BG = make_bg()
def _make_plain():
    y = np.linspace(0, 1, H)[:, None]; x = np.linspace(0, 1, W)[None, :]
    top, bot = np.array([13, 26, 52]), np.array([6, 13, 28])
    img = top * (1 - y[..., None]) + bot * y[..., None]
    img = np.broadcast_to(img, (H, W, 3)).copy()
    r = np.sqrt((x - .5) ** 2 * 1.2 + (y - .45) ** 2)
    img *= (1 - 0.35 * np.clip(r - .25, 0, 1))[..., None]
    return np.clip(img, 0, 250).astype(np.uint8)
_PLAIN = _make_plain()
_GRID = np.zeros((H + 64, W + 64), np.uint8); _GRID[::64, :] = 5; _GRID[:, ::64] = 5
def bg_at(tg):
    ox, oy = int(tg * 9) % 64, int(tg * 5) % 64
    g = _GRID[oy:oy + H, ox:ox + W]
    return Image.fromarray(_PLAIN + g[..., None])

_logo = Image.open(LOGO).convert("RGBA")
LOGO_A = _logo.split()[3]                    # single-colour mark: use its alpha, draw it in white
def logo(base, x, y, h, a=1.0, anchor="l"):
    m = LOGO_A.resize((int(round(LOGO_A.width * h / LOGO_A.height)), h), Image.LANCZOS)
    if anchor == "r": x -= m.width
    if anchor == "c": x -= m.width // 2
    _put(base, m, (int(x), int(y)), (255, 255, 255), a)

TOTAL = None   # filled in after the timeline is built

def chrome_static(base, a=1.0, footer=True, num=None):
    logo(base, 1800, 38, 52, a, anchor="r")
    hline(base, 120, 1800, 112, LINE, a, 2)
    if footer:
        txt(base, (120, 1030), "PK-Traffic  ·  Final Year Project  ·  Department of Computer Science, FCCU", F("Regular", 20), DIM, a, rise=0)

def chrome_label(base, num, label, a=1.0, footer=True):
    tracked(base, (120, 52), num, F("Bold", 22), GOLD, a)
    tracked(base, (162, 52), label, F("SemiBold", 22), CREAM, a, track=4)
    if footer:
        txt(base, (1800, 1030), f"{num} / 08", F("SemiBold", 20), DIM, a, anchor="ra", rise=0)

CHROME = {"problem": ("01", "THE PROBLEM", True), "method": ("02", "OUR APPROACH", True), "test": ("03", "THE TEST SET", True),
          "results": ("04", "RESULTS", True), "hard": ("05", "LIMITATIONS", True), "demo": ("06", "DETECTION DEMO", False),
          "conclusion": ("07", "CONCLUSION", True), "next": ("08", "NEXT STEPS", True)}

def progress(base, tg):
    shape(base, "rect", [0, H - 4, W, H], LINE, 1.0)
    shape(base, "rect", [0, H - 4, W * clamp(tg / TOTAL), H], GOLD, 1.0)

# ------------------------------------------------------------------ video helpers
class Reader:
    """Sequential reader returning the frame at time t (seconds from `start`), resampled to any fps."""
    def __init__(self, path, start):
        self.cap = cv2.VideoCapture(path); self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.i0 = int(round(start * self.fps)); self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.i0)
        self.pos = self.i0; self.last = None
    def at(self, t):
        want = self.i0 + int(t * self.fps)
        while self.pos <= want or self.last is None:
            ok, f = self.cap.read()
            if not ok: break
            self.last = f; self.pos += 1
        return self.last

def cover(frame_bgr, w, h, zoom=1.0):
    fh, fw = frame_bgr.shape[:2]
    s = max(w / fw, h / fh) * zoom
    nw, nh = int(fw * s), int(fh * s)
    im = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return cv2.cvtColor(im[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2RGB)

# ------------------------------------------------------------------ scenes: fn(t_local, t_global) -> RGB image
_title_reader = None
_shade = None
def s_title(t, tg):
    global _title_reader, _shade
    if _title_reader is None or t == 0:
        _title_reader = Reader(RAW + "clip_22_mixed_Ferozepur_Road_Lahore___Rand.mp4", 12.0)
    fr = _title_reader.at(t)
    vid = cover(fr, W, H, 1.0 + 0.05 * t / 7.0).astype(np.float32)
    if _shade is None:
        x = np.linspace(0, 1, W)[None, :, None]; y = np.linspace(0, 1, H)[:, None, None]
        _shade = (0.93 - 0.40 * np.clip(x * 1.25, 0, 1)) * (1 - 0.15 * y) + 0.08 * y
        _shade = np.clip(_shade, 0, 0.97)
    nav = np.array(NAVY, np.float32)
    img = vid * (1 - _shade) + nav * _shade
    base = Image.fromarray(img.astype(np.uint8))
    logo(base, 120, 120, 92, ramp(t, 0.2))
    tracked(base, (124, 318), "FINAL YEAR PROJECT DEFENSE", F("SemiBold", 24), GOLD, ramp(t, 0.5), track=5)
    head(base, (120, 364), "Can AI count the vehicles", F("ExtraBold", 92), CREAM, t, 0.8)
    head(base, (120, 470), "on Pakistani streets?", F("ExtraBold", 92), CREAM, t, 1.05)
    shape(base, "rect", [122, 600, 122 + 130 * ramp(t, 1.4, .8), 606], GOLD)
    txt(base, (120, 632), "Benchmarking GPT-4o and Claude against fine-tuned Qwen2-VL and YOLO26", F("Medium", 34), (206, 214, 228), ramp(t, 1.6))
    a = ramp(t, 2.2)
    x = 120
    for nm, roll in (("Hammad Mehdi", "261039023"), ("Anique Bhatti", "261903413")):
        txt(base, (x, 846), nm, F("SemiBold", 32), CREAM, a); x += F("SemiBold", 32).getlength(nm) + 14
        txt(base, (x, 852), roll, F("Regular", 24), MUTED, a); x += F("Regular", 24).getlength(roll) + 64
    txt(base, (120, 902), "Advisor: Umber Nisar  ·  Department of Computer Science", F("Regular", 26), (196, 205, 220), ramp(t, 2.5))
    return base

PHOTOS = {}
def photo(name, w, h, zoom=1.0):
    key = (name, w, h, round(zoom, 3))
    if name not in PHOTOS:
        PHOTOS[name] = Image.open(CLIPS + name).convert("RGB")
    im = PHOTOS[name]
    if im.width / im.height < 0.8 * w / h:          # tall photo: show it whole over a blurred copy of itself
        if (name, "bg", w, h) not in PHOTOS:
            sb = max(w / im.width, h / im.height)
            bgi = im.resize((int(im.width * sb) + 1, int(im.height * sb) + 1)).filter(ImageFilter.GaussianBlur(18))
            bx, by = (bgi.width - w) // 2, (bgi.height - h) // 2
            bgi = Image.blend(bgi.crop((bx, by, bx + w, by + h)), Image.new("RGB", (w, h), NAVY), 0.35)
            PHOTOS[(name, "bg", w, h)] = bgi
        out = PHOTOS[(name, "bg", w, h)].copy()
        fh = int(h * zoom); fw = int(im.width * fh / im.height)
        fg = im.resize((fw, fh), Image.LANCZOS)
        out.paste(fg.crop(((fw - min(fw, w)) // 2, (fh - h) // 2, (fw - min(fw, w)) // 2 + min(fw, w), (fh - h) // 2 + h)), ((w - min(fw, w)) // 2, 0))
        return out
    s_ = max(w / im.width, h / im.height) * zoom
    r = im.resize((max(w, int(im.width * s_)), max(h, int(im.height * s_))), Image.LANCZOS)
    x0, y0 = (r.width - w) // 2, (r.height - h) // 2
    return r.crop((x0, y0, x0 + w, y0 + h))

_pm = {}
def s_problem(t, tg):
    base = bg_at(tg)
    head(base, (120, 150), "Pakistani streets carry vehicles", F("ExtraBold", 60), CREAM, t, 0.2)
    head(base, (120, 226), "that standard datasets do not know.", F("ExtraBold", 60), CREAM, t, 0.45)
    cards = [("Auto-rickshaw", 332, TEAL, "crop_rickshaw_clip_23_18s_0_0.94.jpg"),
             ("Qingqi", 26, RED, "crop_qingqi_clip_06_4s_0_0.96.jpg"),
             ("Donkey cart", 9, YEL, "crop_donkey_cart_clip_02_18s_0_0.80.jpg")]
    cw, gap, y0, ch, ph = 532, 42, 340, 520, 230
    for i, (name, n, col, ph_file) in enumerate(cards):
        t0 = 1.0 + 0.8 * i
        a = ramp(t, t0, .7); x = 120 + i * (cw + gap); dy = int((1 - a) * 40)
        if a <= 0: continue
        shape(base, "rrect", [x, y0 + dy, x + cw, y0 + ch + dy], CARD, a, r=18)
        if (i, "m") not in _pm:
            m = Image.new("L", (cw, ph), 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, cw - 1, ph + 30], 18, fill=255); _pm[(i, "m")] = m
        pic = photo(ph_file, cw, ph, 1.0 + 0.06 * clamp((t - t0) / 6))
        mk = _pm[(i, "m")] if a >= 0.997 else _pm[(i, "m")].point(lambda v, a=a: int(v * a))
        base.paste(pic, (x, y0 + dy), mk)
        shape(base, "rect", [x, y0 + ph + dy - 4, x + cw * ramp(t, t0 + .3, .8), y0 + ph + dy], col, a)
        shape(base, "rrect", [x, y0, x + cw, y0 + ch], LINE, a, r=18, width=2, outline=True)
        txt(base, (x + 30, y0 + ph + 26 + dy), name, F("Bold", 40), CREAM, a, rise=0)
        cnt = int(round(n * ease((t - (t0 + .3)) / 1.1)))
        txt(base, (x + 26, y0 + ph + 76 + dy), f"{cnt:,}", F("ExtraBold", 96), col, a, rise=0)
        txt(base, (x + 30, y0 + ph + 196 + dy), "in our test set", F("Regular", 24), MUTED, a, rise=0)
        shape(base, "rrect", [x + cw - 230, y0 + ph + 186 + dy, x + cw - 30, y0 + ph + 222 + dy], col, a, r=18, width=2, outline=True)
        txt(base, (x + cw - 130, y0 + ph + 204 + dy), "No COCO class", F("SemiBold", 20), col, a, anchor="mm", rise=0)
    a = ramp(t, 4.4)
    shape(base, "rect", [120, 900, 126, 966], GOLD, a)
    txt(base, (150, 904), "367 of 3,941 test vehicles (9.3%) belong to classes", F("Medium", 30), CREAM, a)
    txt(base, (150, 940), "that a COCO-trained detector has no label for.", F("Medium", 30), CREAM, a)
    return base

def arrow(base, x0, x1, y, a, p):
    if p <= 0: return
    xe = x0 + (x1 - x0) * p
    hline(base, x0, xe, y, GOLD, a, 3)
    if p > 0.95:
        m = Image.new("L", (22, 24), 0); ImageDraw.Draw(m).polygon([(0, 0), (22, 12), (0, 24)], fill=255)
        _put(base, m, (int(x1 - 8), int(y - 12)), GOLD, a)

def s_method(t, tg):
    base = bg_at(tg)
    head(base, (120, 168), "One held-out test. Five systems.", F("ExtraBold", 64), CREAM, t, 0.25)
    boxes = [("PK-Traffic-1280", "1,280 hand-labelled images", "in three subsets: A, B, C"),
             ("Fine-tuning", "833 images from Subsets A and C", "train Qwen2-VL and YOLO26m"),
             ("Testing", "Subset B: 427 images, never", "used for training or tuning")]
    bw, gap, y0 = 510, 75, 330
    for i, (h1, l1, l2) in enumerate(boxes):
        a = ramp(t, 0.9 + 0.8 * i, .6); x = 120 + i * (bw + gap)
        shape(base, "rrect", [x, y0, x + bw, y0 + 220], CARD, a, r=18)
        shape(base, "rrect", [x, y0, x + bw, y0 + 220], GOLD if i == 2 else LINE, a, r=18, width=2, outline=True)
        txt(base, (x + 34, y0 + 30), f"STEP {i + 1}", F("Bold", 20), GOLD, a, rise=0)
        txt(base, (x + 34, y0 + 64), h1, F("Bold", 40), CREAM, a, rise=0)
        txt(base, (x + 34, y0 + 128), l1, F("Regular", 27), MUTED, a, rise=0)
        txt(base, (x + 34, y0 + 164), l2, F("Regular", 27), MUTED, a, rise=0)
        if i < 2: arrow(base, x + bw + 14, x + bw + gap - 14, y0 + 110, 1.0, ease((t - (1.4 + 0.8 * i)) / .5))
    groups = [("ZERO-SHOT  ·  USED AS THEY COME", [("GPT-4o", "gpt4o"), ("Claude", "claude")], 3.6),
              ("FINE-TUNED  ·  ON OUR LABELLED IMAGES", [("Qwen2-VL + LoRA v2", "qwen2"), ("Qwen2-VL + LoRA v3", "qwen3"), ("YOLO26m", "yolo26")], 4.3)]
    for gi, (title, items, t0) in enumerate(groups):
        a = ramp(t, t0, .6); x = 120 if gi == 0 else 700
        tracked(base, (x, 640), title, F("SemiBold", 20), MUTED, a, track=3)
        cx = x
        for ci, (lab, m) in enumerate(items):
            a = ramp(t, t0 + 0.18 * ci, .5)
            f = F("SemiBold", 28); tw = int(f.getlength(lab)) + 64
            shape(base, "rrect", [cx, 690, cx + tw, 746], CARD, a, r=28)
            shape(base, "rrect", [cx, 690, cx + tw, 746], MCOL[m], a, r=28, width=3, outline=True)
            shape(base, "ellipse", [cx + 22, 711, cx + 36, 725], MCOL[m], a)
            txt(base, (cx + 46, 718), lab, f, CREAM, a, anchor="lm", rise=0)
            cx += tw + 14
    a = ramp(t, 5.4)
    txt(base, (120, 840), "All five count every vehicle class in the same 427 images;", F("Medium", 30), CREAM, a)
    txt(base, (120, 880), "each count is compared with the hand-labelled ground truth.", F("Medium", 30), CREAM, a)
    return base

def s_test(t, tg):
    base = bg_at(tg)
    head(base, (120, 168), "Subset B: real street frames, never trained on.", F("ExtraBold", 64), CREAM, t, 0.25)
    stats = [(427, "", "images"), (3941, "", "vehicles"), (3, "", "cities"), (100, "", "night images")]
    for i, (n, suf, lab) in enumerate(stats):
        a = ramp(t, 0.7 + 0.25 * i); x = 120 + i * 430 + (40 if i else 0)
        v = int(round(n * ease((t - (0.8 + 0.25 * i)) / 1.0)))
        txt(base, (x, 330), f"{v:,}{suf}", F("ExtraBold", 110), GOLD, a, rise=0)
        txt(base, (x + 4, 470), lab, F("SemiBold", 34), CREAM, a, rise=0)
        if i: vline(base, x - 40, 345, 515, LINE, a, 2)
    # city split bar
    a = ramp(t, 2.0)
    tracked(base, (120, 610), "IMAGES BY CITY", F("SemiBold", 20), MUTED, a, track=3)
    parts = [("Karachi", 155, (84, 162, 255)), ("Lahore", 172, GOLD), ("Rawalpindi", 100, TEAL)]
    x, x1, tot = 120, 1800, 427
    g = ease((t - 2.2) / 1.2)
    for name, n, col in parts:
        w = (x1 - 120) * n / tot
        shape(base, "rect", [x, 660, x + max(0, w * g - 4), 712], col, a)
        txt(base, (x, 732), f"{name}  {n}", F("SemiBold", 28), CREAM, ramp(t, 2.8), rise=0)
        x += w
    txt(base, (120, 840), "Frames from five scenarios in three cities, about 9 vehicles per image.", F("Medium", 30), MUTED, ramp(t, 3.4))
    return base

MAE = [("yolo26", 0.452, 0.424, 0.480), ("qwen3", 0.463, 0.426, 0.499), ("qwen2", 0.501, 0.464, 0.540),
       ("claude", 0.509, 0.476, 0.543), ("gpt4o", 0.519, 0.486, 0.556)]

def s_results(t, tg):
    base = bg_at(tg)
    head(base, (120, 160), "Who counts closest?", F("ExtraBold", 64), CREAM, t, 0.25)
    txt(base, (120, 246), "Mean absolute counting error per image per class  ·  lower is better  ·  whiskers = 95% bootstrap interval", F("Regular", 26), MUTED, ramp(t, 0.5))
    x0, x1, vmax = 360, 1640, 0.62
    sx = lambda v: x0 + (x1 - x0) * v / vmax
    y0, rh = 320, 84
    ga = ramp(t, 0.7, .5)
    for v in (0, .1, .2, .3, .4, .5, .6):
        vline(base, sx(v), y0 - 12, y0 + rh * 5 - 8, LINE, ga * (1 if v == 0 else .6), 2 if v == 0 else 1)
        txt(base, (sx(v), y0 + rh * 5 + 4), f"{v:.1f}", F("Regular", 22), DIM, ga, anchor="ma", rise=0)
    for i, (m, mean, lo, hi) in enumerate(MAE):
        ta = 0.9 + 0.3 * i; y = y0 + i * rh; a = ramp(t, ta, .4)
        txt(base, (x0 - 26, y + 30), MNAME[m], F("SemiBold", 32), CREAM, a, anchor="rm", rise=0)
        g = ease_io((t - ta) / 1.1)
        if g > 0:
            shape(base, "rrect", [x0, y + 8, x0 + (sx(mean) - x0) * g, y + 52], MCOL[m], 1.0, r=8)
            txt(base, (sx(hi) + 20, y + 30), f"{mean * g:.3f}", F("Bold", 32), CREAM, min(1.0, g * 1.5), anchor="lm", rise=0)
        wa = ramp(t, 2.9 + 0.15 * i, .4)
        if wa > 0:
            hline(base, sx(lo), sx(hi), y + 30, CREAM, wa, 3)
            vline(base, sx(lo), y + 18, y + 42, CREAM, wa, 3); vline(base, sx(hi), y + 18, y + 42, CREAM, wa, 3)
    for j, (line1, col, t0) in enumerate([("Qwen v3 and YOLO26 count more accurately than GPT-4o and Claude  (p < 0.01)", CREAM, 4.6),
                                           ("Qwen v3 vs YOLO26: no clear difference in counting error  (p = 0.90)", GOLD, 6.2)]):
        a = ramp(t, t0); y = 822 + j * 80
        shape(base, "rrect", [120, y, 1800, y + 64], CARD, a, r=12)
        shape(base, "rect", [120, y, 126, y + 64], col, a)
        txt(base, (150, y + 32), line1, F("SemiBold", 32), col, a, anchor="lm", rise=0)
    return base

HARD = [("gpt4o", 8, 5), ("claude", 1, 6), ("qwen2", 0, 2), ("qwen3", 0, 2), ("yolo26", 3, 3)]

def s_hard(t, tg):
    base = bg_at(tg)
    head(base, (120, 160), "The hard part: qingqi and donkey carts.", F("ExtraBold", 64), CREAM, t, 0.25)
    txt(base, (120, 246), "Vehicles counted correctly (count-based), out of the true number in the test set", F("Regular", 26), MUTED, ramp(t, 0.5))
    cols = [("Qingqi", 26, RED, 1, 520), ("Donkey cart", 9, YEL, 2, 1180)]
    for name, tot, col, k, cx in cols:
        a = ramp(t, 0.8)
        txt(base, (cx, 320), name, F("Bold", 34), col, a, rise=0)
        txt(base, (cx + F("Bold", 34).getlength(name) + 14, 330), f"of {tot}", F("Regular", 24), MUTED, a, rise=0)
    for i, row in enumerate(HARD):
        m = row[0]; y = 390 + i * 92; a = ramp(t, 1.0 + 0.2 * i, .5)
        txt(base, (120, y + 28), MNAME[m], F("SemiBold", 32), CREAM, a, anchor="lm", rise=0)
        for name, tot, col, k, cx in cols:
            n = row[k]; bw = 520
            shape(base, "rrect", [cx, y + 8, cx + bw, y + 48], CARD, a, r=8)
            g = ease_io((t - (1.3 + 0.2 * i)) / 1.0)
            if n and g > 0: shape(base, "rrect", [cx, y + 8, cx + max(14, bw * n / tot * g), y + 48], col, a, r=8)
            txt(base, (cx + bw + 20, y + 28), f"{n}/{tot}", F("Bold", 30), CREAM, a, anchor="lm", rise=0)
    a = ramp(t, 3.6)
    shape(base, "rrect", [120, 880, 1800, 950], CARD, a, r=12); shape(base, "rect", [120, 880, 126, 950], GOLD, a)
    txt(base, (150, 915), "No model finds even a third of the qingqis; our fine-tuned models find at most 3 of 9 donkey carts.", F("SemiBold", 29), GOLD, a, anchor="lm", rise=0)
    txt(base, (120, 968), "Next step: YOLO26 v2, trained with more qingqi and donkey cart data.", F("Regular", 26), MUTED, ramp(t, 4.4), rise=0)
    return base

# demo -------------------------------------------------------------------------------------------------
DEMO = [("clip_22_8s.mp4", 0.0, 4.8, "Ferozepur Road, Lahore: cars, motorcycles and rickshaws, tracked frame by frame.", ("TRACKING", GREEN), 1.0),
        ("clip_23_0s.mp4", 0.0, 4.8, "Main Boulevard, Garden Town: over 15 vehicles detected in a single frame.", ("DENSE SCENE", GREEN), 1.0),
        ("clip_06_3s.mp4", 0.0, 5.8, "A qingqi recognised correctly (red box), with the motorcycles around it.", ("QINGQI", RED), 1.0),
        ("clip_02_17s.mp4", 0.05, 2.3, "Market street: a donkey cart recognised (yellow box), in slow motion.", ("DONKEY CART", YEL), 0.4)]
DXF = 0.45
PX, PY, PW, PH = 240, 140, 1440, 810
_dem = {}
_shadow = None
_rmask = None
def demo_segments():
    segs, t0 = [], 0.0
    for i, (fn, st, d, cap, tag, sp) in enumerate(DEMO):
        segs.append((t0, d, fn, st, (cap, tag))); t0 += d - (DXF if i < len(DEMO) - 1 else 0)
    return segs, t0
def demo_dur(): return demo_segments()[1]

def s_demo(t, tg):
    global _shadow, _rmask
    if t == 0: _dem.clear()
    if _shadow is None:
        sh = Image.new("L", (W, H), 0); ImageDraw.Draw(sh).rounded_rectangle([PX, PY + 14, PX + PW, PY + PH + 14], 22, fill=150)
        _shadow = sh.filter(ImageFilter.GaussianBlur(26))
        _rmask = Image.new("L", (PW, PH), 0); ImageDraw.Draw(_rmask).rounded_rectangle([0, 0, PW - 1, PH - 1], 20, fill=255)
    base = bg_at(tg)
    base.paste(Image.new("RGB", (W, H), (0, 0, 0)), (0, 0), _shadow)
    segs, _ = demo_segments()
    imgs = []
    for i, (s0, d, fn, st, cap) in enumerate(segs):
        if s0 <= t < s0 + d or (i == len(segs) - 1 and t >= s0):
            if i not in _dem: _dem[i] = Reader(CLIPS + fn, st)
            fr = _dem[i].at((t - s0) * DEMO[i][5])
            w = clamp((t - s0) / DXF) if i > 0 else 1.0
            imgs.append((Image.fromarray(cv2.cvtColor(cv2.resize(fr, (PW, PH), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)), w, cap))
    panel = imgs[0][0]; cap_a = [(imgs[0][2], 1.0)]
    for im, w, cap in imgs[1:]:
        panel = Image.blend(panel, im, ease_io(w)); cap_a = [(cap_a[0][0], 1 - ease_io(w)), (cap, ease_io(w))]
    base.paste(panel, (PX, PY), _rmask)
    # live pill inside the panel
    pill = [1170, 41, 1600, 85]
    shape(base, "rrect", pill, CARD, 1.0, r=22)
    shape(base, "rrect", pill, LINE, 1.0, r=22, width=2, outline=True)
    shape(base, "ellipse", [pill[0] + 18, 56, pill[0] + 32, 70], GREEN, 1.0)
    txt(base, (pill[0] + 44, 63), "OUR MODEL  ·  YOLO26m + ByteTrack", F("SemiBold", 21), CREAM, 1.0, anchor="lm", rise=0)
    for (cap, tag), a in cap_a:
        tw = int(F("Bold", 20).getlength(tag[0])) + 36
        shape(base, "rrect", [PX, 975, PX + tw, 1009], tag[1], a, r=17)
        txt(base, (PX + tw // 2, 992), tag[0], F("Bold", 20), (10, 18, 34), a, anchor="mm", rise=0)
        txt(base, (PX + tw + 16, 992), cap, F("SemiBold", 28), CREAM, a, anchor="lm", rise=0)
    # segment counter dots
    for k in range(len(segs)):
        on = segs[k][0] <= t < segs[k][0] + segs[k][1] - (DXF / 2 if k < len(segs) - 1 else -1)
        shape(base, "ellipse", [PX + PW - 14 - 22 * (len(segs) - 1 - k), PY - 28, PX + PW - 4 - 22 * (len(segs) - 1 - k), PY - 18], GOLD if on else LINE, 1.0)
    lx = PX + PW
    ly = 1040
    for lab, c in (("other vehicles", GREEN), ("donkey cart", YEL), ("qingqi", RED)):
        f = F("Regular", 24); lx -= int(f.getlength(lab)); txt(base, (lx, ly), lab, f, MUTED, 1.0, anchor="lm", rise=0)
        lx -= 30; shape(base, "rrect", [lx, ly - 10, lx + 20, ly + 10], c, 1.0, r=4); lx -= 32
    return base

def s_conclusion(t, tg):
    base = bg_at(tg)
    head(base, (120, 160), "What we found", F("ExtraBold", 64), CREAM, t, 0.2)
    cards = [(13, "%", "lower counting error", "YOLO26 0.452 vs GPT-4o 0.519. Qwen v3 is 11% lower (0.463).", GREEN),
             (88, "%", "of vehicles found", "by fine-tuned Qwen v3, against 60% for GPT-4o and 61% for Claude.", (84, 162, 255)),
             (833, "", "local images", "were enough to fine-tune both models on Pakistani traffic.", GOLD)]
    cw, gap, y0 = 532, 42, 300
    for i, (n, suf, lab, desc, col) in enumerate(cards):
        t0 = 0.8 + 0.7 * i; a = ramp(t, t0, .7); x = 120 + i * (cw + gap); dy = int((1 - a) * 40)
        if a <= 0: continue
        shape(base, "rrect", [x, y0 + dy, x + cw, y0 + 440 + dy], CARD, a, r=18)
        shape(base, "rrect", [x, y0 + dy, x + cw, y0 + 440 + dy], LINE, a, r=18, width=2, outline=True)
        shape(base, "rect", [x + 34, y0 + 36 + dy, x + 34 + 60 * ramp(t, t0 + .2), y0 + 42 + dy], col, a)
        v = int(round(n * ease((t - (t0 + .2)) / 1.2)))
        txt(base, (x + 28, y0 + 66 + dy), f"{v:,}{suf}", F("ExtraBold", 120), col, a, rise=0)
        txt(base, (x + 34, y0 + 220 + dy), lab, F("Bold", 36), CREAM, a, rise=0)
        for j, ln in enumerate(wrap(desc, F("Regular", 26), cw - 68)):
            txt(base, (x + 34, y0 + 280 + 38 * j + dy), ln, F("Regular", 26), MUTED, a, rise=0)
    a = ramp(t, 3.6)
    shape(base, "rrect", [120, 800, 1800, 900], CARD, a, r=14); shape(base, "rect", [120, 800, 127, 900], GOLD, a)
    txt(base, (152, 832), "Models fine-tuned on our own local data count Pakistani traffic", F("SemiBold", 31), GOLD, a, anchor="lm", rise=0)
    txt(base, (152, 870), "more accurately than general-purpose GPT-4o and Claude.", F("SemiBold", 31), GOLD, a, anchor="lm", rise=0)
    return base

def s_next(t, tg):
    base = bg_at(tg)
    head(base, (120, 160), "What comes next", F("ExtraBold", 64), CREAM, t, 0.2)
    rows = [("YOLO26 v2 for rare vehicles", "More qingqi and donkey cart footage is being collected and labelled."),
            ("Stronger evidence", "Repeat the training runs and test more open-weight vision-language models."),
            ("A practical traffic system (proposed)", "YOLO counts traffic on roadside hardware; a VLM explains selected frames for operators.")]
    for i, (h1, d1) in enumerate(rows):
        t0 = 0.8 + 0.6 * i; a = ramp(t, t0, .6); y = 330 + i * 200; dx = int((1 - a) * 60)
        if a <= 0: continue
        r = 34 * (0.6 + 0.4 * ease((t - t0) / .4))
        shape(base, "ellipse", [158 - r, y + 40 - r, 158 + r, y + 40 + r], GOLD, a)
        txt(base, (158, y + 40), str(i + 1), F("ExtraBold", 34), (10, 18, 34), a, anchor="mm", rise=0)
        txt(base, (230 + dx, y + 6), h1, F("Bold", 42), CREAM, a, rise=0)
        txt(base, (230 + dx, y + 66), d1, F("Regular", 29), MUTED, a, rise=0)
        if i < 2: vline(base, 158, y + 84, y + 200 - 4, LINE, a * ramp(t, t0 + .3), 2)
    return base

def s_end(t, tg):
    base = bg_at(tg)
    logo(base, W // 2, 150, 150, ramp(t, 0.1), anchor="c")
    txt(base, (W // 2, 360), "Thank you", F("ExtraBold", 110), CREAM, ramp(t, 0.5), anchor="ma")
    txt(base, (W // 2, 510), "Questions are welcome.", F("Medium", 38), MUTED, ramp(t, 0.8), anchor="ma")
    shape(base, "rect", [W // 2 - 60, 600, W // 2 + 60, 604], GOLD, ramp(t, 1.0))
    a = ramp(t, 1.2)
    txt(base, (W // 2, 650), "Hammad Mehdi  (261039023)      ·      Anique Bhatti  (261903413)", F("SemiBold", 32), CREAM, a, anchor="ma")
    txt(base, (W // 2, 708), "Advisor: Umber Nisar", F("Regular", 28), (200, 208, 222), ramp(t, 1.4), anchor="ma")
    txt(base, (W // 2, 752), "Department of Computer Science  ·  Forman Christian College (A Chartered University), Lahore", F("Regular", 26), MUTED, ramp(t, 1.5), anchor="ma")
    a = ramp(t, 1.9)
    txt(base, (W // 2, 960), "Results: PK-Traffic Subset B, 427 held-out images.  Demo and photos: recorded YOLO26m output on public YouTube street videos from Pakistan, used for demonstration only.", F("Regular", 20), DIM, a, anchor="ma", rise=0)
    return base

SCENES = [("title", 6.5, s_title), ("problem", 9.0, s_problem), ("method", 8.5, s_method), ("test", 6.5, s_test),
          ("results", 10.0, s_results), ("hard", 7.5, s_hard), ("demo", None, s_demo), ("conclusion", 9.5, s_conclusion), ("next", 8.0, s_next), ("end", 7.0, s_end)]

def timeline():
    tl, t0 = [], 0.0
    for i, (n, d, fn) in enumerate(SCENES):
        d = d if d is not None else demo_dur()
        tl.append((t0, d, n, fn)); t0 += d - XF
    return tl, t0 + XF
TL, TOTAL = timeline()

def frame_at(tg):
    act = [(s0, d, n, fn) for (s0, d, n, fn) in TL if s0 <= tg < s0 + d]
    if not act: act = [TL[-1]]
    s0, d, n, fn = act[0]
    im = fn(tg - s0, tg)
    w, n1 = 0.0, None
    if len(act) > 1:
        s1, d1, n1, fn1 = act[1]
        w = ease_io((tg - s1) / XF)
        im = Image.blend(im, fn1(tg - s1, tg), w)
        sw = math.sin(math.pi * w)
        if sw > 0.02:
            xs = int(W * (0.1 + 0.8 * w))
            shape(im, "rect", [xs - 2, 0, xs + 2, H], GOLD, 0.85 * sw)
            shape(im, "rect", [xs - 26, 0, xs + 26, H], GOLD, 0.10 * sw)
    c0, c1 = CHROME.get(n), CHROME.get(n1) if n1 else None
    if n1 is None:
        if c0:
            a = ramp(tg - s0, 0.0, .5) if n == "problem" else 1.0
            chrome_static(im, a, c0[2]); chrome_label(im, c0[0], c0[1], a, c0[2])
    elif c0 and c1:
        chrome_static(im, 1.0, c0[2] and c1[2])
        if c0[2] != c1[2]:
            txt(im, (120, 1030), "PK-Traffic  ·  Final Year Project  ·  Department of Computer Science, FCCU", F("Regular", 20), DIM, (1 - w) if c0[2] else w, rise=0)
        if w < 0.5: chrome_label(im, c0[0], c0[1], 1 - 2 * w, c0[2])
        else: chrome_label(im, c1[0], c1[1], 2 * w - 1, c1[2])
    elif c0 or c1:
        c, a = (c0, 1 - w) if c0 else (c1, w)
        chrome_static(im, a, c[2]); chrome_label(im, c[0], c[1], a, c[2])
    progress(im, tg)
    if tg < 0.5: im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, tg / 0.5)
    if tg > TOTAL - 0.8: im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, clamp((TOTAL - tg) / 0.8))
    return im

# ------------------------------------------------------------------ music: soft pad + gentle piano notes + reverb
def music(path, dur):
    sr = 44100; n = int(sr * dur); t = np.arange(n) / sr
    prog = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]          # Am F C G (MIDI)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    seg = 4.0
    L = np.zeros(n); R = np.zeros(n)
    for k in range(int(dur / seg) + 2):
        ch = prog[k % 4]; s0 = k * seg
        i0, i1 = int(s0 * sr), min(n, int((s0 + seg + 2.0) * sr))
        if i0 >= n: break
        tt = t[i0:i1] - s0
        env = np.minimum(1, tt / 1.2) * np.clip((seg + 2.0 - tt) / 2.0, 0, 1)
        for m in ch:
            f = hz(m)
            for det, C in ((0.998, L), (1.002, R)):
                C[i0:i1] += env * 0.05 * (np.sin(2 * np.pi * f * det * tt) + 0.25 * np.sin(2 * np.pi * 2 * f * det * tt))
        b = hz(ch[0] - 12)
        L[i0:i1] += env * 0.07 * np.sin(2 * np.pi * b * tt); R[i0:i1] += env * 0.07 * np.sin(2 * np.pi * b * tt)
        # soft piano arpeggio
        for j, m in enumerate((ch[0] + 12, ch[1] + 12, ch[2] + 12, ch[1] + 12)):
            p0 = s0 + j * 1.0; q0 = int(p0 * sr); q1 = min(n, q0 + int(2.5 * sr))
            if q0 >= n: continue
            u = t[q0:q1] - p0; f = hz(m)
            e = np.exp(-u * 2.2) * np.minimum(1, u / 0.005)
            note = e * (np.sin(2 * np.pi * f * u) + 0.4 * np.sin(2 * np.pi * 2 * f * u) * np.exp(-u * 3) + 0.15 * np.sin(2 * np.pi * 3 * f * u) * np.exp(-u * 5))
            pan = 0.35 + 0.3 * (j % 2)
            L[q0:q1] += note * 0.05 * (1 - pan); R[q0:q1] += note * 0.05 * pan
    # simple reverb: convolve with decaying noise
    rng = np.random.default_rng(1); ir_len = int(1.8 * sr)
    ir = rng.standard_normal(ir_len) * np.exp(-np.arange(ir_len) / sr * 3.0); ir /= np.abs(ir).sum() / 6
    def conv(x):
        N = 1 << int(np.ceil(np.log2(len(x) + ir_len)))
        return np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:len(x)]
    L = 0.75 * L + 0.25 * conv(L); R = 0.75 * R + 0.25 * conv(R)
    fade = np.minimum(1, t / 2.5) * np.clip((dur - t) / 3.5, 0, 1)
    st = np.stack([L * fade, R * fade], 1); st = st / np.abs(st).max() * 0.32
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr); w.writeframes((st * 32767).astype("<i2").tobytes())

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if mode == "preview":
        os.makedirs(os.path.join(HERE, "prev"), exist_ok=True)
        for s0, d, n, fn in TL:
            for frac in ([0.75] if n != "demo" else [0.2, 0.55, 0.9]):
                tl = d * frac; fn(0, s0)              # reset readers
                im = frame_at(s0 + tl); im.save(os.path.join(HERE, "prev", f"{n}_{int(frac * 100)}.png"))
        # a crossfade frame
        s0, d, n, fn = TL[2]; TL[1][3](0, 0); frame_at(s0 + XF * 0.3).save(os.path.join(HERE, "prev", "xfade.png"))
        s0, d, n, fn = TL[1]; TL[0][3](0, 0); frame_at(s0 + XF * 0.5).save(os.path.join(HERE, "prev", "xfade_title.png"))
        print("total", round(TOTAL, 2), [(n, round(s0, 2), round(d, 2)) for s0, d, n, _ in TL]); return
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    silent = os.path.join(HERE, "out", "video_silent.mp4"); tmp = silent + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-g", "60", "-an", tmp], stdin=subprocess.PIPE)
    nfr = int(round(TOTAL * FPS))
    for k in range(nfr):
        p.stdin.write(np.asarray(frame_at(k / FPS)).tobytes())
        if k % 300 == 0: print("frame", k, "of", nfr, flush=True)
    p.stdin.close()
    if p.wait() != 0: raise SystemExit("ffmpeg failed")
    os.replace(tmp, silent)
    wav = os.path.join(HERE, "out", "music.wav"); music(wav, nfr / FPS)
    final = os.path.join(HERE, "out", "PK-Traffic_Defense_Video_v3.mp4"); tmp = final + ".part.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", tmp], check=True)
    os.replace(tmp, final); print("done", final, nfr / FPS)

if __name__ == "__main__":
    main()
