"""Logic for the PK-Traffic live detector. No Streamlit in here, so it can be tested alone."""
import os
import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- lap shim
# ByteTrack needs the `lap` package. On some Windows PCs, Application Control blocks lap's
# compiled file (_lapjv.dll) and tracking crashes. If `lap` cannot load, we plug in a
# drop-in replacement made with scipy (same answer, a little slower).
def _hungarian(a):
    """Minimum-cost assignment on a square matrix, numpy only (used if scipy is missing)."""
    N = a.shape[0]
    INF = 1e18
    u = np.zeros(N + 1)
    v = np.zeros(N + 1)
    p = np.zeros(N + 1, dtype=int)
    way = np.zeros(N + 1, dtype=int)
    for i in range(1, N + 1):
        p[0] = i
        j0 = 0
        minv = np.full(N + 1, INF)
        used = np.zeros(N + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = a[i0 - 1, :] - u[i0] - v[1:]
            free = ~used[1:]
            upd = free & (cur < minv[1:])
            mv = minv[1:]
            wy = way[1:]
            mv[upd] = cur[upd]
            wy[upd] = j0
            cand = np.where(free, mv, INF)
            j1 = int(cand.argmin()) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            mv[free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows = np.zeros(N, dtype=int)
    for j in range(1, N + 1):
        rows[p[j] - 1] = j - 1
    return np.arange(N), rows


def _install_lap_shim():
    import sys
    import types
    try:
        import lap  # noqa: F401
        return
    except Exception:
        pass
    for k in [k for k in sys.modules if k == "lap" or k.startswith("lap.")]:
        del sys.modules[k]
    try:
        from scipy.optimize import linear_sum_assignment as solve
    except Exception:
        solve = _hungarian

    def lapjv(cost, extend_cost=False, cost_limit=np.inf, return_cost=True):
        # return_cost=False -> (x, y) only; ultralytics calls it that way
        cost = np.asarray(cost, dtype=np.float64)
        n, m = cost.shape
        big = np.full((n + m, n + m), cost_limit / 2.0 if np.isfinite(cost_limit) else float(cost.max() + 1.0 if cost.size else 1.0))
        big[n:, m:] = 0.0
        big[:n, :m] = cost
        r, c = solve(big)
        x = np.full(n, -1, dtype=int)
        y = np.full(m, -1, dtype=int)
        for i, j in zip(r, c):
            if i < n and j < m:
                x[i], y[j] = j, i
        if not return_cost:
            return x, y
        tot = float(sum(cost[i, x[i]] for i in range(n) if x[i] >= 0))
        return tot, x, y

    mod = types.ModuleType("lap")
    mod.__version__ = "0.5.12"
    mod.lapjv = lapjv
    sys.modules["lap"] = mod


_install_lap_shim()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# BGR colours. The two new classes are drawn thick and loud on purpose.
RARE_COL = {"qingqi": (0, 0, 255), "donkey_cart": (0, 255, 255)}
OTHER_COL = (80, 200, 80)

CLASSES8 = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "qingqi", "donkey_cart", "bicycle"]
MODELS5 = {
    "gpt4o": "GPT-4o (zero-shot)",
    "claude": "Claude (zero-shot)",
    "qwen2": "Qwen2-VL + LoRA v2",
    "qwen3": "Qwen2-VL + LoRA v3",
    "yolo26": "YOLO26m (fine-tuned)",
}


# ---------------------------------------------------------------- model files
def find_weights():
    """Return a list of .pt files near the dashboard folder (newest first)."""
    roots = [HERE, os.path.dirname(HERE)]
    found = []
    for r in roots:
        for dp, dn, fn in os.walk(r):
            # do not walk into big/irrelevant folders
            dn[:] = [d for d in dn if d not in (".venv", "venv", "__pycache__", "_draft_do_not_use", "lahore_traffic_videos")]
            if dp.count(os.sep) - r.count(os.sep) > 2:
                dn[:] = []
            for f in fn:
                if f.lower().endswith(".pt"):
                    found.append(os.path.join(dp, f))
    found = sorted(set(found), key=lambda p: -os.path.getmtime(p))
    return found


# ---------------------------------------------------------------- speed settings
def pick_device():
    """GPU if there is one (much faster, uses half precision), otherwise CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return dict(device=0, half=True, name=torch.cuda.get_device_name(0))
    except Exception:
        pass
    return dict(device="cpu", half=False, name="CPU")


def _dev_kw(dev):
    """Arguments for predict/track. Only GPUs get half precision (CPU stays default, no warning)."""
    kw = dict(device=dev["device"])
    if dev["half"]:
        kw["half"] = True
    return kw


# Speed presets: image size for the detector, process every Nth frame, shrink big videos.
PRESETS = {
    "Fast": dict(imgsz=480, stride=3, max_side=960),
    "Balanced": dict(imgsz=640, stride=2, max_side=1280),
    "Accurate": dict(imgsz=960, stride=1, max_side=1280),
}


# ---------------------------------------------------------------- detections
def result_to_dets(result, names):
    """Turn one ultralytics Results object into a plain list of dicts."""
    dets = []
    b = result.boxes
    if b is None or len(b) == 0:
        return dets
    xyxy = b.xyxy.cpu().numpy()
    cls = b.cls.int().cpu().tolist()
    conf = b.conf.cpu().tolist()
    ids = b.id.int().cpu().tolist() if getattr(b, "id", None) is not None else [None] * len(cls)
    for (x1, y1, x2, y2), k, c, t in zip(xyxy, cls, conf, ids):
        dets.append(dict(cls=names[k], conf=float(c), box=(float(x1), float(y1), float(x2), float(y2)), id=t))
    return dets


def count_dets(dets):
    out = {}
    for d in dets:
        out[d["cls"]] = out.get(d["cls"], 0) + 1
    return out


def draw_dets(img, dets, show_conf=True, show_id=True):
    """Draw boxes on a BGR image (in place) and return it."""
    h, w = img.shape[:2]
    scale = max(0.6, w / 1280)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        rare = d["cls"] in RARE_COL
        col = RARE_COL.get(d["cls"], OTHER_COL)
        th = max(3, int(5 * scale)) if rare else max(1, int(2 * scale))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
        lab = d["cls"]
        if show_id and d.get("id") is not None:
            lab += f" #{d['id']}"
        if show_conf:
            lab += f" {d['conf']:.2f}"
        (tw, thh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, 1)
        y0 = max(y1, thh + 6)
        cv2.rectangle(img, (x1, y0 - thh - 6), (x1 + tw + 4, y0), col, -1)
        cv2.putText(img, lab, (x1 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def draw_panel(img, now, total, title="in view / counted"):
    """Small counts panel in the top-left corner."""
    scale = max(0.7, img.shape[1] / 1280)
    classes = sorted(set(now) | {c for c, n in total.items() if n})
    lines = [title] + [f"{c:12s} {now.get(c, 0):2d} / {total.get(c, 0):3d}" for c in classes]
    lines.append(f"{'TOTAL':12s} {sum(now.values()):2d} / {sum(total.values()):3d}")
    fs, th = 0.55 * scale, max(1, int(round(1.4 * scale)))
    lh, pad = int(26 * scale), int(8 * scale)
    w = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0] for t in lines)) + 2 * pad
    h = lh * len(lines) + pad
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    for i, t in enumerate(lines):
        col = RARE_COL.get(t.split()[0], (255, 255, 255))
        cv2.putText(img, t, (pad, lh * (i + 1) - int(6 * scale)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
    return img


def predict_image(model, img_bgr, conf, imgsz):
    """Run the detector on one BGR image. Returns (annotated copy, dets).
    agnostic_nms: one vehicle can never get two boxes with two different class names."""
    dev = pick_device()
    r = model.predict(img_bgr, conf=conf, imgsz=imgsz, agnostic_nms=True, verbose=False, **_dev_kw(dev))[0]
    dets = result_to_dets(r, model.names)
    return draw_dets(img_bgr.copy(), dets), dets


# ---------------------------------------------------------------- one vehicle = one count
class TrackBook:
    """Remembers every tracker ID so each real vehicle is counted ONCE.

    * A vehicle is "confirmed" only after it was seen in `min_hits` processed frames AND its
      average confidence is at least `min_conf`. One-frame flickers are never counted.
    * Its class is decided by a confidence-weighted vote over all its frames, so a track that
      flips between 'rickshaw' and 'qingqi' ends up with one stable class.
    * Optional counting line (fraction of the frame height): a vehicle is counted when its
      centre crosses the line, once per ID.
    """

    def __init__(self, min_hits=3, min_conf=0.5, line=None):
        self.min_hits, self.min_conf, self.line = min_hits, min_conf, line
        self.t = {}            # id -> dict(votes, n, sum_conf, last_cy, crossed)

    def update(self, dets, frame_h):
        for d in dets:
            if d["id"] is None:
                continue
            t = self.t.setdefault(d["id"], dict(votes={}, n=0, sum_conf=0.0, last_cy=None, crossed=False))
            t["n"] += 1
            t["sum_conf"] += d["conf"]
            t["votes"][d["cls"]] = t["votes"].get(d["cls"], 0.0) + d["conf"]
            cy = (d["box"][1] + d["box"][3]) / 2
            if self.line is not None and t["last_cy"] is not None:
                ly = self.line * frame_h
                if (t["last_cy"] - ly) * (cy - ly) < 0:
                    t["crossed"] = True
            t["last_cy"] = cy

    def confirmed(self, tid):
        t = self.t.get(tid)
        return bool(t) and t["n"] >= self.min_hits and t["sum_conf"] / t["n"] >= self.min_conf

    def cls_of(self, tid):
        v = self.t[tid]["votes"]
        return max(v, key=v.get)

    def counted(self, tid):
        """Does this vehicle count in the final total?"""
        if not self.confirmed(tid):
            return False
        return self.t[tid]["crossed"] if self.line is not None else True

    def totals(self):
        out = {}
        for tid in self.t:
            if self.counted(tid):
                c = self.cls_of(tid)
                out[c] = out.get(c, 0) + 1
        return out

    def stable_dets(self, dets):
        """Detections of confirmed vehicles only, relabelled with the voted class and the track's mean conf."""
        out = []
        for d in dets:
            if d["id"] is not None and self.confirmed(d["id"]):
                t = self.t[d["id"]]
                out.append(dict(d, cls=self.cls_of(d["id"]), conf=t["sum_conf"] / t["n"]))
        return out


# ---------------------------------------------------------------- heat map
HEAT_STEP = 4   # the heat grid is 4x smaller than the frame (fast, and smooth enough)


class HeatMap:
    """Where do vehicles spend time? One point per vehicle per processed frame, at the
    bottom-centre of its box (where it touches the road). A stopped vehicle adds many points."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.gw, self.gh = max(1, w // HEAT_STEP), max(1, h // HEAT_STEP)
        self.grids = {}      # class name -> float32 grid
        self.bg = None       # slowly updated background (moving vehicles fade out)

    def add(self, dets):
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            gx = int(min(self.gw - 1, max(0, (x1 + x2) / 2 / HEAT_STEP)))
            gy = int(min(self.gh - 1, max(0, y2 / HEAT_STEP)))
            g = self.grids.setdefault(d["cls"], np.zeros((self.gh, self.gw), np.float32))
            g[gy, gx] += 1.0

    def add_background(self, frame_bgr):
        small = frame_bgr.astype(np.float32)
        if self.bg is None:
            self.bg = small
        else:
            cv2.accumulateWeighted(small, self.bg, 0.08)

    def background(self):
        return None if self.bg is None else np.clip(self.bg, 0, 255).astype(np.uint8)

    def combined(self, classes=None):
        gs = [g for c, g in self.grids.items() if classes is None or c in classes]
        return sum(gs) if gs else np.zeros((self.gh, self.gw), np.float32)


def render_heatmap(bg_bgr, grid, alpha=0.6, sigma=None):
    """Blend a density grid over a background image. Returns an RGB image for Streamlit."""
    h, w = bg_bgr.shape[:2]
    big = cv2.resize(grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sigma = sigma or max(8, w / 40)
    big = cv2.GaussianBlur(big, (0, 0), sigma)
    top = np.percentile(big[big > 0], 99) if (big > 0).any() else 0
    out = bg_bgr.copy()
    if top > 0:
        norm = np.clip(big / top, 0, 1)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        a = (np.clip(norm * 1.6, 0, 1) * alpha)[..., None]      # transparent where nothing happened
        out = (color * a + bg_bgr * (1 - a)).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- video
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_h264(src, dst):
    """Re-encode so every browser can play it. Returns True if it worked."""
    exe = ffmpeg_exe()
    if not exe:
        return False
    rc = subprocess.run([exe, "-y", "-loglevel", "error", "-i", src, "-vcodec", "libx264", "-preset", "ultrafast",
                         "-pix_fmt", "yuv420p", "-crf", "26", dst]).returncode
    return rc == 0 and os.path.exists(dst)


def process_video(model, in_path, out_path, imgsz=640, stride=2, max_side=1280, max_frames=None,
                  min_conf=0.5, min_hits=3, line=None, det_conf=0.25,
                  progress_cb=None, preview_cb=None, preview_every=15):
    """Detect + track (ByteTrack) and count every vehicle once. Writes an annotated mp4 (mp4v).

    `model` must be a FRESH YOLO object for this video so the tracker starts clean.
    stride=2 means the detector runs on every 2nd frame (about 2x faster); the output video
    keeps the original speed because it is written at fps/stride.
    Returns dict: frames (processed), fps, timeline, totals (counted once per class),
    frames_with, size, confirmed_tracks, dropped_tracks, heat (HeatMap).
    """
    dev = pick_device()
    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:
        fps = 25.0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    todo = (total + stride - 1) // stride if total else 0
    sc = min(1.0, max_side / max(W0, H0))
    W, H = int(round(W0 * sc / 2) * 2), int(round(H0 * sc / 2) * 2)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (W, H))
    names = model.names
    book = TrackBook(min_hits=min_hits, min_conf=min_conf, line=line)
    frames_with = {n: 0 for n in names.values()}
    rows = []
    heat = HeatMap(W, H)
    read = done = 0
    while True:
        ok = cap.grab()
        if not ok or (max_frames and read >= max_frames):
            break
        if read % stride:
            read += 1
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        if (W, H) != (W0, H0):
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        r = model.track(fr, persist=True, tracker="bytetrack.yaml", conf=det_conf, imgsz=imgsz,
                        agnostic_nms=True, verbose=False, **_dev_kw(dev))[0]
        dets = result_to_dets(r, names)
        book.update(dets, H)
        shown = book.stable_dets(dets)
        now = count_dets(shown)
        for c in now:
            frames_with[c] += 1
        heat.add(shown)
        if done % 8 == 0:
            heat.add_background(fr)
        draw_dets(fr, shown)
        if line is not None:
            cv2.line(fr, (0, int(line * H)), (W, int(line * H)), (255, 255, 255), 2)
        draw_panel(fr, now, book.totals(), "in view / counted once")
        vw.write(fr)
        rows.append(dict(frame=read, second=round(read / fps, 2), **{n: now.get(n, 0) for n in names.values()}))
        read += 1
        done += 1
        if progress_cb:
            progress_cb(done, todo)
        if preview_cb and done % preview_every == 0:
            preview_cb(fr)
    cap.release()
    vw.release()
    confirmed = sum(1 for tid in book.t if book.confirmed(tid))
    return dict(frames=done, fps=fps, timeline=pd.DataFrame(rows), totals=book.totals(),
                frames_with=frames_with, size=(W, H), device=dev["name"],
                confirmed_tracks=confirmed, dropped_tracks=len(book.t) - confirmed, heat=heat)


# ---------------------------------------------------------------- benchmark tab
def load_bench():
    out = {}
    for k in ("summary", "per_image", "pairs"):
        p = os.path.join(DATA, k + ".csv")
        out[k] = pd.read_csv(p) if os.path.exists(p) else None
    return out


def class_f1_table(per_image):
    """Per-class F1 by count matching (TP=min(g,p), FP=max(0,p-g), FN=max(0,g-p))."""
    rows = []
    for m in MODELS5:
        row = {"model": MODELS5[m]}
        for c in CLASSES8:
            g = per_image["gt_" + c].astype(float).to_numpy()
            p = per_image[f"{m}_{c}"].astype(float).to_numpy()
            tp = np.minimum(g, p).sum()
            fp = np.maximum(0, p - g).sum()
            fn = np.maximum(0, g - p).sum()
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            row[c] = round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def image_errors(per_image, model_id):
    p = sum(per_image[f"{model_id}_{c}"].astype(int) for c in CLASSES8)
    g = per_image["gt_total"].astype(int) if "gt_total" in per_image else sum(per_image["gt_" + c].astype(int) for c in CLASSES8)
    df = per_image[["filename", "city", "time_of_day"]].copy()
    df["true"], df["predicted"] = g, p
    df["error"] = p - g
    df["abs_error"] = df["error"].abs()
    return df
