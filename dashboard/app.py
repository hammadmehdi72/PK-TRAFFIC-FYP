"""PK-Traffic live detector. Run with run_dashboard.bat (or: streamlit run app.py)."""
import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="PK-Traffic detector", layout="wide")
st.title("PK-Traffic detector")
st.caption("Fine-tuned YOLO26 on Pakistani street traffic. Red boxes are qingqi, yellow boxes are donkey carts.")


# ------------------------------------------------------------ sidebar
@st.cache_resource(show_spinner="Loading model...")
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def fresh_model(path):
    """A new object each time, so the video tracker starts clean."""
    from ultralytics import YOLO
    return YOLO(path)


with st.sidebar:
    st.header("Model")
    weights = core.find_weights()
    if weights:
        choice = st.selectbox("Weights found on this computer", weights, format_func=lambda p: os.path.relpath(p, os.path.dirname(core.HERE)))
    else:
        choice = ""
        st.warning("No .pt file found next to this folder.")
    custom = st.text_input("...or type the full path to a .pt file", "")
    model_path = custom.strip() or choice
    speed = st.radio("Speed", list(core.PRESETS), index=1, horizontal=True,
                     help="Fast: small images, every 3rd frame. Accurate: big images, every frame.")
    P = core.PRESETS[speed]
    conf = st.slider("Photo: minimum confidence", 0.10, 0.90, 0.35, 0.05)
    dev = core.pick_device()
    st.caption(f"Running on: **{dev['name']}**" + ("" if dev["device"] != "cpu" else " (no GPU found, so video is slow)"))
    st.caption("Higher confidence = fewer boxes, but fewer wrong ones. The paper's tables used 0.25.")

tab_img, tab_vid, tab_bench = st.tabs(["Photo", "Video", "Benchmark results"])

# ------------------------------------------------------------ photo
with tab_img:
    st.write("Upload a street photo, or take one with the camera.")
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Photo", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img")
    cam = c2.camera_input("Camera (optional)") if c2.toggle("Use camera") else None
    src = up or cam
    if src is not None:
        if not model_path:
            st.error("Pick a model file in the left panel first.")
        else:
            img = cv2.imdecode(np.frombuffer(src.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            t0 = time.time()
            ann, dets = core.predict_image(load_model(model_path), img, conf, max(P['imgsz'], 640))
            dt = time.time() - t0
            left, right = st.columns([3, 2])
            left.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), caption=f"{len(dets)} vehicles in {dt:.2f} s", use_container_width=True)
            counts = core.count_dets(dets)
            with right:
                st.subheader("Counts")
                if counts:
                    df = pd.DataFrame({"class": list(counts), "count": list(counts.values())}).sort_values("count", ascending=False)
                    st.dataframe(df, hide_index=True, use_container_width=True)
                    st.bar_chart(df.set_index("class"))
                    for rare in core.RARE_COL:
                        if rare in counts:
                            st.success(f"{counts[rare]} {rare.replace('_', ' ')} found")
                else:
                    st.info("Nothing found. Try a lower confidence.")
            if dets and st.checkbox("Show heat map of where the vehicles are"):
                hmap = core.HeatMap(img.shape[1], img.shape[0])
                hmap.add(dets)
                st.image(core.render_heatmap(img, hmap.combined(), sigma=max(20, img.shape[1] / 18)),
                         caption="Red = many vehicles close together", use_container_width=True)
            ok, buf = cv2.imencode(".jpg", ann)
            if ok:
                st.download_button("Download the annotated photo", buf.tobytes(), "annotated.jpg", "image/jpeg")

# ------------------------------------------------------------ video
with tab_vid:
    st.write("Upload a short clip. Every vehicle is tracked and **counted once**, even if it stays in view for a long time.")
    vup = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv", "m4v", "webm"], key="vid")
    a1, a2, a3 = st.columns(3)
    min_conf = a1.slider("Count only if confidence is at least", 0.30, 0.90, 0.50, 0.05,
                         help="Average confidence over all frames where the vehicle was seen.")
    min_hits = a2.slider("...and it was seen in at least N frames", 1, 10, 3,
                         help="Higher = ignores short flickers and false boxes.")
    max_sec = a3.number_input("Only the first N seconds (0 = all)", 0, 600, 20)
    use_line = st.checkbox("Count only vehicles that cross a line (good for a road with a clear direction)")
    line = st.slider("Line position (0 = top, 1 = bottom)", 0.1, 0.9, 0.6, 0.05) if use_line else None
    if vup is not None and st.button("Run on this video", type="primary"):
        if not model_path:
            st.error("Pick a model file in the left panel first.")
        else:
            tmp = tempfile.mkdtemp()
            inp = os.path.join(tmp, "in" + os.path.splitext(vup.name)[1])
            with open(inp, "wb") as f:
                f.write(vup.getvalue())
            cap = cv2.VideoCapture(inp)
            fps0 = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            max_frames = int(max_sec * fps0) if max_sec else None
            bar = st.progress(0.0, text="Starting...")
            live = st.empty()

            def on_progress(i, total):
                bar.progress(min(1.0, i / total) if total else 0.0, text=f"Processed {i}" + (f" of {total}" if total else "") + " frames")

            def on_preview(fr):
                live.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), caption="live preview", use_container_width=True)

            raw = os.path.join(tmp, "raw.mp4")
            t0 = time.time()
            res = core.process_video(fresh_model(model_path), inp, raw, imgsz=P["imgsz"], stride=P["stride"],
                                     max_side=P["max_side"], max_frames=max_frames, min_conf=min_conf,
                                     min_hits=min_hits, line=line, progress_cb=on_progress, preview_cb=on_preview)
            bar.empty()
            live.empty()
            final = os.path.join(tmp, "annotated.mp4")
            played = core.to_h264(raw, final)
            show = final if played else raw
            st.success(f"Done in {time.time() - t0:.0f} s on {res['device']} ({res['frames']} frames processed)")
            st.video(show)
            if not played:
                st.warning("Could not make a browser-friendly video. Download it and open it with VLC.")
            with open(show, "rb") as f:
                st.download_button("Download the annotated video", f.read(), "annotated.mp4", "video/mp4")

            st.subheader("Vehicles counted (each one once)")
            tot = res["totals"]
            if tot:
                tbl = pd.DataFrame({"class": list(tot), "vehicles": list(tot.values())}).sort_values("vehicles", ascending=False)
                m1, m2 = st.columns([1, 2])
                m1.metric("Total", int(sum(tot.values())))
                m2.dataframe(tbl, hide_index=True, use_container_width=True)
                for rare in core.RARE_COL:
                    if tot.get(rare):
                        st.success(f"{tot[rare]} {rare.replace('_', ' ')} counted")
            else:
                st.info("Nothing passed the filters. Lower the confidence or the number of frames.")
            st.caption(f"{res['confirmed_tracks']} tracks passed the filters, {res['dropped_tracks']} were dropped as flickers or low confidence. "
                       "If one vehicle gets a new ID after being hidden, it can still be counted twice (a tracker limit).")
            heat = res["heat"]
            bg = heat.background()
            if bg is not None and heat.grids:
                st.subheader("Heat map: where vehicles were")
                opts = ["All vehicles"] + [c for c, g in sorted(heat.grids.items()) if g.sum() > 0]
                which = st.selectbox("Show", opts, key="hm_pick")
                grid = heat.combined() if which == "All vehicles" else heat.grids[which]
                hm = core.render_heatmap(bg, grid)
                st.image(hm, caption="Red = most time spent there, blue = little. A stopped vehicle counts every frame it stays.", use_container_width=True)
                ok, buf = cv2.imencode(".png", cv2.cvtColor(hm, cv2.COLOR_RGB2BGR))
                if ok:
                    st.download_button("Download the heat map", buf.tobytes(), "heatmap.png", "image/png")
            tl = res["timeline"]
            if len(tl):
                cols = [c for c in tl.columns if c not in ("frame", "second") and tl[c].sum() > 0]
                if cols:
                    st.subheader("Vehicles in view, over time")
                    st.line_chart(tl.set_index("second")[cols])

# ------------------------------------------------------------ benchmark
with tab_bench:
    bench = core.load_bench()
    st.write("Saved results on the held-out test set (Subset B: 427 photos, 3,941 vehicles). "
             "These are not live: GPT-4o, Claude and Qwen were run earlier on Colab.")
    if bench["summary"] is None:
        st.error("data/summary.csv is missing.")
    else:
        s = bench["summary"].copy()
        show = s[["model", "macro_f1", "micro_f1", "micro_recall", "micro_precision", "mae", "mae_ci_low", "mae_ci_high", "bias_per_image"]]
        st.subheader("Scoreboard")
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.caption("MAE: lower is better. Bias: predicted minus true vehicles per photo, so negative means undercounting.")
        st.subheader("Counting error (MAE, lower is better)")
        st.bar_chart(s.set_index("model")["mae"])
    if bench["per_image"] is not None:
        pi = bench["per_image"]
        st.subheader("F1 per vehicle class")
        st.dataframe(core.class_f1_table(pi).style.background_gradient(cmap="Greens", vmin=0, vmax=1).format("{:.3f}"), use_container_width=True)
        st.caption("Rickshaw, qingqi and donkey cart are not in COCO, so they are the hard ones.")
        st.subheader("Photo by photo")
        mid = st.selectbox("Model", list(core.MODELS5), index=3, format_func=lambda k: core.MODELS5[k])
        ie = core.image_errors(pi, mid)
        st.write(f"{(ie.error == 0).mean() * 100:.0f}% of photos counted exactly, "
                 f"{(ie.error < 0).mean() * 100:.0f}% undercounted, {(ie.error > 0).mean() * 100:.0f}% overcounted.")
        st.dataframe(ie.sort_values("abs_error", ascending=False).head(15).drop(columns="abs_error"), hide_index=True, use_container_width=True)
    if bench["pairs"] is not None:
        st.subheader("Model against model (same photos)")
        st.dataframe(bench["pairs"], hide_index=True, use_container_width=True)
