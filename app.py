"""
app.py  (Member 5)  ->  run with:  streamlit run app.py
Dashboard: choose images, set sensitivity + ROI, run analysis,
see Before | After | Annotated, metric cards, and saved history.
"""
import glob
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from database import init_db, insert_analysis, fetch_all_analyses
from pipeline import run_analysis, check_modules

SAMPLE_DIR = "sample_images"
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
for folder in (SAMPLE_DIR, UPLOAD_DIR, OUTPUT_DIR):
    os.makedirs(folder, exist_ok=True)

st.set_page_config(page_title="Satellite Image Change Viewer", layout="wide")
init_db()

st.title("🛰️ Satellite Image Change Viewer")
ready, why = check_modules()
if not ready:
    st.warning(
        "Demo mode: some member files (cv_diff / object_detector / ocr_metadata / "
        "spatial_logic) are not ready yet, so a simple placeholder is used. "
        f"Reason: {why}"
    )

# ======================= SIDEBAR =======================
st.sidebar.header("1. Choose images")
source = st.sidebar.radio("Image source", ["Sample images", "Upload my own"])

before_img = None
after_img = None

if source == "Sample images":
    # Pairs must be named  <name>_before.<ext>  and  <name>_after.<ext>
    before_files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*_before.*")))
    if not before_files:
        st.sidebar.warning(
            f"No images in '{SAMPLE_DIR}/'. Run `python make_sample_images.py` "
            "or add your own pairs."
        )
    else:
        chosen = st.sidebar.selectbox(
            "Image pair",
            before_files,
            format_func=lambda p: os.path.basename(p).split("_before")[0],
        )
        after_matches = glob.glob(chosen.replace("_before", "_after").rsplit(".", 1)[0] + ".*")
        if after_matches:
            before_img = Image.open(chosen)
            after_img = Image.open(after_matches[0])
        else:
            st.sidebar.error("Matching *_after image not found.")
else:
    up_before = st.sidebar.file_uploader("Before image", type=["png", "jpg", "jpeg"])
    up_after = st.sidebar.file_uploader("After image", type=["png", "jpg", "jpeg"])
    if up_before and up_after:
        before_img = Image.open(up_before)
        after_img = Image.open(up_after)

st.sidebar.header("2. Settings")
sensitivity = st.sidebar.slider("Sensitivity", 1, 100, 60,
                                help="Higher = even small changes are detected")

roi = None
if before_img is not None:
    w, h = before_img.size
    st.sidebar.caption(f"Image size: {w} x {h} px")
    x1, x2 = st.sidebar.slider("ROI  X range (x1 - x2)", 0, w, (0, w))
    y1, y2 = st.sidebar.slider("ROI  Y range (y1 - y2)", 0, h, (0, h))
    roi = (x1, y1, x2, y2)

run_clicked = st.sidebar.button("▶ Run Analysis", type="primary",
                                disabled=(before_img is None or after_img is None))

# ======================= RUN ANALYSIS =======================
if run_clicked:
    result = run_analysis(before_img, after_img, roi, sensitivity)

    # Save the 3 images so history can show them later
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    before_path = os.path.join(UPLOAD_DIR, f"{stamp}_before.png")
    after_path = os.path.join(UPLOAD_DIR, f"{stamp}_after.png")
    annotated_path = os.path.join(OUTPUT_DIR, f"{stamp}_annotated.png")
    before_img.convert("RGB").save(before_path)
    after_img.convert("RGB").save(after_path)
    result["annotated"].save(annotated_path)

    insert_analysis({
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "before_path": before_path,
        "after_path": after_path,
        "annotated_path": annotated_path,
        "before_date": result["before_date"],
        "after_date": result["after_date"],
        "scale": result["scale"],
        "roi_x1": roi[0], "roi_y1": roi[1], "roi_x2": roi[2], "roi_y2": roi[3],
        "sensitivity": sensitivity,
        "area_pct": result["area_pct"],
        "added": result["added"],
        "removed": result["removed"],
        "net_change": result["net_change"],
    })

    # keep the result on screen even after Streamlit reruns the page
    st.session_state["last"] = {
        "before": before_img.convert("RGB"),
        "after": after_img.convert("RGB"),
        "result": result,
    }
    st.success("Analysis saved to history.")

# ======================= RESULT VIEWER =======================
st.header("Change Viewer")
last = st.session_state.get("last")

if last is None:
    st.info("Pick an image pair in the sidebar and press **Run Analysis**.")
else:
    res = last["result"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("% Area Changed", f"{res['area_pct']}%")
    m2.metric("Added (+)", res["added"])
    m3.metric("Removed (-)", res["removed"])
    m4.metric("Net Change", res["net_change"])

    o1, o2, o3 = st.columns(3)
    o1.metric("Before date", res["before_date"])
    o2.metric("After date", res["after_date"])
    o3.metric("Map scale", res["scale"])

    c1, c2, c3 = st.columns(3)
    c1.subheader("Before")
    c1.image(last["before"], width="stretch")
    c2.subheader("After")
    c2.image(last["after"], width="stretch")
    c3.subheader("Annotated Changes")
    c3.image(res["annotated"], width="stretch")

# ======================= HISTORY =======================
st.divider()
st.header("Analysis History")
history = fetch_all_analyses()

if not history:
    st.write("No saved runs yet.")
else:
    df = pd.DataFrame(history)
    show_cols = ["id", "run_time", "before_date", "after_date", "scale",
                 "sensitivity", "area_pct", "added", "removed", "net_change"]
    st.dataframe(df[show_cols], width="stretch", hide_index=True)

    run_id = st.selectbox("View a past run", df["id"].tolist())
    row = df[df["id"] == run_id].iloc[0]
    p1, p2, p3 = st.columns(3)
    for col, title, key in ((p1, "Before", "before_path"),
                            (p2, "After", "after_path"),
                            (p3, "Annotated", "annotated_path")):
        col.caption(title)
        if row[key] and os.path.exists(row[key]):
            col.image(row[key], width="stretch")
        else:
            col.warning("Image file not found.")