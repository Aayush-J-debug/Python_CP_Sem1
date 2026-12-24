"""
pipeline.py  (Member 5)
The ONE place where app.py talks to Members 1-4.

- If all 4 member files are present and import fine, the REAL pipeline runs.
- If any file is missing / fails to import, a simple PLACEHOLDER runs instead,
  so your dashboard never breaks while others are still working.

Agreed function names (share this with the group!):
    cv_diff.py         compute_change(before_bgr, after_bgr, sensitivity)
                         -> (aligned_before, aligned_after, mask, boxes)
    object_detector.py detect_objects(image_bgr)
                         -> [[x1, y1, x2, y2, class_name, confidence], ...]
    ocr_metadata.py    extract_metadata(before_bgr, after_bgr)
                         -> {"before_date": ..., "after_date": ..., "scale": ...}
    spatial_logic.py   analyze(before, after, mask, boxes, before_objs, after_objs, roi)
                         -> {"annotated": image, "area_pct": ..., "added": ...,
                             "removed": ..., "net_change": ...}
Images between modules are OpenCV images (numpy arrays, BGR colour order).
"""
import numpy as np
from PIL import Image, ImageDraw


def check_modules():
    """Return (ready, message). ready=True means the real pipeline can run."""
    try:
        import cv2  # noqa: F401
        import cv_diff  # noqa: F401
        import object_detector  # noqa: F401
        import ocr_metadata  # noqa: F401
        import spatial_logic  # noqa: F401
    except Exception as e:  # missing file OR error inside a member's file
        return False, f"{type(e).__name__}: {e}"
    return True, ""


def run_analysis(before_img, after_img, roi, sensitivity):
    """
    before_img, after_img : PIL images
    roi                   : (x1, y1, x2, y2) in pixels
    sensitivity           : 1 to 100
    Returns dict: annotated (PIL), before_date, after_date, scale,
                  area_pct, added, removed, net_change, mode
    """
    ready, _ = check_modules()
    if ready:
        return _real_analysis(before_img, after_img, roi, sensitivity)
    return _placeholder_analysis(before_img, after_img, roi, sensitivity)


# ----------------------------------------------------------------------
# REAL pipeline (Members 1-4)
# ----------------------------------------------------------------------
def _real_analysis(before_img, after_img, roi, sensitivity):
    import cv2
    from cv_diff import compute_change
    from object_detector import detect_objects
    from ocr_metadata import extract_metadata
    from spatial_logic import analyze

    def to_bgr(pil):
        return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    def to_pil(img):
        if isinstance(img, Image.Image):
            return img
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    orig_before = to_bgr(before_img)
    orig_after = to_bgr(after_img)

    # Member 1: align + pixel difference
    before, after, mask, boxes = compute_change(orig_before, orig_after, sensitivity)
    # Member 2: object detection on both aligned images
    before_objs = detect_objects(before)
    after_objs = detect_objects(after)
    # Member 3: OCR on the ORIGINAL images (footer text is sharper there)
    meta = extract_metadata(orig_before, orig_after)
    # Member 4: ROI filtering + area math + final drawing
    out = analyze(before, after, mask, boxes, before_objs, after_objs, roi)

    return {
        "annotated": to_pil(out["annotated"]),
        "before_date": meta.get("before_date", "Not Found"),
        "after_date": meta.get("after_date", "Not Found"),
        "scale": meta.get("scale", "Not Found"),
        "area_pct": round(float(out["area_pct"]), 2),
        "added": int(out["added"]),
        "removed": int(out["removed"]),
        "net_change": int(out["net_change"]),
        "mode": "real",
    }


# ----------------------------------------------------------------------
# PLACEHOLDER (used until all member files are ready)
# ----------------------------------------------------------------------
def _placeholder_analysis(before_img, after_img, roi, sensitivity):
    x1, y1, x2, y2 = roi
    before = before_img.convert("RGB")
    after = after_img.convert("RGB").resize(before.size)

    b = np.array(before.convert("L"), dtype=np.int16)
    a = np.array(after.convert("L"), dtype=np.int16)
    mask = np.abs(b - a) > max(5, 255 - sensitivity * 2)

    roi_mask = np.zeros_like(mask)
    roi_mask[y1:y2, x1:x2] = True
    changed = mask & roi_mask
    roi_area = max(1, (x2 - x1) * (y2 - y1))
    area_pct = round(float(changed.sum()) / roi_area * 100, 2)

    arr = np.array(after).copy()
    arr[changed] = (arr[changed] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
    annotated = Image.fromarray(arr)
    ImageDraw.Draw(annotated).rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=3)

    added = int(area_pct // 2)      # fake counts (placeholder only)
    removed = int(area_pct // 4)
    return {
        "annotated": annotated,
        "before_date": "Not Found",
        "after_date": "Not Found",
        "scale": "Not Found",
        "area_pct": area_pct,
        "added": added,
        "removed": removed,
        "net_change": added - removed,
        "mode": "placeholder",
    }