import cv2
import numpy as np


def _ensure_bgr_uint8(img: np.ndarray) -> np.ndarray:
    """Convert input image to a clean 3-channel BGR uint8 array."""
    if img is None or img.size == 0:
        raise ValueError("Input image to process_pixel_diff is empty or None.")

    out = img.copy()
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)

    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.ndim == 3 and out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)

    return out


def _match_aspect_and_resize(before_img: np.ndarray, after_img: np.ndarray) -> np.ndarray:
    """
    Match after_img dimensions to before_img by center-cropping if aspect ratios
    differ by more than 2%, then resizing without stretching.
    """
    bh, bw = before_img.shape[:2]
    ah, aw = after_img.shape[:2]

    if bh == ah and bw == aw:
        return after_img.copy()

    before_aspect = bw / float(bh)
    after_aspect = aw / float(ah)
    aspect_diff = abs(before_aspect - after_aspect) / before_aspect

    resized_after = after_img
    if aspect_diff > 0.02:
        if after_aspect > before_aspect:
            new_aw = max(1, int(round(ah * before_aspect)))
            start_x = max(0, (aw - new_aw) // 2)
            resized_after = after_img[:, start_x:start_x + new_aw]
        else:
            new_ah = max(1, int(round(aw / before_aspect)))
            start_y = max(0, (ah - new_ah) // 2)
            resized_after = after_img[start_y:start_y + new_ah, :]

    interp = cv2.INTER_AREA if (resized_after.shape[1] > bw or resized_after.shape[0] > bh) else cv2.INTER_CUBIC
    return cv2.resize(resized_after, (bw, bh), interpolation=interp)


def _align_images(before_img: np.ndarray, after_img: np.ndarray):
    """
    Align after_img to before_img using ORB feature matching and RANSAC homography.
    Returns (aligned_after, valid_mask). Falls back gracefully if alignment fails.
    """
    h, w = before_img.shape[:2]
    full_valid_mask = np.full((h, w), 255, dtype=np.uint8)

    try:
        gray_before = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
        gray_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)

        orb = cv2.ORB_create(5000)
        kp_before, des_before = orb.detectAndCompute(gray_before, None)
        kp_after, des_after = orb.detectAndCompute(gray_after, None)

        if des_before is None or des_after is None or len(kp_before) < 15 or len(kp_after) < 15:
            print("[cv_diff] Warning: Insufficient features detected. Skipping homography warp.")
            return after_img.copy(), full_valid_mask

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des_after, des_before)
        matches = sorted(matches, key=lambda m: m.distance)[:200]

        if len(matches) < 15:
            print(f"[cv_diff] Warning: Only {len(matches)} good matches (< 15). Skipping homography warp.")
            return after_img.copy(), full_valid_mask

        after_pts = np.float32([kp_after[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        before_pts = np.float32([kp_before[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        H, _ = cv2.findHomography(after_pts, before_pts, cv2.RANSAC, 5.0)
        if H is None:
            print("[cv_diff] Warning: Homography matrix is None. Skipping warp.")
            return after_img.copy(), full_valid_mask

        aligned_after = cv2.warpPerspective(after_img, H, (w, h))

        # Warp a white mask the same way so black warp borders are excluded from changes
        white_src = np.full((h, w), 255, dtype=np.uint8)
        valid_mask = cv2.warpPerspective(white_src, H, (w, h))
        _, valid_mask = cv2.threshold(valid_mask, 250, 255, cv2.THRESH_BINARY)
        valid_mask = cv2.erode(valid_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)

        return aligned_after, valid_mask

    except Exception as e:
        print(f"[cv_diff] Warning: Alignment error ({e}). Falling back to resized image.")
        return after_img.copy(), full_valid_mask


def process_pixel_diff(before_img: np.ndarray, after_img: np.ndarray, threshold_val: int = 30):
    """
    Align before_img and after_img, suppress lighting/shadow differences, and
    return a binary change mask and bounding boxes for major terrain/object changes.

    Returns:
        aligned_before (np.ndarray): BGR uint8 image (reference frame).
        aligned_after (np.ndarray): BGR uint8 image warped to aligned_before.
        change_mask (np.ndarray): 2D uint8 binary mask (255 = change, 0 = no change).
        terrain_boxes (list): List of [x1, y1, x2, y2] integer coordinates.
    """
    aligned_before = _ensure_bgr_uint8(before_img)
    clean_after = _ensure_bgr_uint8(after_img)

    h, w = aligned_before.shape[:2]

    # Step 2: Match sizes by scaling/center-cropping (never stretching)
    resized_after = _match_aspect_and_resize(aligned_before, clean_after)

    # Steps 3–5: Feature-based alignment + valid-area mask
    aligned_after, valid_mask = _align_images(aligned_before, resized_after)

    # Step 6: Reduce lighting & shadow differences
    gray_before = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(aligned_after, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_before = clahe.apply(gray_before)
    clahe_after = clahe.apply(gray_after)

    blur_before = cv2.GaussianBlur(clahe_before, (5, 5), 0)
    blur_after = cv2.GaussianBlur(clahe_after, (5, 5), 0)

    # Step 7: Absolute difference, threshold, and mask out warped borders
    diff = cv2.absdiff(blur_before, blur_after)
    _, thresh_mask = cv2.threshold(diff, int(threshold_val), 255, cv2.THRESH_BINARY)
    change_mask = cv2.bitwise_and(thresh_mask, valid_mask)

    # Step 8: Clean speckle noise and merge nearby changed pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)
    change_mask = cv2.dilate(change_mask, kernel, iterations=2)

    # Step 9: Find contours and discard tiny changes (< 0.05% of image area)
    min_area = 0.0005 * (h * w)
    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    terrain_boxes = []
    filtered_mask = np.zeros_like(change_mask, dtype=np.uint8)

    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            terrain_boxes.append([int(x), int(y), int(x + bw), int(y + bh)])
            cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    change_mask = filtered_mask

    # Step 10: Return exact contract tuple (unmodified images for YOLO/spatial_logic)
    return aligned_before, aligned_after, change_mask, terrain_boxes


def _draw_change_boxes(img: np.ndarray, boxes: list, major_min_pct: float = 0.002, label_major: bool = False):
    """
    Draw bounding boxes on a copy of img (for local preview only).
    Major boxes (>= major_min_pct of image area) are drawn in orange (0, 140, 255).
    Smaller terrain boxes are drawn in yellow (0, 255, 255).
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]
    major_min_area = major_min_pct * (h * w)

    # Sort largest boxes first so #1 is always the biggest change
    sorted_boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    font_scale = max(0.5, w / 1200.0)
    text_thick = max(1, int(round(font_scale * 2)))
    major_count = 0

    for (x1, y1, x2, y2) in sorted_boxes:
        box_area = (x2 - x1) * (y2 - y1)
        is_major = box_area >= major_min_area

        if is_major:
            major_count += 1
            color = (0, 140, 255)  # Orange in BGR for major changes
            box_thick = max(2, int(round(w / 400.0)) + 1)
        else:
            color = (0, 255, 255)  # Yellow in BGR for standard terrain boxes
            box_thick = max(1, int(round(w / 500.0)))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick)

        if label_major and is_major:
            tag = f"#{major_count}"
            (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick)
            bg_x1 = max(0, x1)
            bg_x2 = min(w - 1, bg_x1 + tw + 8)
            if y1 - (th + base + 6) >= 0:
                bg_y1 = y1 - (th + base + 6)
                bg_y2 = y1
            else:
                bg_y1 = max(0, y1)
                bg_y2 = min(h - 1, bg_y1 + th + base + 6)

            cv2.rectangle(canvas, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
            cv2.putText(
                canvas,
                tag,
                (bg_x1 + 4, bg_y2 - base - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                text_thick,
                cv2.LINE_AA,
            )

    return canvas, sorted_boxes, major_count


if __name__ == "__main__":
    import os
    import sys

    # Any box >= 0.20% of image area is highlighted as a "major" change in orange.
    # Raise to 0.005 (0.50%) if you only want very large changes tagged in orange.
    MAJOR_BOX_MIN_PCT = 0.002

    if len(sys.argv) >= 3:
        before_path, after_path = sys.argv[1], sys.argv[2]
        if not (os.path.exists(before_path) and os.path.exists(after_path)):
            print(f"Error: File not found -> '{before_path}' or '{after_path}'")
            print("Usage: python cv_diff.py before_image after_image")
            sys.exit(1)
        b_img = cv2.imread(before_path, cv2.IMREAD_UNCHANGED)
        a_img = cv2.imread(after_path, cv2.IMREAD_UNCHANGED)
        if b_img is None or a_img is None:
            print(f"Error: OpenCV could not decode '{before_path}' or '{after_path}'.")
            print("If it is an animated/unsupported .webp, convert it to .jpg first.")
            sys.exit(1)
    else:
        before_path = "sample_images/port1_before.jpg"
        after_path = "sample_images/port1_after.jpg"
        if os.path.exists(before_path) and os.path.exists(after_path):
            b_img = cv2.imread(before_path, cv2.IMREAD_UNCHANGED)
            a_img = cv2.imread(after_path, cv2.IMREAD_UNCHANGED)
        else:
            print("No image paths provided and default sample images not found.")
            print("Usage: python cv_diff.py before_image after_image")
            print("Running quick synthetic self-test instead...")
            b_img = np.full((600, 800, 3), 120, dtype=np.uint8)
            cv2.rectangle(b_img, (100, 100), (250, 250), (80, 140, 80), -1)
            a_img = np.clip(b_img.astype(np.int16) + 25, 0, 255).astype(np.uint8)
            cv2.rectangle(a_img, (500, 300), (620, 440), (220, 60, 60), -1)

    rows = []
    t30_detail = None

    for t in (15, 30, 60):
        aligned_b, aligned_a, mask, boxes = process_pixel_diff(b_img, a_img, threshold_val=t)
        pct = (cv2.countNonZero(mask) / mask.size) * 100.0
        img_area = aligned_b.shape[0] * aligned_b.shape[1]

        # Draw boxes on copies of Aligned After AND Mask (leaving aligned_b clean)
        after_boxed, sorted_boxes, major_count = _draw_change_boxes(
            aligned_a, boxes, major_min_pct=MAJOR_BOX_MIN_PCT, label_major=(t == 30)
        )
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_boxed, _, _ = _draw_change_boxes(
            mask_bgr, boxes, major_min_pct=MAJOR_BOX_MIN_PCT, label_major=False
        )

        print(f"Threshold {t}: {len(boxes)} total box(es) | {major_count} major (>={MAJOR_BOX_MIN_PCT * 100:.2f}%) | {pct:.2f}% changed")

        if t == 30:
            for idx, (x1, y1, x2, y2) in enumerate(sorted_boxes[:major_count], start=1):
                box_pct = ((x2 - x1) * (y2 - y1) / img_area) * 100.0
                print(f"   Major #{idx}: [{x1}, {y1}, {x2}, {y2}] ({box_pct:.2f}% of image area)")

            # Build dedicated full-size preview for threshold 30
            detail = np.hstack([aligned_b, after_boxed, mask_boxed])
            scale = min(1.0, 1500.0 / detail.shape[1], 760.0 / detail.shape[0])
            if scale < 1.0:
                detail = cv2.resize(detail, (max(1, int(detail.shape[1] * scale)), max(1, int(detail.shape[0] * scale))))

            banner = f"Threshold=30 | Major (orange, >={MAJOR_BOX_MIN_PCT * 100:.2f}%): {major_count} | Total: {len(boxes)} | Changed: {pct:.2f}%"
            (tw, th), base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(detail, (10, 10), (min(detail.shape[1] - 1, 26 + tw), 22 + th + base), (0, 0, 0), -1)
            cv2.putText(detail, banner, (18, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2, cv2.LINE_AA)
            t30_detail = detail

        # Build compact row for the 15 vs 30 vs 60 stacked comparison
        after_row_boxed, _, _ = _draw_change_boxes(aligned_a, boxes, major_min_pct=MAJOR_BOX_MIN_PCT, label_major=False)
        row = np.hstack([aligned_b, after_row_boxed, mask_boxed])
        target_w = min(1400, row.shape[1])
        target_h = max(1, int(round(row.shape[0] * (target_w / row.shape[1]))))
        row = cv2.resize(row, (target_w, target_h))

        label = f"Threshold={t} | Major: {major_count} | Total: {len(boxes)} | Changed: {pct:.2f}%"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(row, (10, 10), (min(row.shape[1] - 1, 26 + tw), 22 + th + base), (0, 0, 0), -1)
        cv2.putText(row, label, (18, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)

    comparison = np.vstack(rows)
    if comparison.shape[0] > 850:
        scale = 850.0 / comparison.shape[0]
        comparison = cv2.resize(comparison, (max(1, int(comparison.shape[1] * scale)), 850))

    print("\nWindow 1: 15 (top) vs 30 (middle) vs 60 (bottom). Press any key in the window for the Threshold 30 detail view.")
    cv2.imshow("15 (top) vs 30 (middle) vs 60 (bottom)", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if t30_detail is not None:
        # Uncomment the next line if you want to save the Threshold 30 boxed preview to share with your group:
        # cv2.imwrite("threshold_30_boxes.jpg", t30_detail)
        cv2.imshow("Threshold 30 - Major Changes (Before | Aligned After | Mask)", t30_detail)
        cv2.waitKey(0)
        cv2.destroyAllWindows()