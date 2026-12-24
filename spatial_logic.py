import cv2
import math
import numpy as np


def is_inside_roi(box, roi):
    """
    Checks if the center of a bounding box [x1, y1, x2, y2, ...]
    falls inside the ROI tuple (rx1, ry1, rx2, ry2).
    """
    rx1, ry1, rx2, ry2 = roi
    x1, y1, x2, y2 = box[:4]
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2


def _center(box):
    """Returns the integer (cx, cy) center of a box."""
    return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2


def _distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _point_in_box(pt, box):
    """Returns True if (x, y) is inside [x1, y1, x2, y2]."""
    x, y = pt
    x1, y1, x2, y2 = box[:4]
    return x1 <= x <= x2 and y1 <= y <= y2


def analyze_changes(after_img, change_mask, terrain_boxes, before_objects, after_objects, roi):
    """
    Filters detections and terrain boxes by ROI, computes pixel change percentage,
    matches objects one-to-one to find Added/Removed items, avoids double-counting,
    and returns the annotated BGR image alongside the metrics dictionary.
    """
    annotated_img = after_img.copy()
    h, w = after_img.shape[:2]

    # 1. Clamp ROI to image boundaries
    rx1, ry1, rx2, ry2 = roi
    rx1 = max(0, int(rx1))
    ry1 = max(0, int(ry1))
    rx2 = min(w, int(rx2))
    ry2 = min(h, int(ry2))

    # Handle empty / invalid ROI
    if rx1 >= rx2 or ry1 >= ry2:
        metrics = {
            "area_pct": 0.0,
            "added": 0,
            "removed": 0,
            "net_change": 0,
        }
        return annotated_img, metrics

    clamped_roi = (rx1, ry1, rx2, ry2)

    # 2. Calculate pixel area changed inside ROI
    roi_mask = change_mask[ry1:ry2, rx1:rx2]
    if roi_mask.size > 0:
        area_pct = (cv2.countNonZero(roi_mask) / roi_mask.size) * 100.0
    else:
        area_pct = 0.0

    # 3. Filter terrain boxes and object lists by ROI
    filtered_terrain = [b for b in terrain_boxes if is_inside_roi(b, clamped_roi)]
    filtered_before = [obj for obj in before_objects if is_inside_roi(obj, clamped_roi)]
    filtered_after = [obj for obj in after_objects if is_inside_roi(obj, clamped_roi)]

    # 4. Match objects one-to-one (distance threshold = 2% of image width)
    max_dist = 0.02 * w
    matched_before_indices = set()
    added_objects = []

    for a_obj in filtered_after:
        a_class = a_obj[4]
        a_center = _center(a_obj)

        best_idx = -1
        best_dist = float("inf")

        for idx, b_obj in enumerate(filtered_before):
            if idx in matched_before_indices:
                continue
            if b_obj[4] != a_class:
                continue

            dist = _distance(a_center, _center(b_obj))
            if dist < max_dist and dist < best_dist:
                best_dist = dist
                best_idx = idx

        if best_idx != -1:
            matched_before_indices.add(best_idx)  # Marked as Unchanged
        else:
            added_objects.append(a_obj)

    removed_objects = [
        b_obj for idx, b_obj in enumerate(filtered_before) if idx not in matched_before_indices
    ]

    # 5. Avoid double-counting: drop terrain boxes centered inside Added/Removed objects
    changed_obj_boxes = added_objects + removed_objects
    clean_terrain_boxes = []
    for t_box in filtered_terrain:
        t_center = _center(t_box)
        if not any(_point_in_box(t_center, obj_box) for obj_box in changed_obj_boxes):
            clean_terrain_boxes.append(t_box)

    # 6. Draw annotations (colors in BGR)
    # Blue for ROI rectangle
    cv2.rectangle(annotated_img, (rx1, ry1), (rx2, ry2), (255, 0, 0), 2)

    # Yellow for terrain boxes
    for tx1, ty1, tx2, ty2 in clean_terrain_boxes:
        cv2.rectangle(annotated_img, (int(tx1), int(ty1)), (int(tx2), int(ty2)), (0, 255, 255), 2)

    # Green for Added objects
    for x1, y1, x2, y2, cls_name, conf in added_objects:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        label = f"+ {cls_name} {conf:.2f}"
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated_img,
            label,
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    # Red for Removed objects
    for x1, y1, x2, y2, cls_name, conf in removed_objects:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        label = f"- {cls_name} {conf:.2f}"
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            annotated_img,
            label,
            (x1, max(15, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )

    added_count = len(added_objects)
    removed_count = len(removed_objects)

    metrics = {
        "area_pct": round(area_pct, 2),
        "added": added_count,
        "removed": removed_count,
        "net_change": added_count - removed_count,
    }

    return annotated_img, metrics


if __name__ == "__main__":
    # Create a blank 500x500 BGR image and a dummy change mask
    dummy_after = np.zeros((500, 500, 3), dtype=np.uint8)
    dummy_mask = np.zeros((500, 500), dtype=np.uint8)
    # Set a 100x100 white square inside the ROI (100x100 / 250000 = 4.0% of full image)
    dummy_mask[200:300, 200:300] = 255

    # Dummy boxes
    dummy_terrain = [
        [200, 200, 300, 300],  # Should stay (not inside an object)
        [110, 110, 140, 140],  # Should be dropped (center inside added ship)
    ]
    dummy_before = [
        [300, 300, 350, 350, "ship", 0.85],  # Removed (unmatched)
        [50, 50, 80, 80, "plane", 0.90],     # Unchanged (matches after within 2% of 500px = 10px)
    ]
    dummy_after_objs = [
        [100, 100, 150, 150, "ship", 0.90],  # Added (unmatched)
        [54, 52, 84, 82, "plane", 0.88],     # Unchanged
    ]

    # Test 1: Full image ROI
    annotated, result_metrics = analyze_changes(
        dummy_after, dummy_mask, dummy_terrain, dummy_before, dummy_after_objs, (0, 0, 500, 500)
    )
    print("Test 1 (Full ROI):", result_metrics)
    # Expected: area_pct=4.0, added=1, removed=1, net_change=0

    # Test 2: Empty object lists
    _, empty_metrics = analyze_changes(
        dummy_after, dummy_mask, [], [], [], (0, 0, 500, 500)
    )
    print("Test 2 (Empty lists):", empty_metrics)
    # Expected: area_pct=4.0, added=0, removed=0, net_change=0

    # Test 3: Tiny / zero ROI
    _, tiny_metrics = analyze_changes(
        dummy_after, dummy_mask, dummy_terrain, dummy_before, dummy_after_objs, (200, 200, 200, 200)
    )
    print("Test 3 (Empty ROI):", tiny_metrics)
    # Expected: area_pct=0.0, added=0, removed=0, net_change=0

    # Show the annotated image (press any key to close)
    cv2.imshow("Member 4 - Spatial Logic Test", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    