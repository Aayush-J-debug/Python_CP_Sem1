

import sys

import cv2
from ultralytics import YOLO
from pathlib import Path

# Aerial model trained on the DOTA dataset. It downloads automatically
# the first time you run it (internet needed once, ~6 MB).
MODEL_PATH = 'yolov8s-obb.pt'

# Only these classes are counted as objects. Everything else
# (tennis court, bridge, harbor, ...) is ignored.
COUNTABLE_CLASSES = None
    # 'plane',
    # 'ship',
    # 'small vehicle',
    # 'large vehicle',
    # 'helicopter',
    # 'storage tank',


_model = None  # loaded once, reused on every call


def get_model():
    """Load the YOLO model the first time it is needed, then reuse it."""
    global _model
    if _model is None:
        _model = YOLO(MODEL_PATH)
    return _model


def _detect_single(img, conf_thresh):
    """Run YOLO on one image and return a list of
    [x1, y1, x2, y2, class_name, confidence]."""
    model = get_model()
    results = model.predict(img, conf=conf_thresh, imgsz=1024, verbose=False)
    result = results[0]

    objects = []
    if result.obb is None or len(result.obb) == 0:
        return objects  # nothing found -> empty list, never an error

    # obb.xyxy = axis-aligned boxes around the rotated boxes,
    # so our output format stays simple for Member 4.
    boxes = result.obb.xyxy.tolist()
    confs = result.obb.conf.tolist()
    class_ids = result.obb.cls.tolist()

    for box, conf, cls_id in zip(boxes, confs, class_ids):
        class_name = model.names[int(cls_id)]
        if COUNTABLE_CLASSES and class_name not in COUNTABLE_CLASSES:
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        objects.append([x1, y1, x2, y2, class_name, round(float(conf), 2)])

    return objects


def detect_objects(before_img, after_img, conf_thresh=0.15):
    """Main function used by app.py.

    Returns two lists: before_objects, after_objects.
    """
    before_objects = _detect_single(before_img, conf_thresh)
    after_objects = _detect_single(after_img, conf_thresh)
    return before_objects, after_objects


def count_by_class(objects):
    """Helper: {'ship': 5, 'plane': 2, ...} from a list of objects."""
    counts = {}
    for obj in objects:
        counts[obj[4]] = counts.get(obj[4], 0) + 1
    return counts


def _draw_preview(img, objects):
    """Helper for local testing only: draw boxes on a copy of the image."""
    out = img.copy()
    for x1, y1, x2, y2, name, conf in objects:
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, f'{name} {conf}', (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


if __name__ == '__main__':
    # Local test:  python object_detector.py before.jpg after.jpg
    # (defaults below are used if you give no arguments)
    folder = Path(__file__).parent  # the folder Main.py is in
    before_path = sys.argv[1] if len(sys.argv) > 1 else str(folder / 'oiltank_old.jpg')
    after_path = sys.argv[2] if len(sys.argv) > 2 else str(folder / 'oiltank_new.jpg')

    before = cv2.imread(before_path)
    after = cv2.imread(after_path)
    if before is None or after is None:
        raise SystemExit(f'Could not read images: {before_path}, {after_path}')

    print('Model classes:', get_model().names)

    before_objs, after_objs = detect_objects(before, after, conf_thresh=0.15)

    print(f'\nBEFORE: {len(before_objs)} objects -> {count_by_class(before_objs)}')
    print(f'AFTER : {len(after_objs)} objects -> {count_by_class(after_objs)}')
    print('\nFirst 5 Before detections:')
    for obj in before_objs[:5]:
        print(obj)

    cv2.imshow('Before detections', _draw_preview(before, before_objs))
    cv2.imshow('After detections', _draw_preview(after, after_objs))
    print('\nPress any key in an image window to close.')
    cv2.waitKey(0)
    cv2.destroyAllWindows()