"""Find (and erase) walls in an ArchMind drawing that are not on any room boundary.

check_plan("plan_arch.png", rooms, weights="best.pt")
rooms = [[[x, y], ...], ...]  one polygon per room, from your layout, in ANY pixel/metre scale.
Works with YOLO detect or segment weights. Horizontal/vertical walls only.
"""
import cv2
import numpy as np
import json
import matplotlib.pyplot as plt


_models = {}


def yolo_wall_boxes(image, weights, conf=0.25):
    if weights not in _models:
        from ultralytics import YOLO
        _models[weights] = YOLO(weights)
    r = _models[weights].predict(image, conf=conf, verbose=False)[0]
    return [b.xyxy[0].tolist() for b in r.boxes if r.names[int(b.cls)].lower() == "wall"]


def _align(rooms, boxes):
    """Map room coordinates onto the drawing: room outline <-> outer wall centerlines."""
    xs, ys = [], []
    for x1, y1, x2, y2 in boxes:
        if x2 - x1 >= y2 - y1:
            ys.append((y1 + y2) / 2)
        else:
            xs.append((x1 + x2) / 2)
    pts = np.concatenate([np.array(r, float) for r in rooms])
    lo, hi = pts.min(0), pts.max(0)
    dst_lo = np.array([min(xs), min(ys)])
    scale = (np.array([max(xs), max(ys)]) - dst_lo) / (hi - lo)
    if abs(scale[0] / scale[1] - 1) > 0.05:
        raise ValueError("Layout and drawing do not line up (outer wall missed or extra wall outside).")
    return [((np.array(r, float) - lo) * scale + dst_lo).astype(np.int32) for r in rooms]


def check_plan(image_path, rooms, weights=None, boxes=None, conf=0.25, dark=150):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    boxes = boxes if boxes is not None else yolo_wall_boxes(img, weights, conf)
    if not boxes:
        raise ValueError("No walls detected.")
    t = float(np.median([min(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]))
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < dark
    allowed = np.zeros(ink.shape, np.uint8)
    cv2.polylines(allowed, _align(rooms, boxes), True, 255, int(t * 1.6))

    extra = []
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        horizontal = x2 - x1 >= y2 - y1
        if horizontal:
            c, a, b = (y1 + y2) // 2, x1, min(x2, ink.shape[1] - 1)
            drawn, ok = ink[c, a:b + 1], allowed[c, a:b + 1] > 0
        else:
            c, a, b = (x1 + x2) // 2, y1, min(y2, ink.shape[0] - 1)
            drawn, ok = ink[a:b + 1, c], allowed[a:b + 1, c] > 0
        if drawn.mean() < 0.5:
            continue  # box spans an opening: not a real wall
        bad = np.concatenate(([False], drawn & ~ok, [False]))
        edges = np.flatnonzero(bad[1:] != bad[:-1])
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start > 3 * t:
                s, e = a + int(start), a + int(end)
                extra.append([s, y1, e, y2] if horizontal else [x1, s, x2, e])

    marked, fixed = img.copy(), img.copy()
    erase = np.zeros(ink.shape, np.uint8)
    for x1, y1, x2, y2 in extra:
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 0, 255), -1)
        cv2.rectangle(erase, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), 255, -1)
    fixed[(erase > 0) & (allowed == 0)] = 255
    return {"extra": extra, "marked": marked, "fixed": fixed}


if __name__ == "__main__":
    with open("./outputs/24d1446f/plan.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    outline = data["outline"]
    door = data["door"]
    scale = data["scale"]

    rooms = [
        room[1]
        for room in data["rooms"]
    ]
    result = check_plan("./outputs/24d1446f/plan_arch.png", rooms=rooms, weights="./runs/detect/train-10/weights/best.pt" )

    fixed = result["fixed"]

    
    plt.figure(figsize=(14, 10))

    plt.imshow(cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB))

    plt.title("ArchMind-AI - Fixed Floor Plan")
    plt.axis("off")

    plt.show()
