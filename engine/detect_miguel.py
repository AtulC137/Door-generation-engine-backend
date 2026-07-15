"""Door detection via YOLO weights (doors.pt / doors (1).pt preferred for wide doors)."""
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DEBUG_DIR = "debug"
_ENGINE_DIR = Path(__file__).resolve().parent


def _resolve_default_weights() -> str:
    # Prefer wide-door weights; fall back to best.pt
    for name in ("doors.pt", "doors (1).pt", "best.pt"):
        p = _ENGINE_DIR / name
        if p.is_file():
            return str(p)
    return str(_ENGINE_DIR / "doors (1).pt")


DEFAULT_WEIGHTS = _resolve_default_weights()
DEFAULT_CONF = 0.25
DOOR_CLASS = 0  # MiguelARD: 0=door, 1=handle, 2=cabinet_door, 3=refrigerator_door

_model = None
_model_weights = None


def default_weights_path() -> str:
    return _resolve_default_weights()


def _get_model(weights=None):
    global _model, _model_weights
    weights = weights or default_weights_path()
    if _model is None or _model_weights != weights:
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"missing weights: {weights}")
        _model = YOLO(weights)
        _model_weights = weights
        print(f"YOLO weights loaded: {weights}")
    return _model


def _order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(d)],
        pts[np.argmax(s)],
        pts[np.argmax(d)],
    ], dtype=np.float32)


def _box_to_quad(x1, y1, x2, y2):
    return _order_quad([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def _door_aspect_from_png(door_png):
    if not door_png:
        return None
    door = cv2.imread(door_png, cv2.IMREAD_UNCHANGED)
    if door is None:
        return None
    h, w = door.shape[:2]
    if door.ndim == 3 and door.shape[2] == 4:
        alpha = door[:, :, 3]
        ys, xs = np.where(alpha > 0)
        if len(xs) > 0 and len(ys) > 0:
            w = int(xs.max() - xs.min() + 1)
            h = int(ys.max() - ys.min() + 1)
    return w / float(max(h, 1))


def _fallback_box(img_w, img_h, door_aspect=None):
    """Centered tall fallback; width follows door aspect when known."""
    hh = int(img_h * 0.75)
    if door_aspect and door_aspect > 0:
        ww = int(hh * door_aspect)
    else:
        ww = int(img_w * 0.4)
    ww = max(20, min(ww, int(img_w * 0.7)))
    x = int((img_w - ww) / 2)
    y = int(img_h * 0.1)
    return x, y, ww, hh


def _pick_best_door(boxes, img_w, img_h, door_aspect=None):
    """Pick best class-0 (door) box: conf, tall, centered, aspect match."""
    cx = img_w / 2.0
    best, best_score = None, -1.0
    for box in boxes:
        cls = int(box.cls[0])
        if cls != DOOR_CLASS:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        ww, hh = x2 - x1, y2 - y1
        if hh < ww * 0.8:
            continue
        if ww * hh < (img_w * img_h) * 0.01:
            continue
        bx = (x1 + x2) / 2.0
        center_pen = 1.0 - abs(bx - cx) / cx
        aspect_pen = 1.0
        if door_aspect and door_aspect > 0 and hh > 0:
            box_aspect = ww / hh
            # Prefer boxes close to intrinsic door ratio.
            aspect_pen = 1.0 / (1.0 + abs(box_aspect - door_aspect) * 4.0)
        score = conf * (hh / max(ww, 1)) * (0.5 + center_pen) * aspect_pen
        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2, conf)
    return best


def detect_doorway(image_path, debug_dir=DEBUG_DIR, door_png=None,
                   debug_name="house_box.png", weights=DEFAULT_WEIGHTS,
                   conf=DEFAULT_CONF):
    """Return (quad, used_fallback). Same interface as detect.py."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {image_path}")
    h, w = img.shape[:2]
    door_aspect = _door_aspect_from_png(door_png)

    model = _get_model(weights)
    results = model.predict(image_path, conf=conf, verbose=False)
    boxes = results[0].boxes

    used_fallback = boxes is None or len(boxes) == 0
    conf_val = 0.0
    if used_fallback:
        x, y, ww, hh = _fallback_box(w, h, door_aspect)
        print("WARNING: no detections — FALLBACK box used")
        quad = _order_quad([[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]])
    else:
        pick = _pick_best_door(boxes, w, h, door_aspect)
        if pick is None:
            used_fallback = True
            x, y, ww, hh = _fallback_box(w, h, door_aspect)
            print("WARNING: no door class box — FALLBACK box used")
            quad = _order_quad([[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]])
        else:
            x1, y1, x2, y2, conf_val = pick
            quad = _box_to_quad(x1, y1, x2, y2)

    os.makedirs(debug_dir, exist_ok=True)
    ann = img.copy()
    cv2.polylines(ann, [quad.astype(int)], True, (0, 0, 255), 3)
    for p in quad.astype(int):
        cv2.circle(ann, tuple(p), 6, (0, 255, 0), -1)
    if not used_fallback:
        cv2.putText(ann, f"door conf={conf_val:.2f}", tuple(quad[0].astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    out = os.path.join(debug_dir, debug_name)
    cv2.imwrite(out, ann)
    tag = "FALLBACK" if used_fallback else "miguel"
    print(f"doorway box ({tag}): {out}  quad={quad.tolist()}")
    return quad, used_fallback


SCENARIOS = {
    "warm_evening": "output/warm_evening/2_generated_house.png",
    "sunny_day": "output/sunny_day/2_generated_house.png",
    "night": "output/night/2_generated_house.png",
    "white_daylight": "output/white_daylight/2_generated_house.png",
}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        detect_doorway(sys.argv[1], debug_name="miguel_box.png")
    else:
        print("=== test best.pt on 4 saved houses ===\n")
        for name, path in SCENARIOS.items():
            print(f"--- {name} ---")
            detect_doorway(path, debug_name=f"{name}_miguel_box.png")
            print()
