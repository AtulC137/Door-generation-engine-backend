"""Pixel-based door metadata for soft pipeline (no vision AI)."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _rgb_to_hex(b: int, g: int, r: int) -> str:
    return f"#{r:02x}{g:02x}{b:02x}"


def _load_door_rgba(path: str) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read door image {path}")
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
    elif img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
    else:
        bgr = img[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        alpha = np.where(gray >= 235, 0, 255).astype(np.uint8)
    return bgr, alpha


def _opaque_bbox(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(alpha > 128)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _top_hex_colors(bgr: np.ndarray, mask: np.ndarray, k: int = 4) -> list[str]:
    pts = bgr[mask > 128].reshape(-1, 3).astype(np.float32)
    if len(pts) == 0:
        return []
    step = max(1, len(pts) // 3000)
    pts = pts[::step]
    k = min(k, len(pts))
    if k <= 0:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pts, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    out: list[str] = []
    for idx in order:
        c = centers[idx]
        out.append(_rgb_to_hex(int(c[0]), int(c[1]), int(c[2])))
    return out


def _region_colors(bgr: np.ndarray, alpha: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> list[str]:
    region_mask = np.zeros_like(alpha)
    region_mask[y0:y1, x0:x1] = alpha[y0:y1, x0:x1]
    return _top_hex_colors(bgr, region_mask, k=3)


def _detect_leaf_split(alpha: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> dict[str, Any]:
    w = x1 - x0
    h = y1 - y0
    if w < 20 or h < 20:
        return {"is_double": False}

    crop = alpha[y0:y1, x0:x1]
    col_fill = np.count_nonzero(crop > 128, axis=0).astype(np.float32)
    if col_fill.max() <= 0:
        return {"is_double": False}

    # meeting gap / stile often has lower fill in middle band
    band_start = int(w * 0.25)
    band_end = int(w * 0.75)
    if band_end <= band_start:
        return {"is_double": False}
    band = col_fill[band_start:band_end]
    split_local = int(np.argmin(band))
    split_x = x0 + band_start + split_local
    valley = float(band[split_local])
    median_fill = float(np.median(col_fill[col_fill > 0])) if np.any(col_fill > 0) else 0.0
    is_double = valley < median_fill * 0.55 and w > h * 0.55

    left_w = split_x - x0
    right_w = x1 - split_x
    if not is_double:
        return {"is_double": False}

    ratio = left_w / max(right_w, 1)
    if abs(ratio - 1.0) < 0.05:
        ratio_text = "1:1"
    elif ratio < 1.0:
        ratio_text = f"1:{1 / ratio:.2f}"
    else:
        ratio_text = f"{ratio:.2f}:1"

    split_percent = round((split_x - x0) / max(w, 1) * 100, 1)
    return {
        "is_double": True,
        "left_width_px": left_w,
        "right_width_px": right_w,
        "leaf_ratio": ratio_text,
        "split_percent": split_percent,
        "left_width_percent": round(left_w / max(w, 1) * 100, 1),
        "right_width_percent": round(right_w / max(w, 1) * 100, 1),
    }


def extract_door_pixel_metadata(path: str) -> dict[str, Any]:
    """Colors + leaf split from door image pixels (no vision model)."""
    bgr, alpha = _load_door_rgba(path)
    bbox = _opaque_bbox(alpha)
    if bbox is None:
        return {"colors": [], "leaf_split": {"is_double": False}}

    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    mid_x = x0 + w // 2

    colors: list[dict[str, Any]] = []
    for label, rx0, rx1 in (
        ("full_door", x0, x1),
        ("left_half", x0, mid_x),
        ("right_half", mid_x, x1),
    ):
        hexes = _region_colors(bgr, alpha, rx0, rx1, y0, y1)
        if hexes:
            colors.append({"region": label, "hex_colors": hexes})

    leaf_split = _detect_leaf_split(alpha, x0, y0, x1, y1)
    if leaf_split.get("is_double"):
        left_hex = _region_colors(bgr, alpha, x0, x0 + leaf_split["left_width_px"], y0, y1)
        right_hex = _region_colors(
            bgr, alpha, x0 + leaf_split["left_width_px"], x1, y0, y1
        )
        if left_hex:
            colors.append({"region": "left_leaf", "hex_colors": left_hex})
        if right_hex:
            colors.append({"region": "right_leaf", "hex_colors": right_hex})

    return {"colors": colors, "leaf_split": leaf_split, "bbox": {"width": w, "height": h}}
