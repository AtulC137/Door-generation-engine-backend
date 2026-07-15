"""
Homography placement.

Map the cropped door rectangle onto the detected doorway quad and alpha-paste
it onto the house image. Door pixels are never edited - only geometrically
warped - so wood texture, color, handle, frame and proportions are preserved.

Crucially the door's own aspect ratio is preserved: instead of stretching the
door to fill a wider doorway quad, we shrink the destination quad's width to
match the door ratio (letterbox inside the opening). The quad still encodes the
camera perspective, so front and angled views are handled by the same transform.
"""
from __future__ import annotations

import cv2
import numpy as np


def _scale_detection_corners(
    quad: list[list[float]],
    detected_w: int | None,
    detected_h: int | None,
    house_w: int,
    house_h: int,
) -> np.ndarray:
    """Rescale vision corners to actual house pixels if sizes differ."""
    dst = np.array(quad, dtype=np.float32)
    if detected_w and detected_h and detected_w > 0 and detected_h > 0:
        if detected_w != house_w or detected_h != house_h:
            dst[:, 0] *= house_w / float(detected_w)
            dst[:, 1] *= house_h / float(detected_h)
    return dst


def _fit_quad_to_aspect(dst: np.ndarray, door_aspect: float) -> np.ndarray:
    """
    Shrink the quad's width so its width/height matches the door aspect,
    preserving height and perspective. Prevents the door from looking broader
    than the original. Width is reduced symmetrically per row (top / bottom).
    """
    TL, TR, BR, BL = [dst[i] for i in range(4)]
    top_c = (TL + TR) / 2.0
    bot_c = (BL + BR) / 2.0

    w_top = np.linalg.norm(TR - TL)
    w_bot = np.linalg.norm(BR - BL)
    h_left = np.linalg.norm(BL - TL)
    h_right = np.linalg.norm(BR - TR)
    w = (w_top + w_bot) / 2.0
    h = (h_left + h_right) / 2.0
    if w <= 0 or h <= 0:
        return dst

    target_w = h * door_aspect
    s = target_w / w
    # Only narrow (never widen past the detected opening).
    s = min(s, 1.0)

    nTL = top_c + (TL - top_c) * s
    nTR = top_c + (TR - top_c) * s
    nBL = bot_c + (BL - bot_c) * s
    nBR = bot_c + (BR - bot_c) * s
    return np.array([nTL, nTR, nBR, nBL], dtype=np.float32)


def compute_dst_quad(
    house_shape: tuple[int, int],
    doorway_quad: list[list[float]],
    door_aspect: float,
    detected_w: int | None = None,
    detected_h: int | None = None,
) -> np.ndarray:
    """Destination quad in house pixels, fitted to the door aspect ratio."""
    H, W = house_shape[:2]
    dst = _scale_detection_corners(doorway_quad, detected_w, detected_h, W, H)
    return _fit_quad_to_aspect(dst, door_aspect)


def warp_door(house_bgr: np.ndarray, door_bgra: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Warp door_bgra onto the house canvas at dst quad (TL, TR, BR, BL). Returns BGRA."""
    H, W = house_bgr.shape[:2]
    dh, dw = door_bgra.shape[:2]
    src = np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]])
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    return cv2.warpPerspective(
        door_bgra, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT
    )


def paste(base_bgr: np.ndarray, warped_bgra: np.ndarray) -> np.ndarray:
    """Alpha-composite a warped BGRA door over a BGR base. Door pixels exact."""
    warped_bgr = warped_bgra[:, :, :3].astype(np.float32)
    alpha = warped_bgra[:, :, 3:4].astype(np.float32) / 255.0
    out = base_bgr.astype(np.float32) * (1.0 - alpha) + warped_bgr * alpha
    return out.astype(np.uint8)


def place_door(
    house_bgr: np.ndarray,
    door_bgra: np.ndarray,
    doorway_quad: list[list[float]],
    detected_w: int | None = None,
    detected_h: int | None = None,
) -> np.ndarray:
    """Convenience: fit + warp + paste, returning the composite BGR."""
    dh, dw = door_bgra.shape[:2]
    door_aspect = dw / float(dh) if dh else 1.0
    dst = compute_dst_quad(house_bgr.shape, doorway_quad, door_aspect, detected_w, detected_h)
    warped = warp_door(house_bgr, door_bgra, dst)
    return paste(house_bgr, warped)


def mask_from_quad(house_shape: tuple[int, int], dst: np.ndarray, dilate_px: int = 12) -> np.ndarray:
    """Single-channel mask of the (fitted) doorway quad, dilated for the seam."""
    H, W = house_shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        mask = cv2.dilate(mask, kernel)
    return mask
