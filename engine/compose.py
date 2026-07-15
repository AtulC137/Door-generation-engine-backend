"""Phase 2: homography-warp a transparent door PNG onto a detected doorway."""
import os
import cv2
import numpy as np

DEBUG_DIR = "debug"


def door_content_size(door_png: str) -> tuple[int, int]:
    """Intrinsic door size from alpha bbox when available."""
    door = cv2.imread(door_png, cv2.IMREAD_UNCHANGED)
    if door is None:
        raise RuntimeError(f"cannot read door {door_png}")
    h, w = door.shape[:2]
    if door.ndim == 3 and door.shape[2] == 4:
        alpha = door[:, :, 3]
        ys, xs = np.where(alpha > 0)
        if len(xs) > 0 and len(ys) > 0:
            w = int(xs.max() - xs.min() + 1)
            h = int(ys.max() - ys.min() + 1)
    return w, h


def fit_quad_to_door_aspect(dst_quad, door_aspect: float) -> np.ndarray:
    """
    Shrink detected doorway width to match door intrinsic aspect.
    Prevents stretching a tall door into a wider opening.
    """
    dst = np.array(dst_quad, dtype=np.float32)
    if door_aspect <= 0:
        return dst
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
    s = min(target_w / w, 1.0)
    return np.array(
        [
            top_c + (TL - top_c) * s,
            top_c + (TR - top_c) * s,
            bot_c + (BR - bot_c) * s,
            bot_c + (BL - bot_c) * s,
        ],
        dtype=np.float32,
    )


def warp_door(house, door_png, dst_quad):
    """Warp door_png (BGRA) onto the house plane. Returns (fg_bgr, alpha01)."""
    door = cv2.imread(door_png, cv2.IMREAD_UNCHANGED)
    if door is None:
        raise RuntimeError(f"cannot read door {door_png}")
    if door.shape[2] == 3:
        door = cv2.cvtColor(door, cv2.COLOR_BGR2BGRA)

    # Crop to opaque content so warp uses intrinsic door proportions.
    if door.shape[2] == 4:
        alpha = door[:, :, 3]
        ys, xs = np.where(alpha > 0)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            door = door[y0:y1, x0:x1]

    dh, dw = door.shape[:2]
    src = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], dtype=np.float32)
    dst = np.array(dst_quad, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)

    Hh, Hw = house.shape[:2]
    warped = cv2.warpPerspective(door, H, (Hw, Hh),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
    fg = warped[:, :, :3].astype(np.float32)
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    return fg, alpha


def blend(house_bgr, fg, alpha):
    """Alpha-blend a float BGR foreground over a BGR house."""
    bg = house_bgr.astype(np.float32)
    return np.clip(fg * alpha + bg * (1 - alpha), 0, 255).astype(np.uint8)


def compose(house_path, door_png, dst_quad, debug_dir=DEBUG_DIR,
            out_name="house_composited.png", fit_aspect: bool = True):
    """Warp + flat alpha-composite. Returns (path, house_bgr, fg, alpha)."""
    house = cv2.imread(house_path, cv2.IMREAD_COLOR)
    if house is None:
        raise RuntimeError(f"cannot read house {house_path}")
    quad = np.array(dst_quad, dtype=np.float32)
    if fit_aspect:
        dw, dh = door_content_size(door_png)
        door_aspect = dw / float(max(dh, 1))
        quad = fit_quad_to_door_aspect(quad, door_aspect)
        print(f"compose aspect fit: door={dw}x{dh} ratio={door_aspect:.3f}")
    fg, alpha = warp_door(house, door_png, quad)
    out = blend(house, fg, alpha)

    os.makedirs(debug_dir, exist_ok=True)
    path = os.path.join(debug_dir, out_name)
    cv2.imwrite(path, out)
    print(f"composited: {path}")
    return path, house, fg, alpha


if __name__ == "__main__":
    import sys
    from .detect_miguel import detect_doorway

    house_path = sys.argv[1]
    door_png = sys.argv[2]
    quad, _ = detect_doorway(house_path, door_png=door_png)
    compose(house_path, door_png, quad)[0]
