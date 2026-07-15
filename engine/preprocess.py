"""Phase 1: remove white background around doors, save transparent PNGs."""
import os
import cv2
import numpy as np

INPUT_DIR = "doors"
OUTPUT_DIR = "processed_doors"
WHITE_THRESH = 235  # pixels brighter than this (all channels) count as white bg


def make_alpha(bgr):
    """Build alpha mask: white background -> transparent, door -> opaque."""
    b, g, r = cv2.split(bgr)
    white = (b >= WHITE_THRESH) & (g >= WHITE_THRESH) & (r >= WHITE_THRESH)
    fg = (~white).astype(np.uint8) * 255

    # clean noise + fill small holes inside door
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    # keep only the largest blob (the door), flood outer white
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        fg = np.where(labels == biggest, 255, 0).astype(np.uint8)

    # fill interior holes so handle/frame stay solid
    holes = fg.copy()
    h, w = fg.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(holes, mask, (0, 0), 255)
    fg = fg | cv2.bitwise_not(holes)

    # soften edge a touch
    fg = cv2.GaussianBlur(fg, (3, 3), 0)
    return fg


def crop_to_alpha(bgr, alpha):
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        return bgr, alpha
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    return bgr[y0:y1, x0:x1], alpha[y0:y1, x0:x1]


def _has_useful_alpha(img) -> bool:
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return False
    alpha = img[:, :, 3]
    transparent = int(np.count_nonzero(alpha < 16))
    opaque = int(np.count_nonzero(alpha > 200))
    return transparent > 50 and opaque > 50


def prepare_door(path: str, out_path: str) -> str:
    """
    Always produce a cropped transparent door PNG.
    - If input already has alpha: crop to opaque bbox.
    - Else: remove white background, then crop.
    Returns out_path.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read door {path}")

    if _has_useful_alpha(img):
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        bgr, alpha = crop_to_alpha(bgr, alpha)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha
    else:
        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            bgr = img[:, :, :3]
        else:
            bgr = img
        alpha = make_alpha(bgr)
        bgr, alpha = crop_to_alpha(bgr, alpha)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, bgra)
    print(f"cropped door: {out_path}  ({bgra.shape[1]}x{bgra.shape[0]})")
    return out_path


def process(path, out_path):
    try:
        prepare_door(path, out_path)
    except RuntimeError as e:
        print(f"skip: {e}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(exts)]
    if not files:
        print(f"no images in {INPUT_DIR}")
        return
    for f in files:
        name = os.path.splitext(f)[0] + ".png"
        process(os.path.join(INPUT_DIR, f), os.path.join(OUTPUT_DIR, name))
    print(f"done: {len(files)} image(s)")


if __name__ == "__main__":
    main()
