"""
Visualizer API router (new parallel path).

POST /api/visualize
  - house_image: UploadFile (the scene / facade)
  - door_image:  UploadFile (catalog door, may have white margins + dim text)
  - relight:     bool form field (default true) - AI lighting/shadow blend
  - size:        output size for relight pass (default 1024x1024)

Returns the geometrically placed (and optionally relit) composite. Fully
independent of the existing /api/design pipeline.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.visualizer import door_crop, doorway_detect, geometry, relight

router = APIRouter(prefix="/api", tags=["visualizer"])

_ALLOWED = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _generation_dir() -> Path:
    d = os.getenv("OUTPUTS_DIR", "outputs")
    if not os.path.isabs(d):
        d = str(_project_root() / d)
    return Path(d) / "generation"


def _save_temp(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "img.png").suffix.lower()
    if suffix not in _ALLOWED:
        suffix = ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload.file.read())
        return tmp.name


@router.post("/visualize")
def visualize(
    house_image: UploadFile = File(..., description="House / facade scene image"),
    door_image: UploadFile = File(..., description="Catalog door image"),
    relight_enabled: bool = Form(False, alias="relight"),
    size: str = Form("1024x1024"),
):
    for up, label in ((house_image, "house_image"), (door_image, "door_image")):
        if not up.content_type or not up.content_type.startswith("image/"):
            raise HTTPException(400, f"{label} must be an image file")

    house_tmp = _save_temp(house_image)
    door_tmp = _save_temp(door_image)
    try:
        house_bgr = cv2.imread(house_tmp, cv2.IMREAD_COLOR)
        if house_bgr is None:
            raise HTTPException(400, "Could not read house image")
        H, W = house_bgr.shape[:2]

        # 1) tight door crop (BGRA)
        door_bgra = door_crop.crop_door(door_tmp)
        dh, dw = door_bgra.shape[:2]
        door_aspect = dw / float(dh) if dh else 1.0

        # 2) doorway detection (1 AI call)
        try:
            detection = doorway_detect.detect_doorway(house_tmp)
        except ValueError as e:
            raise HTTPException(422, str(e))
        quad = doorway_detect.corners_as_quad(detection)
        det_w = detection.get("image_width")
        det_h = detection.get("image_height")

        # 3) homography: fit to door aspect, warp, alpha paste (door pixels exact)
        dst = geometry.compute_dst_quad(house_bgr.shape, quad, door_aspect, det_w, det_h)
        warped = geometry.warp_door(house_bgr, door_bgra, dst)
        composite = geometry.paste(house_bgr, warped)

        out_dir = _generation_dir()
        relight_applied = False
        final_path: str

        # 4) optional AI relight; door pixels are re-pasted on top afterwards so
        #    lighting/shadows blend around it but the door itself never changes.
        if relight_enabled:
            seam = geometry.mask_from_quad(house_bgr.shape, dst)
            try:
                relit_path = relight.relight_composite(composite, seam, out_dir, size=size)
                relit = cv2.imread(relit_path, cv2.IMREAD_COLOR)
                if relit is not None:
                    if relit.shape[:2] != (H, W):
                        relit = cv2.resize(relit, (W, H), interpolation=cv2.INTER_LANCZOS4)
                    final = geometry.paste(relit, warped)  # re-stamp exact door
                    cv2.imwrite(relit_path, final)
                    final_path = relit_path
                    relight_applied = True
                else:
                    final_path = relight.save_bgr(composite, out_dir)
            except Exception:
                final_path = relight.save_bgr(composite, out_dir)
        else:
            final_path = relight.save_bgr(composite, out_dir)

        name = Path(final_path).name
        return {
            "generated_image_url": f"/api/generated/{name}",
            "camera_angle": detection.get("camera_angle"),
            "doorway_corners": dst.tolist(),
            "relight_applied": relight_applied,
        }
    finally:
        for p in (house_tmp, door_tmp):
            try:
                os.unlink(p)
            except Exception:
                pass
