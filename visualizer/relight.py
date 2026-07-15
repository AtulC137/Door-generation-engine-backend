"""
Optional AI relighting pass (1 API call).

After the door is geometrically pasted, we ask gpt-image-1.5 to add realistic
lighting / shadows around the doorway seam so the door sits naturally in the
scene. The door body pixels should stay as close to the original as possible;
we bias this by masking the edit to the doorway region only and instructing the
model to preserve the door design.

If relighting fails for any reason, callers should fall back to the raw
composite - lighting realism is the lowest priority.
"""
from __future__ import annotations

import base64
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

IMAGE_MODEL = "gpt-image-1.5"
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=key)
    return _client


_RELIGHT_PROMPT = (
    "This image shows a door composited into a house entrance. Blend it "
    "photorealistically: add natural lighting, soft contact shadows and ambient "
    "occlusion where the door meets the wall and ground, matching the scene's "
    "light direction. CRITICAL: do NOT change the door's design, wood texture, "
    "color, handle, frame or proportions. Only adjust lighting and shadows."
)


def _to_png_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode composite to PNG")
    return buf.tobytes()


def _mask_to_rgba_png(mask: np.ndarray) -> bytes:
    """
    Build an RGBA PNG where the editable (relight) region is transparent and
    everything else is opaque, per the OpenAI image-edit mask convention.
    """
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # alpha = 0 where we allow edits (the doorway/seam region), 255 elsewhere.
    rgba[:, :, 3] = np.where(mask > 0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("Failed to encode mask to PNG")
    return buf.tobytes()


def relight_composite(
    composite_bgr: np.ndarray,
    seam_mask: np.ndarray | None,
    out_dir: Path,
    size: str = "1024x1024",
) -> str:
    """
    Run an AI relight pass on the composite and save the result. Returns the
    saved file path. Raises on failure so the caller can fall back.
    """
    client = _get_client()

    image_bytes = _to_png_bytes(composite_bgr)

    kwargs = dict(
        model=IMAGE_MODEL,
        image=("composite.png", image_bytes, "image/png"),
        prompt=_RELIGHT_PROMPT,
        n=1,
        size=size,
        input_fidelity="high",
    )
    if seam_mask is not None:
        kwargs["mask"] = ("mask.png", _mask_to_rgba_png(seam_mask), "image/png")

    resp = client.images.edit(**kwargs)

    b64 = resp.data[0].b64_json
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{uuid.uuid4().hex}.png"
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64))
    return str(path)


def save_bgr(bgr: np.ndarray, out_dir: Path) -> str:
    """Save a BGR composite to PNG (used for the no-relight fallback path)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{uuid.uuid4().hex}.png"
    cv2.imwrite(str(path), bgr)
    return str(path)
