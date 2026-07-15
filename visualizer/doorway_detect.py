"""
Doorway detection via GPT-4o vision (1 API call).

Given a house image, return the 4 corners of the most suitable entrance /
doorway opening (in pixel coordinates) plus the camera angle. The corners
encode perspective directly, so the downstream homography needs no manual
angle math.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

VISION_MODEL = "gpt-4o"
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=key)
    return _client


def _encode_image(image_path: str) -> tuple[str, str]:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with open(path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    suffix = path.suffix.lower()
    mime = "image/jpeg"
    if suffix == ".png":
        mime = "image/png"
    elif suffix == ".gif":
        mime = "image/gif"
    elif suffix == ".webp":
        mime = "image/webp"
    return b64, mime


_PROMPT = """You are a precise architectural vision system.

The image is a photo/render of a house or building facade. Find the single most
suitable ENTRANCE DOORWAY opening where a front door would be installed (the
door aperture in the wall, NOT any existing door slab, NOT windows or garage).

Return ONE valid JSON object only, no markdown, no explanation:

{
  "found": true,
  "image_width": <int px of this image>,
  "image_height": <int px of this image>,
  "corners": {
    "top_left":     [x, y],
    "top_right":    [x, y],
    "bottom_right": [x, y],
    "bottom_left":  [x, y]
  },
  "camera_angle": "front | left | right | oblique"
}

Rules:
- Coordinates are absolute pixels in THIS image; origin top-left.
- Corners trace the doorway opening in real perspective. For an angled view the
  quad is a trapezoid (near edge taller than far edge).
- top/bottom, left/right refer to the doorway as seen in the image.
- If no plausible doorway exists, return {"found": false}.
"""


def detect_doorway(house_image_path: str) -> dict[str, Any]:
    """
    Return {found, image_width, image_height, corners{...}, camera_angle}.
    Raises ValueError if no doorway is found or the response is unusable.
    """
    b64, mime = _encode_image(house_image_path)
    url = f"data:{mime};base64,{b64}"
    client = _get_client()

    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _PROMPT},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
        max_tokens=400,
    )
    text = (resp.choices[0].message.content or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Doorway detection returned invalid JSON: {text[:200]}") from e

    if not data.get("found"):
        raise ValueError("No suitable doorway detected in the house image.")

    corners = data.get("corners") or {}
    required = ("top_left", "top_right", "bottom_right", "bottom_left")
    if not all(k in corners for k in required):
        raise ValueError("Doorway detection missing one or more corners.")

    return data


def corners_as_quad(detection: dict[str, Any]) -> list[list[float]]:
    """Return corners as an ordered [TL, TR, BR, BL] list for cv2."""
    c = detection["corners"]
    return [
        [float(c["top_left"][0]), float(c["top_left"][1])],
        [float(c["top_right"][0]), float(c["top_right"][1])],
        [float(c["bottom_right"][0]), float(c["bottom_right"][1])],
        [float(c["bottom_left"][0]), float(c["bottom_left"][1])],
    ]
