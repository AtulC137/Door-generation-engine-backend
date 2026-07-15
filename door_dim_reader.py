"""Read printed dimension labels from double-door catalog images via LLM."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

VISION_MODEL = "gpt-4o"
_client: OpenAI | None = None

DIM_SYSTEM_PROMPT = """You read printed dimension numbers on manufacturer door catalog images.

You MUST read numbers visible on the image. Return JSON only. No markdown, no refusals, no guidance text."""

DIM_USER_PROMPT = """Read dimension labels printed on this door image.

If NOT a double door (single leaf, or only sidelights beside one leaf), return:
{"is_double": false}

If double door (two main leaves), read printed widths for each leaf (e.g. +700 and +300 on center bar, or dimension lines). Return:
{
  "is_double": true,
  "unit": "mm",
  "total_height": number or null,
  "total_width": number or null,
  "left_leaf_width": number,
  "right_leaf_width": number
}

left_leaf_width = left main leaf width as printed.
right_leaf_width = right main leaf width as printed.
Read exact numbers from image."""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        import os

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
    elif suffix == ".webp":
        mime = "image/webp"
    elif suffix == ".gif":
        mime = "image/gif"
    return b64, mime


def _leaf_ratio_text(left_w: float, right_w: float) -> str:
    if right_w <= 0:
        return "1:1"
    ratio = left_w / right_w
    if abs(ratio - 1.0) < 0.03:
        return "1:1"
    if ratio < 1.0:
        return f"1:{right_w / left_w:.2f}"
    return f"{ratio:.2f}:1"


def _normalize_dims(data: dict[str, Any]) -> dict[str, Any]:
    if not data.get("is_double"):
        return {"is_double": False}

    left_w = data.get("left_leaf_width")
    right_w = data.get("right_leaf_width")
    if not isinstance(left_w, (int, float)) or not isinstance(right_w, (int, float)):
        return {"is_double": False}

    left_w = float(left_w)
    right_w = float(right_w)
    total_w = left_w + right_w
    split_percent = round(left_w / max(total_w, 1) * 100, 2)

    out: dict[str, Any] = {
        "is_double": True,
        "unit": data.get("unit") or "mm",
        "total_height": data.get("total_height"),
        "total_width": data.get("total_width") or total_w,
        "left_leaf_width": left_w,
        "right_leaf_width": right_w,
        "leaf_ratio": _leaf_ratio_text(left_w, right_w),
        "split_percent": split_percent,
        "left_width_percent": round(split_percent, 1),
        "right_width_percent": round(100 - split_percent, 1),
    }
    return out


def read_double_door_dimensions(image_path: str) -> dict[str, Any]:
    """
    LLM reads printed dimension labels. Returns {is_double: false} for single doors.
    For double doors with labels: left/right leaf widths in mm + derived ratio.
    """
    b64, mime = _encode_image(image_path)
    url = f"data:{mime};base64,{b64}"
    client = _get_client()
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": DIM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DIM_USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
                ],
            },
        ],
        response_format={"type": "json_object"},
        max_tokens=500,
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        return {"is_double": False}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"is_double": False}
    return _normalize_dims(data)
