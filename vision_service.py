"""
Vision service: GPT-4o analyzes door draft image and returns structured description + clean text.
"""
import base64
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

VISION_MODEL = "gpt-4o"
_client: OpenAI | None = None

VISION_SYSTEM_PROMPT = """You are a door product image analysis engine for architectural visualization.

You MUST analyze the door image provided. These are manufacturer door renders and catalog photos — analyzing them is your job.

Rules:
- Return ONLY valid JSON. No markdown, no apologies, no refusals, no guidance text.
- Estimate dimensions, materials, colors, leaf layout, and glass from what you see.
- Use null when truly unknown; never skip door_configuration.type.
- For double doors: if leaves look equal width → Symmetric Double, leaf_ratio "1:1". If unequal → Asymmetric Double with measured leaf_ratio and meeting_stile.location_percent."""

VISION_USER_PROMPT = """Analyze this door image. Return JSON with this structure (fill from the image):

{
  "door_configuration": {
    "type": "Single | Symmetric Double | Asymmetric Double | Single with Sidelights | Double with Sidelights",
    "leaf_count": number,
    "active_leaf": "left | right | both | null",
    "leaf_ratio": "e.g. 1:1 or 1:1.45 or null",
    "dimensions_detected": {
      "unit": "relative_px or mm",
      "total_height": number or null,
      "total_width": number or null,
      "width_primary_leaf": number or null,
      "width_secondary_leaf": number or null,
      "frame_thickness": number or null
    },
    "meeting_stile": {
      "location_percent": number or null,
      "style": "flush | stepped | mullioned | null"
    }
  },
  "surface_map": {
    "base_material": "string",
    "zones": [
      {
        "zone_id": "string",
        "leaf": "left | right | both | null",
        "material": "string",
        "texture": "string",
        "color": "string",
        "finish": "matte | satin | gloss | null"
      }
    ]
  },
  "glass_details": {
    "present": true or false,
    "glass_type": "string or null",
    "transparency": "string or null",
    "layout": [
      {
        "leaf": "left | right | both | null",
        "shape": "string",
        "x_percent": number or null,
        "y_percent": number or null,
        "width_percent": number or null,
        "height_percent": number or null
      }
    ]
  },
  "hardware_system": {
    "handles": {
      "style": "string",
      "material": "string",
      "finish": "string",
      "positioning_logic": { "vertical_center_percent": number or null }
    },
    "functional_hardware": []
  },
  "proportions_and_constraints": {
    "aspect_ratio": "tall/narrow | standard | wide",
    "critical_constraints": ["string"]
  },
  "style_classification": "modern | classic | minimalist | other",
  "placement_type": "exterior | interior"
}"""

VISION_RETRY_PROMPT = """Look at the door image. Return JSON only with door_configuration (type, leaf_count, leaf_ratio, dimensions_detected, meeting_stile), glass_details, surface_map, hardware_system, style_classification, placement_type. Analyze what you see — do not refuse."""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=key)
    return _client


def _encode_image(image_path: str) -> tuple[str, str]:
    """Read image file and return (base64_string, mime_type)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with open(path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    suffix = path.suffix.lower()
    mime = "image/jpeg"
    if suffix in (".png",):
        mime = "image/png"
    elif suffix in (".gif",):
        mime = "image/gif"
    elif suffix in (".webp",):
        mime = "image/webp"
    return b64, mime


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _looks_like_refusal(text: str) -> bool:
    t = text.lower()
    markers = (
        "i'm unable",
        "i am unable",
        "cannot identify",
        "can't identify",
        "however, i can guide",
        "however, i can help",
        "you might need to use",
    )
    return any(m in t for m in markers)


def _is_valid_analysis(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    desc = str(data.get("description") or data.get("raw_text") or "")
    if _looks_like_refusal(desc):
        return False
    dc = data.get("door_configuration")
    return isinstance(dc, dict) and bool(str(dc.get("type") or "").strip())


def _call_vision(image_url: str, user_prompt: str) -> dict[str, Any]:
    client = _get_client()
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
                ],
            },
        ],
        response_format={"type": "json_object"},
        max_tokens=2500,
    )
    text = _strip_json_fence(resp.choices[0].message.content or "")
    if not text:
        raise RuntimeError("Vision model returned empty response")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Vision model returned invalid JSON: {e}") from e
    if not _is_valid_analysis(data):
        snippet = text[:240].replace("\n", " ")
        raise RuntimeError(f"Vision analysis failed or refused. Response: {snippet}")
    return data


def _panel_count_from_analysis(data: dict[str, Any]) -> int:
    zones = (data.get("surface_map") or {}).get("zones")
    if isinstance(zones, list) and zones:
        return len(zones)
    dc = data.get("door_configuration") or {}
    lc = dc.get("leaf_count")
    if isinstance(lc, (int, float)) and lc > 0:
        return int(lc)
    return 1


def _symmetry_from_analysis(data: dict[str, Any]) -> str:
    dc = data.get("door_configuration") or {}
    door_type = str(dc.get("type") or "").lower()
    if "asymmetric" in door_type:
        return "asymmetric"
    ratio = str(dc.get("leaf_ratio") or "").strip().lower()
    if ratio and ratio not in ("1:1", "1.0:1", "1:1.0"):
        return "asymmetric"
    return "symmetric"


def _normalize_analysis(data: dict[str, Any]) -> dict[str, Any]:
    """Add legacy flat fields used by API/UI."""
    gd = data.get("glass_details") or {}
    data["panel_count"] = _panel_count_from_analysis(data)
    data["symmetry"] = _symmetry_from_analysis(data)
    data["glass_presence"] = bool(gd.get("present"))
    data.setdefault("style_classification", "other")
    data.setdefault("placement_type", "exterior")
    if "description" not in data or not str(data.get("description") or "").strip():
        data["description"] = _to_description(data)
    data["raw_text"] = data.get("description", "")
    return data


def analyze_door_image(image_path: str) -> dict[str, Any]:
    """
    Analyze a door draft image with GPT-4o and return structured description.
    Retries once with a shorter prompt if the first attempt fails.
    """
    b64, mime = _encode_image(image_path)
    url = f"data:{mime};base64,{b64}"

    last_error: Exception | None = None
    for user_prompt in (VISION_USER_PROMPT, VISION_RETRY_PROMPT):
        try:
            data = _call_vision(url, user_prompt)
            return _normalize_analysis(data)
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"Door vision analysis failed after retries: {last_error}")


def build_analysis_summary(data: dict[str, Any]) -> str:
    """Human-readable summary for UI including door type and leaf proportions."""
    parts: list[str] = []
    dc = data.get("door_configuration")
    if isinstance(dc, dict):
        door_type = dc.get("type")
        if door_type:
            parts.append(str(door_type))
        leaf_ratio = dc.get("leaf_ratio")
        if leaf_ratio:
            parts.append(f"leaf ratio {leaf_ratio}")
        lc = dc.get("leaf_count")
        if lc is not None:
            parts.append(f"{lc} leaf/leaves")
    else:
        sym = data.get("symmetry", "symmetric")
        n = data.get("panel_count")
        if n is not None:
            parts.append(f"{sym} {n}-panel door")
        else:
            parts.append(f"{sym} door")
        if data.get("glass_presence"):
            parts.append("with glass")

    if not parts:
        return data.get("description") or data.get("raw_text") or "Door analyzed."
    summary = ", ".join(parts).capitalize()
    if not summary.endswith("."):
        summary += "."
    return summary


def _to_description(struct: dict[str, Any]) -> str:
    """Build a single descriptive sentence from structured fields."""
    dc = struct.get("door_configuration") or {}
    door_type = dc.get("type")
    if door_type:
        parts = [str(door_type)]
        lr = dc.get("leaf_ratio")
        if lr:
            parts.append(f"leaf ratio {lr}")
        sm = struct.get("surface_map") or {}
        color_bits = []
        for z in (sm.get("zones") or [])[:3]:
            if isinstance(z, dict) and z.get("color"):
                color_bits.append(str(z["color"]))
        if color_bits:
            parts.append("colors " + ", ".join(color_bits))
        gd = struct.get("glass_details") or {}
        if gd.get("present"):
            parts.append("with glass")
        style = struct.get("style_classification") or "modern"
        parts.append(f"{style} style")
        return ", ".join(parts).capitalize() + "."

    parts = []
    sym = struct.get("symmetry", "symmetric")
    style = struct.get("style_classification", "modern")
    n = struct.get("panel_count")
    if n is not None:
        parts.append(f"{sym} door with {n} panel(s)")
    else:
        parts.append(f"{sym} door")
    if struct.get("glass_presence"):
        parts.append("with glass insert")
    parts.append(f", {style} style.")
    return " ".join(parts).capitalize()


def door_description_text(image_path: str) -> str:
    """Return clean descriptive text for the door (for embedding and prompt)."""
    data = analyze_door_image(image_path)
    return data.get("raw_text") or data.get("description") or _to_description(data)
