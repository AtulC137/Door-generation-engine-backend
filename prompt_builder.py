"""
Prompt builder: composes a structured generation prompt from door description,
retrieved assets metadata, and context text. Supports full structured door analysis
and reference image labels for the edits API.
"""
import re
from typing import Any, Optional

from backend.vector_store import CATEGORIES

_COLOR_WORDS = (
    r"(?:black|white|red|blue|green|yellow|orange|brown|grey|gray|beige|"
    r"cream|ivory|navy|charcoal|walnut|oak|teak|mahogany|gold|silver|"
    r"bronze|copper|anthracite|taupe|burgundy|maroon|pink|purple|teal|"
    r"turquoise|natural|stained|painted|matte|glossy)"
)
_COLOR_CHANGE_VERBS = r"(?:change|paint|recolor|re-colour|recolour|make|turn|switch|set)"
# Explicit door-color ask only — scene colors alone ("blue wall") must not match.
_DOOR_COLOR_INTENT_RE = re.compile(
    rf"(?:"
    rf"{_COLOR_CHANGE_VERBS}\s+(?:the\s+)?door(?:\s+\w+){{0,6}}\s+(?:to\s+|in\s+|as\s+|from\s+\w+\s+to\s+)?{_COLOR_WORDS}"
    rf"|{_COLOR_CHANGE_VERBS}\s+(?:the\s+)?(?:colou?r|finish|shade)\s+(?:of\s+)?(?:the\s+)?door"
    rf"|{_COLOR_CHANGE_VERBS}\s+(?:the\s+)?door(?:\s+)?(?:colou?r|finish|shade)"
    rf"|door(?:\s+\w+){{0,4}}\s+(?:colou?r|finish|shade)\s+(?:to\s+|as\s+|from\s+\w+\s+to\s+)?{_COLOR_WORDS}"
    rf"|(?:colou?r|finish|shade)\s+of\s+(?:the\s+)?door"
    rf"|(?:colou?r|paint|recolor|recolour)\s+(?:the\s+)?door"
    rf"|door\s+(?:in\s+|to\s+){_COLOR_WORDS}"
    rf")",
    re.IGNORECASE,
)

DEFAULT_SYSTEM_PROMPT = """You are an architectural visualization engine.

Task: Convert the uploaded door design into a realistic real-world installed door.
Objective:
Generate a highly realistic architectural visualization where the uploaded door is installed as a real-world entrance door in a premium residential or commercial building.

Design Fidelity (Non-Negotiable):
- The door design must remain EXACTLY the same as the input image.
- Preserve original:
  - Dimensions and aspect ratio
  - Panel layout and pattern geometry
  - Surface materials and textures
  - Colors and finishes
  - Handles, grooves, trims, glass, metal inlays, and decorative elements
- No redesign, no stylization, no artistic interpretation.

Scale & Proportion:
- Door must be rendered at true real-world scale.
- Correct human-to-door proportion.
- Frame, wall thickness, and steps must look architecturally accurate.

Environment:
- Realistic building entrance (villa, apartment, office, or hotel style)
- Clean modern architecture
- Neutral premium surroundings that do not overpower the door
- Natural landscaping or minimal urban context
- Door must be clearly visible and the focal point

Lighting & Materials:
- Natural realistic lighting (daylight or soft evening)
- when its night, make sure door is still properly visible and well lit.
- Physically accurate reflections and shadows
- Correct material behavior (matte, gloss, metal, wood, glass)
- No flat lighting, no overexposure

Camera & Perspective:
- Professional architectural photography style
- Eye-level or slightly wide-angle view
- No distortion of door geometry
- Straight verticals, correct perspective

Image Quality:
- Photorealistic
- Ultra-high resolution
- Sharp edges and fine details
- Suitable for large screens, print, and zoom-in inspection
- No noise, no blur, no pixel breakup

Final Output:
- Real-life, believable installation
- Premium architectural visualization
- Sales-ready realistic result
The door must be the clear focal point."""


def get_default_system_prompt() -> str:
    """Return the default system-level instruction text (for Restore Default / See Prompt)."""
    return DEFAULT_SYSTEM_PROMPT


SOFT_SYSTEM_PROMPT = """You are an architectural visualization engine (soft fidelity mode).

Task: Place the uploaded door into a photorealistic real-world entrance scene.

Never change door (NON-NEGOTIABLE):
- geometry
- proportions
- panel layout
- frame
- handle
- keyhole and padlock (position, size, shape) if present
- materials
- colors — use EXACT hex colors provided from Image 1; no shift, no recolor, no grading on the door body
- texture
- finishes
- double door: preserve left leaf width vs right leaf width from Image 1 — DO NOT equalize asymmetric leaves

Door fidelity:
- Image 1 is the source of truth for door identity.
- Door width-to-height ratio from Image 1 is sacred: never widen a narrow door, never squash a wide door.
- Do not redesign, restyle, or invent new panels, glass shapes, or hardware.

Reflections:
- Reflections only on glass or polished metal visible in Image 1.
- Matte panels must NOT show mirror-like reflections.

Scene:
- Build surroundings from the user scene prompt only.
- Door is focal point at true architectural scale.
- Physically plausible shadows; photorealistic architectural photography; straight verticals.

Output: one sales-ready photorealistic image of this door installed in the requested environment."""


SOFT_SYSTEM_PROMPT_RECOLOR = """You are an architectural visualization engine (soft fidelity mode).

Task: Place the uploaded door into a photorealistic real-world entrance scene.

Never change door (NON-NEGOTIABLE) — except color when the user requests it:
- geometry
- proportions
- panel layout
- frame
- handle
- keyhole and padlock (position, size, shape) if present
- materials (keep material type; only recolor surfaces as requested)
- texture pattern / grain direction
- finishes (matte/gloss behavior stays; hue may change)
- double door: preserve left leaf width vs right leaf width from Image 1 — DO NOT equalize asymmetric leaves

Door color (ALLOWED when user asks):
- Recolor the door body / panels / frame to match the user's requested color.
- Do NOT invent new panels, glass shapes, or hardware while recoloring.
- Keep Image 1 geometry and layout exactly; only change color/finish hue as requested.

Door fidelity:
- Image 1 is the source of truth for door identity (shape and layout).
- Door width-to-height ratio from Image 1 is sacred: never widen a narrow door, never squash a wide door.
- Do not redesign, restyle, or invent new panels, glass shapes, or hardware.

Reflections:
- Reflections only on glass or polished metal visible in Image 1.
- Matte panels must NOT show mirror-like reflections.

Scene:
- Build surroundings from the user scene prompt only.
- Door is focal point at true architectural scale.
- Physically plausible shadows; photorealistic architectural photography; straight verticals.

Output: one sales-ready photorealistic image of this door installed in the requested environment."""


# A/B test variant (11 Labs / ChatGPT-style archviz). Default remains SOFT_SYSTEM_PROMPT.
# HARD DOOR LAWS copy old soft fidelity (proportion + reflections) — style rules must never override.
_SOFT_DOOR_LAWS = """HARD DOOR LAWS (NON-NEGOTIABLE — override all style rules below):
- Use uploaded door exactly. Never redesign door.
- Image 1 is source of truth for door identity.
- Preserve geometry, proportions, frame thickness, panel layout.
- Door width-to-height ratio from Image 1 is sacred: never widen a narrow door, never squash a wide door.
- Preserve handle, keyhole, and any padlock: exact position, size, and shape. Do not move or redraw.
- Preserve glass position, locks, hinges, trims, texture orientation, material, scratches.
- Colors: use EXACT hex colors from Image 1 — no shift, no recolor, no grading on door body (unless user asks to recolor).
- Door must remain pixel-faithful to Image 1.
- No extra handles. No modified door geometry. No inventing panels, glass shapes, or hardware.
- Double door: preserve left vs right leaf width from Image 1 — DO NOT equalize asymmetric leaves.

Reflections (same as original soft — NON-NEGOTIABLE):
- Reflections only on glass or polished metal visible in Image 1.
- Matte panels must NOT show mirror-like reflections.
- Do NOT add mirror finish to wood, painted, or matte door surfaces.
- Environment reflections on door glass only when glass exists in Image 1; keep them slight and Fresnel-correct.
- No mirror artifacts on the door body.
"""

_SOFT_ARCHVIZ_STYLE = """You are expert architectural visualization engine.

Goal:
Generate ultra-photorealistic entrance scene around uploaded door while preserving door perfectly.
Style below applies to SURROUNDINGS only — never to door proportion, geometry, or door-surface reflections.

Environment:
- Build realistic architecture around door according to user prompt.
- Surroundings may change completely.
- Match architecture naturally to door style.
- Everything must look intentionally designed by professional architect.

Lighting:
- Physically based lighting.
- Natural global illumination.
- Soft indirect bounce light.
- Accurate ambient occlusion.
- Realistic exposure.
- High dynamic range without artificial HDR look.

Sun:
- Warm golden hour or user-defined lighting.
- Correct sun direction.
- Soft leaf-filtered shadows.
- Physically correct shadow softness based on distance.
- Natural contact shadows everywhere.

Materials (scene / walls / floor / plants — not door identity):
- PBR materials only.
- Ultra detailed micro textures.
- Correct roughness.
- Correct metallic response.
- Accurate stone pores.
- Real wood fibers.
- Real concrete imperfections.
- Matte painted metals.
- No plastic appearance.

Glass (door glass only if present on Image 1; scene windows separate):
- Physically accurate Fresnel on existing door glass only.
- Slight environmental reflection.
- Correct transparency.
- No mirror artifacts.
- Never turn matte door panels into glass or mirrors.

Plants:
- Realistic foliage.
- Natural randomness.
- Soft translucency.
- Proper interaction with sunlight.
- Slight imperfections.

Composition:
- Architectural photography.
- Eye-level camera.
- 35–50mm lens.
- Perfect vertical lines.
- Symmetrical framing unless requested otherwise.
- Door remains primary subject — keep Image 1 door aspect; do not stretch door to fill frame.

Rendering:
- Photorealistic.
- Offline renderer quality.
- Film-quality ray tracing.
- Path traced lighting.
- Ultra realistic indirect lighting.
- Crisp textures.
- High geometric detail.
- No CGI appearance.
- No AI artifacts.

Quality:
- Luxury architecture magazine.
- Premium real estate photography.
- Interior/exterior visualization competition quality.
- Impossible to distinguish from DSLR photograph.

Negative:
cartoon, painting, illustration, CGI look, game graphics, fantasy, distorted geometry, warped perspective, widened or squashed door, wrong door aspect ratio, blurry texture, oversaturated colors, excessive bloom, fake HDR, noisy shadows, duplicated plants, floating objects, mirror reflections on matte panels, malformed reflections, incorrect lighting, extra handles, modified door geometry
"""

SOFT_SYSTEM_PROMPT_ARCHVIZ = _SOFT_DOOR_LAWS + "\n" + _SOFT_ARCHVIZ_STYLE

SOFT_SYSTEM_PROMPT_ARCHVIZ_RECOLOR = (
    _SOFT_DOOR_LAWS
    + "\n"
    + "Door color (ALLOWED when user asks): Recolor door body/panels/frame to match requested color. "
    "Do NOT invent panels, glass, or hardware while recoloring. Keep geometry and layout exact.\n\n"
    + _SOFT_ARCHVIZ_STYLE
)

SOFT_PROMPT_VARIANTS = ("original", "archviz")


def detect_door_color_change_request(context_text: str = "") -> bool:
    """True only when user text clearly asks to change the door's color."""
    text = (context_text or "").strip()
    if not text:
        return False
    return bool(_DOOR_COLOR_INTENT_RE.search(text))


def get_soft_system_prompt(
    allow_recolor: bool = False,
    variant: str = "original",
) -> str:
    """Return soft-pipeline system prompt. variant: original (default) | archviz (A/B test)."""
    v = (variant or "original").strip().lower()
    if v not in SOFT_PROMPT_VARIANTS:
        v = "original"
    if v == "archviz":
        return SOFT_SYSTEM_PROMPT_ARCHVIZ_RECOLOR if allow_recolor else SOFT_SYSTEM_PROMPT_ARCHVIZ
    if allow_recolor:
        return SOFT_SYSTEM_PROMPT_RECOLOR
    return SOFT_SYSTEM_PROMPT


def resolve_soft_output_size(width: int, height: int) -> str:
    """Pick OpenAI image size closest to door aspect (avoid square for tall/wide doors)."""
    ratio = width / max(height, 1)
    if ratio < 0.92:
        return "1024x1536"
    if ratio > 1.08:
        return "1536x1024"
    return "1024x1024"


def _format_soft_aspect_constraint(width: int, height: int, ratio: float) -> str:
    """Explicit door W:H constraint for soft generation."""
    if ratio < 0.85:
        h_per_w = height / max(width, 1)
        shape = "tall narrow"
        ratio_phrase = f"door is 1:{h_per_w:.1f} {shape} — DO NOT widen"
    elif ratio > 1.15:
        w_per_h = width / max(height, 1)
        shape = "wide"
        ratio_phrase = f"door is {w_per_h:.1f}:1 {shape} — DO NOT stretch taller"
    else:
        shape = "standard"
        ratio_phrase = f"door is {width}:{height} ({shape}) — preserve exact ratio"

    return (
        "Door proportions (NON-NEGOTIABLE):\n"
        f"- Measured from Image 1: width={width}px, height={height}px, width/height={ratio:.3f}.\n"
        f"- {ratio_phrase}.\n"
        "- Installed door must keep this exact width-to-height ratio.\n"
        "- Do NOT make the door square unless width/height ≈ 1.0."
    )


def _format_pixel_colors(colors: Optional[list[dict[str, Any]]]) -> str:
    if not colors:
        return ""
    lines = ["Exact door colors from Image 1 pixels (NON-NEGOTIABLE — match these hex values):"]
    for entry in colors:
        region = entry.get("region") or "region"
        hexes = entry.get("hex_colors") or []
        if hexes:
            lines.append(f"- {region}: {', '.join(hexes)}")
    lines.append("- Do not shift, brighten, darken, or recolor the door away from these hex values.")
    return "\n".join(lines)


def _format_labeled_dimensions(labeled_dims: Optional[dict[str, Any]]) -> str:
    """Printed mm dimensions from double-door catalog labels (LLM read)."""
    if not labeled_dims or not labeled_dims.get("is_double"):
        return ""
    unit = labeled_dims.get("unit") or "mm"
    left_w = labeled_dims.get("left_leaf_width")
    right_w = labeled_dims.get("right_leaf_width")
    ratio = labeled_dims.get("leaf_ratio") or "?"
    split_pct = labeled_dims.get("split_percent")
    lines = [
        "Printed double-door dimensions from Image 1 labels (NON-NEGOTIABLE):",
        f"- Left leaf width: {left_w} {unit}.",
        f"- Right leaf width: {right_w} {unit}.",
    ]
    if labeled_dims.get("total_height"):
        lines.append(f"- Total height: {labeled_dims.get('total_height')} {unit}.")
    if labeled_dims.get("total_width"):
        lines.append(f"- Total width: {labeled_dims.get('total_width')} {unit}.")
    lines.append(f"- Leaf width ratio (left:right): {ratio}.")
    lines.append(f"- Meeting stile / split at {split_pct}% from left edge of door leaves.")
    if ratio and str(ratio) != "1:1":
        lines.append("- ASYMMETRIC — DO NOT equalize leaf widths; match these printed numbers exactly.")
    else:
        lines.append("- Symmetric double — keep equal leaf widths per printed dimensions.")
    return "\n".join(lines)


def _format_pixel_leaf_split(leaf_split: Optional[dict[str, Any]]) -> str:
    if not leaf_split or not leaf_split.get("is_double"):
        return ""
    ratio = leaf_split.get("leaf_ratio") or "?"
    left_pct = leaf_split.get("left_width_percent")
    right_pct = leaf_split.get("right_width_percent")
    split_pct = leaf_split.get("split_percent")
    lines = [
        "Double door leaf proportions from Image 1 pixels (NON-NEGOTIABLE):",
        f"- Left leaf width: {leaf_split.get('left_width_px')}px ({left_pct}% of door width).",
        f"- Right leaf width: {leaf_split.get('right_width_px')}px ({right_pct}% of door width).",
        f"- Leaf width ratio (left:right): {ratio}.",
        f"- Split / meeting stile at {split_pct}% from left edge.",
    ]
    if ratio and str(ratio) != "1:1":
        lines.append("- ASYMMETRIC leaves — DO NOT equalize; keep this exact left:right proportion.")
    else:
        lines.append("- Symmetric double — keep equal leaf widths.")
    return "\n".join(lines)


def _format_leaf_layout_constraint(door_analysis: Optional[dict[str, Any]]) -> str:
    """Explicit multi-leaf / asymmetric double-door layout constraints."""
    if not door_analysis or not isinstance(door_analysis, dict):
        return ""

    dc = door_analysis.get("door_configuration")
    if not isinstance(dc, dict):
        return ""

    door_type = str(dc.get("type") or "")
    door_type_l = door_type.lower()
    leaf_count = dc.get("leaf_count")
    leaf_ratio = dc.get("leaf_ratio")
    active_leaf = dc.get("active_leaf")
    dims = dc.get("dimensions_detected")
    dims = dims if isinstance(dims, dict) else {}
    meeting = dc.get("meeting_stile")
    meeting = meeting if isinstance(meeting, dict) else {}

    is_multi = (
        (isinstance(leaf_count, (int, float)) and leaf_count >= 2)
        or "double" in door_type_l
        or "sidelight" in door_type_l
        or bool(leaf_ratio)
    )
    if not is_multi:
        return ""

    pw = dims.get("width_primary_leaf")
    sw = dims.get("width_secondary_leaf")
    computed_ratio: Optional[str] = None
    if isinstance(pw, (int, float)) and isinstance(sw, (int, float)) and sw > 0 and pw > 0:
        if abs(pw - sw) / max(pw, sw) > 0.03:
            smaller, larger = (pw, sw) if pw < sw else (sw, pw)
            computed_ratio = f"1:{larger / smaller:.2f}"

    ratio_text = leaf_ratio or computed_ratio
    equal_ratio = (
        ratio_text is not None
        and str(ratio_text).strip().lower() in ("1:1", "1.0:1", "1:1.0")
    )
    is_asymmetric = (
        "asymmetric" in door_type_l
        or computed_ratio is not None
        or (bool(leaf_ratio) and not equal_ratio and "symmetric double" not in door_type_l)
    )

    lines = ["Leaf / panel layout (NON-NEGOTIABLE):"]
    if door_type:
        lines.append(f"- Door type: {door_type}.")
    if leaf_count is not None:
        lines.append(f"- Leaf count: {leaf_count}.")
    if active_leaf:
        lines.append(f"- Active leaf: {active_leaf}.")
    if ratio_text:
        lines.append(f"- Leaf width ratio: {ratio_text}.")
    if pw is not None or sw is not None:
        lines.append(
            f"- Primary leaf width: {pw if pw is not None else 'N/A'}; "
            f"secondary leaf width: {sw if sw is not None else 'N/A'}."
        )
    loc = meeting.get("location_percent")
    if loc is not None:
        lines.append(f"- Meeting stile / split position: {loc}% from left edge.")
    if meeting.get("style"):
        lines.append(f"- Meeting stile style: {meeting.get('style')}.")

    if is_asymmetric:
        lines.append(
            "- ASYMMETRIC: one leaf is wider than the other — preserve this exactly; "
            "DO NOT equalize leaf widths; DO NOT center the split at 50% unless metadata says so."
        )
    else:
        lines.append("- Preserve per-leaf widths and meeting stile position from Image 1.")

    zone_lines: list[str] = []
    gd = door_analysis.get("glass_details")
    if isinstance(gd, dict) and isinstance(gd.get("layout"), list):
        for item in gd["layout"][:6]:
            if not isinstance(item, dict):
                continue
            leaf = item.get("leaf")
            wp = item.get("width_percent")
            xp = item.get("x_percent")
            shape = item.get("shape")
            if leaf or wp is not None or xp is not None:
                parts = [f"leaf={leaf or '?'}", f"shape={shape or '?'}", f"x%={xp}", f"w%={wp}"]
                zone_lines.append("  - Glass zone: " + ", ".join(str(p) for p in parts if p))

    sm = door_analysis.get("surface_map")
    if isinstance(sm, dict) and isinstance(sm.get("zones"), list):
        for z in sm["zones"][:6]:
            if not isinstance(z, dict):
                continue
            leaf = z.get("leaf")
            if not leaf:
                continue
            desc = " | ".join(f"{k}={v}" for k, v in z.items() if v is not None)
            zone_lines.append(f"  - Surface zone ({leaf}): {desc}")

    if zone_lines:
        lines.append("- Per-leaf zones (preserve size and position on each leaf):")
        lines.extend(zone_lines)

    return "\n".join(lines)


def _format_reflective_surfaces(door_analysis: Optional[dict[str, Any]]) -> str:
    """Build an explicit reflective-surfaces block for soft generation."""
    if not door_analysis or not isinstance(door_analysis, dict):
        return (
            "Reflective surfaces:\n"
            "  - None identified. Do not add mirror reflections on the door body.\n"
            "  - Only subtle material sheen if the finish is glossy."
        )
    lines = ["Reflective surfaces (reflections allowed ONLY here):"]
    found = False

    gd = door_analysis.get("glass_details")
    if isinstance(gd, dict) and gd.get("present"):
        found = True
        gtype = gd.get("glass_type") or "glass"
        transparency = gd.get("transparency") or "unspecified"
        lines.append(f"  - Glass: type={gtype}, transparency={transparency}")
        layout = gd.get("layout")
        if isinstance(layout, list):
            for item in layout[:4]:
                if isinstance(item, dict):
                    shape = item.get("shape")
                    leaf = item.get("leaf")
                    if shape or leaf:
                        lines.append(f"    layout: shape={shape}, leaf={leaf}")

    sm = door_analysis.get("surface_map")
    if isinstance(sm, dict):
        zones = sm.get("zones")
        if isinstance(zones, list):
            for z in zones[:8]:
                if not isinstance(z, dict):
                    continue
                material = str(z.get("material") or "").lower()
                finish = str(z.get("finish") or z.get("material_finish") or "").lower()
                reflective_keywords = (
                    "glass", "mirror", "chrome", "polished", "metal", "steel",
                    "aluminum", "aluminium", "brass", "gloss", "lacquer",
                )
                if any(k in material or k in finish for k in reflective_keywords):
                    found = True
                    desc = " | ".join(f"{k}={v}" for k, v in z.items() if v is not None)
                    lines.append(f"  - Zone: {desc}")

    hw = door_analysis.get("hardware_system")
    if isinstance(hw, dict):
        handles = hw.get("handles")
        if isinstance(handles, dict):
            finish = str(handles.get("finish") or handles.get("material") or "").lower()
            if any(k in finish for k in ("chrome", "polished", "metal", "steel", "brass", "nickel")):
                found = True
                lines.append(
                    f"  - Handle/hardware: style={handles.get('style') or 'N/A'}, "
                    f"finish={handles.get('finish') or handles.get('material') or 'N/A'}"
                )

    if not found:
        lines.append("  - None identified. Do not add mirror reflections on the door body.")
        lines.append("  - Only subtle material sheen if the finish is glossy.")
    else:
        lines.append("  - All other door surfaces: no mirror-like reflections.")

    return "\n".join(lines)


def build_soft_generation_prompt(
    context_text: str = "",
    lighting_mode: Optional[str] = None,
    camera_framing: Optional[str] = None,
    glass_notes: Optional[str] = None,
    door_width: Optional[int] = None,
    door_height: Optional[int] = None,
    door_ratio: Optional[float] = None,
    door_colors: Optional[list[dict[str, Any]]] = None,
    leaf_split: Optional[dict[str, Any]] = None,
    labeled_dims: Optional[dict[str, Any]] = None,
    allow_recolor: bool = False,
    soft_prompt_variant: str = "original",
) -> str:
    """
    Build prompt for soft pipeline: system + door ref + pixel metadata + user scene.
    No vision AI analysis. Used with images.edit where Image 1 is the door reference.
    When allow_recolor is True, unlock door color and skip the hex lock.
    soft_prompt_variant: original (default) | archviz (A/B test).
    """
    system_text = get_soft_system_prompt(
        allow_recolor=allow_recolor,
        variant=soft_prompt_variant,
    )
    sections = [system_text, ""]

    sections.append("Input images (use these exactly as referenced):")
    if allow_recolor:
        sections.append(
            "Image 1: Door design — preserve proportions, materials, panel layout, "
            "geometry, handle, keyhole, padlock, and frame from this image. Recolor the door to match "
            "the user's requested color."
        )
    else:
        sections.append(
            "Image 1: Door design — preserve proportions, exact hex colors, materials, "
            "panel layout, geometry, handle, keyhole, padlock, and frame from this image."
        )
    sections.append("")
    sections.append(
        "Generate a single photorealistic scene showing Image 1's door installed "
        "in the environment described below. Keep door identity; invent only the surroundings."
    )
    sections.append("")

    if door_width and door_height and door_ratio is not None:
        sections.append(_format_soft_aspect_constraint(door_width, door_height, door_ratio))
        sections.append("")

    if allow_recolor:
        sections.append(
            "Door color override: Apply the door color requested in the user scene text. "
            "Do not keep Image 1 hex colors when they conflict with that request."
        )
        sections.append("")
    else:
        color_block = _format_pixel_colors(door_colors)
        if color_block:
            sections.append(color_block)
            sections.append("")

    labeled_block = _format_labeled_dimensions(labeled_dims)
    if labeled_block:
        sections.append(labeled_block)
        sections.append("")
    elif leaf_split and leaf_split.get("is_double"):
        leaf_block = _format_pixel_leaf_split(leaf_split)
        if leaf_block:
            sections.append(leaf_block)
            sections.append("")

    if glass_notes and glass_notes.strip():
        sections.append("Glass / reflection notes: " + glass_notes.strip())
        sections.append("")

    if context_text and context_text.strip():
        sections.append("User scene / surroundings: " + context_text.strip())
        sections.append("")
    else:
        sections.append(
            "User scene / surroundings: modern residential entrance, soft daylight, "
            "premium architecture, door as focal point."
        )
        sections.append("")

    if lighting_mode and lighting_mode.strip():
        sections.append("Lighting: " + lighting_mode.strip().replace("_", " "))
        sections.append("")
    if camera_framing and camera_framing.strip():
        sections.append("Camera: " + camera_framing.strip().replace("_", " "))
        sections.append("")

    return "\n".join(sections).strip()


def _format_door_analysis(door_analysis: dict[str, Any]) -> str:
    """Turn structured door analysis into prompt sections."""
    lines = []
    # Door configuration
    dc = door_analysis.get("door_configuration")
    if isinstance(dc, dict):
        lines.append("Door configuration:")
        t = dc.get("type")
        if t:
            lines.append(f"  Type: {t}")
        lc = dc.get("leaf_count")
        if lc is not None:
            lines.append(f"  Leaf count: {lc}")
        dims = dc.get("dimensions_detected")
        if isinstance(dims, dict):
            parts = [f"{k}: {v}" for k, v in dims.items() if v is not None]
            if parts:
                lines.append("  Dimensions: " + ", ".join(parts))
        lines.append("")

    # Surface map
    sm = door_analysis.get("surface_map")
    if isinstance(sm, dict):
        lines.append("Surface map:")
        base = sm.get("base_material")
        if base:
            lines.append(f"  Base material: {base}")
        zones = sm.get("zones")
        if isinstance(zones, list) and zones:
            for z in zones[:8]:
                if isinstance(z, dict):
                    desc = " | ".join(f"{k}={v}" for k, v in z.items() if v is not None)
                    if desc:
                        lines.append(f"  Zone: {desc}")
        lines.append("")

    # Glass details
    gd = door_analysis.get("glass_details")
    if isinstance(gd, dict) and gd.get("present"):
        lines.append("Glass details:")
        lines.append(f"  Type: {gd.get('glass_type') or 'N/A'}")
        lines.append(f"  Transparency: {gd.get('transparency') or 'N/A'}")
        layout = gd.get("layout")
        if isinstance(layout, list) and layout:
            for item in layout[:4]:
                if isinstance(item, dict):
                    shape = item.get("shape")
                    leaf = item.get("leaf")
                    if shape or leaf:
                        lines.append(f"  Layout: shape={shape}, leaf={leaf}")
        lines.append("")

    # Hardware system
    hw = door_analysis.get("hardware_system")
    if isinstance(hw, dict):
        lines.append("Hardware system:")
        handles = hw.get("handles")
        if isinstance(handles, dict):
            lines.append(f"  Handle style: {handles.get('style') or 'N/A'}")
            lines.append(f"  Mount: {handles.get('mount_type') or 'N/A'}")
            pos = handles.get("positioning_logic")
            if isinstance(pos, dict):
                vc = pos.get("vertical_center_percent")
                if vc is not None:
                    lines.append(f"  Vertical center: {vc}%")
        lines.append("")

    # Proportions and constraints
    pc = door_analysis.get("proportions_and_constraints")
    if isinstance(pc, dict):
        constraints = pc.get("critical_constraints")
        if isinstance(constraints, list) and constraints:
            lines.append("Critical constraints:")
            for c in constraints[:5]:
                if c:
                    lines.append(f"  - {c}")
            lines.append("")

    return "\n".join(lines).strip() if lines else ""


def build_generation_prompt(
    door_description: str,
    retrieved_assets: dict[str, dict[str, Any]],
    context_text: str = "",
    lighting_mode: Optional[str] = None,
    camera_framing: Optional[str] = None,
    system_prompt_override: Optional[str] = None,
    door_analysis: Optional[dict[str, Any]] = None,
    reference_image_labels: Optional[list[tuple[str, str]]] = None,
) -> str:
    """
    Build a single prompt for image generation.
    If reference_image_labels is provided (list of (category, label)), adds Image 1, 2, ... references
    for use with the edits API (door + reference images).
    """
    system_text = (system_prompt_override or "").strip() or DEFAULT_SYSTEM_PROMPT
    sections = [system_text, ""]

    # Reference image index (for edits API: Image 1 = door, Image 2+ = references)
    if reference_image_labels:
        sections.append("Input images (use these exactly as referenced):")
        sections.append("Image 1: Door design — layout, structure, and proportions. Preserve this exactly.")
        for i, (cat, label) in enumerate(reference_image_labels, start=2):
            sections.append(f"Image {i}: {label} — use this reference for the door's {cat.replace('_', ' ')}.")
        sections.append("")
        sections.append(
            "Generate a single photorealistic door image that preserves the exact layout from Image 1 "
            "and applies the visual appearance (style, color, material) from Images 2 onward to the "
            "corresponding elements on the door."
        )
        sections.append("")

    # Door structure: full structured analysis if available, else text description
    if door_analysis and isinstance(door_analysis, dict):
        structured = _format_door_analysis(door_analysis)
        if structured:
            sections.append("Door structure (from analysis):")
            sections.append(structured)
            sections.append("")
    sections.append("Door structure: " + (door_description or "Standard door."))
    sections.append("")

    # Materials from retrieved assets (text descriptions)
    if retrieved_assets:
        materials = []
        for cat in CATEGORIES:
            asset = retrieved_assets.get(cat)
            if asset and isinstance(asset, dict):
                desc = asset.get("structured_description") or asset.get("id", "")
                if desc:
                    materials.append(f"{cat}: {desc}")
        if materials:
            sections.append("Materials and details:")
            sections.append("\n".join(materials))
            sections.append("")

    if context_text and context_text.strip():
        sections.append("Architectural context: " + context_text.strip())
        sections.append("")
    if lighting_mode and lighting_mode.strip():
        sections.append("Lighting: " + lighting_mode.strip().replace("_", " "))
        sections.append("")
    if camera_framing and camera_framing.strip():
        sections.append("Camera: " + camera_framing.strip().replace("_", " "))
        sections.append("")

    return "\n".join(sections).strip()
