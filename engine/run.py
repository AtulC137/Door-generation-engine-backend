import argparse
import base64
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from .compose import compose
from .detect_miguel import default_weights_path, detect_doorway
from .preprocess import prepare_door


MODEL = "gpt-image-1"
SIZE = "1024x1536"

DEFAULT_DOOR = "processed_doors/2a1b4f4f-0326-4d67-ae57-c6ae6c72b979.png"

GEN_PROMPT = (
    "Create a photorealistic straight-on house entrance scene with one clear main doorway. "
    "Place a REALISTIC, SOLID, fully OPAQUE placeholder door in the doorway — "
    "a normal hinged panel door that clearly looks like a real door, with visible panels, "
    "a handle, and a frame — no glass, no transparent or see-through panels, no cutouts, no reflections. "
    "The door must be opaque so a door detector recognizes it easily, and contrast the wall so its edges are obvious. "
    "It must match the requested width-to-height proportion closely, be centered, vertical, and fill the doorway. "
    "The surrounding environment/scene must follow the user's request. "
    "Keep the scene front-facing with enough wall around the door."
)

SHADOW_RULES = (
    "NON-NEGOTIABLE RULES - YOU MUST OBEY EVERY ONE:\n"
    "1. Keep the pasted real door exactly where it is. Do NOT move, resize, rotate, redraw, or replace it.\n"
    "2. Preserve door proportions exactly.\n"
    "3. If a frame exists in the pasted door, keep it unchanged.\n"
    "4. Keep handle, keyhole, and any padlock position, size, and shape unchanged.\n"
    "5. Keep wood, paint, metal, and glass colors unchanged.\n"
    "6. ONLY improve realism: add shadows, light matching, edge integration, and reflections if glass exists.\n"
    "7. Do NOT redesign the architecture or move the doorway.\n"
    "VIOLATION OF ANY RULE = FAILED OUTPUT."
)

GLASS_RULE = (
    "This door has glass. Add believable environment reflections on the existing glass only."
)
NO_GLASS_RULE = (
    "This door has no glass. Do not invent any glass or transparent panels."
)


def _aspect_instruction(aspect_text: str, ratio: Optional[float] = None) -> str:
    shape_hint = ""
    target_line = (
        "NON-NEGOTIABLE: placeholder door width:height MUST equal this ratio exactly.\n"
    )
    if ratio is not None:
        if ratio >= 0.85:
            shape_hint = (
                f"This door is WIDE (width/height={ratio:.3f}). "
                "Placeholder MUST be similarly wide — not a skinny tall slab.\n"
            )
        else:
            shape_hint = (
                f"This door is TALL (width/height={ratio:.3f}). "
                "Placeholder MUST stay tall — not square, not overly wide.\n"
            )
        target_line = (
            "NON-NEGOTIABLE: placeholder door width:height MUST equal this ratio exactly "
            f"(target width/height ≈ {ratio:.3f}).\n"
        )
    return (
        f"Door aspect ratio (INTRINSIC cropped pixels): {aspect_text}.\n"
        f"{shape_hint}"
        f"{target_line}"
        "Measure the placeholder door in the image — if ratio drifts >5%, correct it.\n"
        "Do NOT invent a different proportion. Do NOT make a square door unless ratio≈1.0.\n"
        "Centered, perfectly vertical, fill doorway height, clear edges, wall margin around.\n"
        "Camera straight-on, no perspective distortion."
    )


def format_glass_instruction(glass_notes: Optional[str], has_glass: bool) -> str:
    notes = (glass_notes or "").strip()
    if notes:
        return f"Glass integration notes (user-specified): {notes}"
    return GLASS_RULE if has_glass else NO_GLASS_RULE


def get_default_system_prompt(door_path: Optional[str] = None) -> str:
    """Engine prompt text for UI display and run storage. If door_path provided, includes exact ratio."""
    aspect_text = "unknown"
    ratio = None
    if door_path:
        try:
            _, _, ratio, aspect_text = door_aspect(door_path)
        except Exception:
            aspect_text = "unknown"
            ratio = None
    return (
        f"--- Environment generation ---\n{GEN_PROMPT}\n\n"
        f"--- Placeholder door constraints ---\n{_aspect_instruction(aspect_text, ratio)}\n\n"
        f"--- Shadow edit ---\n{SHADOW_RULES}\n\n"
        f"--- Glass rules ---\n{GLASS_RULE}\n{NO_GLASS_RULE}"
    )


@dataclass(frozen=True)
class RunPaths:
    run_dir: str
    door: str
    generated: str
    detection: str
    overlap: str
    final: str


def _ensure_api_key():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing (put it in .env)")


def _write_b64_png(b64_json: str, path: str) -> str:
    img = base64.b64decode(b64_json)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(img)
    return path


def _copy_image(src: str, dst: str) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if img is None:
        shutil.copy(src, dst)
    else:
        cv2.imwrite(dst, img)
    return dst


def door_aspect(path: str) -> tuple[int, int, float, str]:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read door {path}")

    h, w = img.shape[:2]
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        ys, xs = np.where(alpha > 0)
        if len(xs) > 0 and len(ys) > 0:
            x0, x1 = xs.min(), xs.max() + 1
            y0, y1 = ys.min(), ys.max() + 1
            w = x1 - x0
            h = y1 - y0

    ratio = w / max(h, 1)
    text = f"{w}:{h} (ratio {ratio:.3f})"
    return w, h, ratio, text


def build_generate_prompt(
    user_prompt: str,
    aspect_text: str,
    ratio: Optional[float] = None,
) -> str:
    return (
        f"{GEN_PROMPT}\n\n"
        f"{_aspect_instruction(aspect_text, ratio)}\n\n"
        f"Scene requirements: {user_prompt}"
    )


def build_shadow_prompt(user_prompt: str, glass_instruction: str) -> str:
    return (
        f"{SHADOW_RULES}\n\n"
        f"{glass_instruction}\n"
        f"Match the scene lighting and architecture from this environment: {user_prompt}"
    )


def generate_env_image(client: OpenAI, prompt: str, out_path: str) -> str:
    resp = client.images.generate(
        model=MODEL,
        prompt=prompt,
        size=SIZE,
        n=1,
    )
    return _write_b64_png(resp.data[0].b64_json, out_path)


def edit_with_shadows(client: OpenAI, overlap_path: str, prompt: str, out_path: str) -> str:
    with open(overlap_path, "rb") as f:
        resp = client.images.edit(
            model=MODEL,
            image=f,
            prompt=prompt,
            input_fidelity="high",
            size=SIZE,
        )
    return _write_b64_png(resp.data[0].b64_json, out_path)


def run(
    prompt: str,
    door_path: str,
    glass_notes: Optional[str] = None,
    runs_dir: str = "runs",
) -> RunPaths:
    _ensure_api_key()
    client = OpenAI()

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(runs_dir, ts)
    os.makedirs(run_dir, exist_ok=True)

    paths = RunPaths(
        run_dir=run_dir,
        door=os.path.join(run_dir, "1_door.png"),
        generated=os.path.join(run_dir, "2_generated.png"),
        detection=os.path.join(run_dir, "3_detection.png"),
        overlap=os.path.join(run_dir, "4_overlap.png"),
        final=os.path.join(run_dir, "5_final.png"),
    )

    # 1) crop white bg → transparent door (ratio from cropped content)
    prepare_door(door_path, paths.door)
    w, h, ratio, aspect_text = door_aspect(paths.door)
    print(f"cropped door ratio: {aspect_text}")

    # 2) generate scene with placeholder door matching cropped ratio
    gen_prompt = build_generate_prompt(prompt, aspect_text, ratio)
    generate_env_image(client, gen_prompt, paths.generated)

    # 3) detect doorway + homography paste cropped door
    quad, _ = detect_doorway(
        paths.generated,
        debug_dir=run_dir,
        debug_name=os.path.basename(paths.detection),
        door_png=paths.door,
        weights=default_weights_path(),
    )

    overlap_path, _, _, _ = compose(
        paths.generated,
        paths.door,
        quad,
        debug_dir=run_dir,
        out_name=os.path.basename(paths.overlap),
    )
    if overlap_path != paths.overlap:
        _copy_image(overlap_path, paths.overlap)

    # 4) skip AI re-edit for now — preserve exact pasted door proportions
    # (shadows/reflections later). Final = homography overlap.
    _copy_image(paths.overlap, paths.final)

    return paths


def main():
    ap = argparse.ArgumentParser(description="Final Door Image Gen System")
    ap.add_argument("--prompt", required=True, help="Environment/lighting/doorway type prompt")
    ap.add_argument("--door", default=DEFAULT_DOOR, help="Path to door image")
    ap.add_argument("--glass-notes", default="", help="If door has glass: which part and how to integrate it")
    ap.add_argument("--runs-dir", default="runs", help="Folder to store per-run outputs")
    args = ap.parse_args()

    outs = run(
        prompt=args.prompt,
        door_path=args.door,
        glass_notes=args.glass_notes,
        runs_dir=args.runs_dir,
    )
    print(f"DONE -> {outs.run_dir}")
    print("  1_door.png")
    print("  2_generated.png")
    print("  3_detection.png")
    print("  4_overlap.png")
    print("  5_final.png")


if __name__ == "__main__":
    main()
