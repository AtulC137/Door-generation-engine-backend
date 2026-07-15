"""
Adapter: run the door engine pipeline and save final output for the API.
"""
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from backend.engine.run import run as engine_run


def _generation_dir() -> Path:
    d = os.getenv("OUTPUTS_DIR", "outputs")
    if not os.path.isabs(d):
        base = Path(__file__).resolve().parent.parent
        d = str(base / d)
    return Path(d) / "generation"


def run_engine_generation(
    door_path: str,
    user_prompt: str,
    glass_notes: Optional[str] = None,
) -> str:
    """
    Run crop → ratio → env gen → detect → compose (no AI re-edit).
    Returns path to final PNG under outputs/generation/.
    """
    out_dir = _generation_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "engine_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    scene_prompt = (user_prompt or "").strip() or "modern residential entrance, soft daylight"

    paths = engine_run(
        prompt=scene_prompt,
        door_path=door_path,
        glass_notes=glass_notes,
        runs_dir=str(runs_dir),
    )

    name = f"{uuid.uuid4().hex}.png"
    dest = out_dir / name
    shutil.copy2(paths.final, dest)
    return str(dest)
