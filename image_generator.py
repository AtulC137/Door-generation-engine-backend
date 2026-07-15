"""
Image generation: GPT Image 1.5 (OpenAI) to produce photorealistic door render.
Supports text-only generation (generate) and multi-image edit with reference images (edit + input_fidelity high).
"""
import base64
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

# Use gpt-image-1.5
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


def _output_dir() -> Path:
    d = os.getenv("OUTPUTS_DIR", "outputs")
    if not os.path.isabs(d):
        base = Path(__file__).resolve().parent.parent
        d = str(base / d)
    return Path(d) / "generation"


def generate_and_save(
    prompt: str,
    size: str = "1024x1024",
    quality: str = "high",
) -> str:
    """
    Generate image from text prompt using gpt-image-1.5 (no input images).
    Save to outputs/generation/, return file path.
    """
    client = _get_client()
    resp = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt[:4000],
        size=size,
        quality=quality,
        n=1,
    )
    b64 = resp.data[0].b64_json
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.png"
    path = out_dir / name
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64))
    return str(path)


def generate_and_save_with_images(
    image_paths: list[str],
    prompt: str,
    size: str = "1024x1024",
    quality: str = "high",
    input_fidelity: str = "high",
) -> str:
    """
    Generate image using images.edit with door + reference images. Image 1 should be the door design.
    Uses input_fidelity='high' to preserve reference details. Saves to outputs/generation/, returns path.
    """
    if not image_paths:
        return generate_and_save(prompt, size=size, quality=quality)

    client = _get_client()
    files = []
    try:
        for p in image_paths:
            path = Path(p)
            if not path.is_file():
                continue
            files.append(open(path, "rb"))
        if not files:
            return generate_and_save(prompt, size=size, quality=quality)

        # Edit endpoint: multiple images + prompt; high fidelity preserves reference details
        resp = client.images.edit(
            model=IMAGE_MODEL,
            image=files,
            prompt=prompt[:4000],
            n=1,
            size=size,
            quality=quality,
            input_fidelity=input_fidelity,
        )
    finally:
        for f in files:
            try:
                f.close()
            except Exception:
                pass

    b64 = resp.data[0].b64_json
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.png"
    path = out_dir / name
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64))
    return str(path)
