"""Phase 2: generate a house front-door image via OpenAI Image API."""
import os
import time
import base64

from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

OUTPUT_DIR = "generated_house"
DEFAULT_PROMPT = (
    "generate a modern style front door of a house with plants on both the "
    "sides and good warm lighting, close-up, a little bit of surrounding wall, "
    "photorealistic, straight-on front view"
)
MODEL = "gpt-image-1"
SIZE = "1024x1536"  # tall, matches a doorway shape


def generate(prompt=DEFAULT_PROMPT, out_dir=OUTPUT_DIR, size=SIZE):
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing (put it in .env)")

    client = OpenAI()
    resp = client.images.generate(model=MODEL, prompt=prompt, size=size, n=1)

    b64 = resp.data[0].b64_json
    img = base64.b64decode(b64)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"house_{int(time.time())}.png")
    with open(path, "wb") as f:
        f.write(img)
    print(f"generated: {path}")
    return path


if __name__ == "__main__":
    import sys

    p = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_PROMPT
    generate(p)
