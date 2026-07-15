#!/usr/bin/env python3
"""
Ingest assets from assets/ into FAISS and PostgreSQL.
Directory layout (supported):
  - assets/<category>/<id>.<ext>
  - assets/references/<category>/<id>.<ext>
  - assets/references/handle/handle_colors/<id>.<ext>  → category handle_colors
  - assets/references/Stone/<id>.<ext>                 → category stone
  - assets/references/hardware/NumberPad/<id>.<ext>    → category hardware
  - assets/references/hardware/Scanner/<id>.<ext>     → category hardware

Categories: glass_style, handle, handle_colors, hardware, stone, wood_texture, doors.

Optional sidecar JSON:
  - <id>.json with structured_description and compatibility_tags/tags

If no JSON, uses filename as description or optionally calls GPT-4o to describe (--describe).
"""
import argparse
import json
import sys
from pathlib import Path

# Repo root so `backend` package is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from backend import embedding_service, vector_store, metadata_store

ASSETS_DIR = str(Path(__file__).resolve().parent.parent / "assets")
CATEGORIES = vector_store.CATEGORIES

# Folder names under assets/references/ and their category (doors excluded – use assets/doors/ for catalog only)
REFERENCE_FOLDERS = [
    ("glass_style", "glass_style"),
    ("handle", "handle"),
    ("hardware", "hardware"),
    ("Stone", "stone"),
    ("wood_texture", "wood_texture"),
]
# Nested: parent / subfolder -> category
REFERENCE_NESTED = [
    ("handle", "handle_colors", "handle_colors"),
    ("hardware", "NumberPad", "hardware"),
    ("hardware", "Scanner", "hardware"),
]


def find_assets(base: Path) -> dict[str, list[tuple[str, Path, dict]]]:
    """Return { category: [(id, image_path, meta), ...] }."""
    out: dict[str, list[tuple[str, Path, dict]]] = {cat: [] for cat in CATEGORIES}

    image_exts = (".png", ".jpg", ".jpeg", ".webp", ".gif")

    def add_from_folder(folder: Path, category_name: str) -> None:
        if not folder.is_dir():
            return
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in image_exts:
                aid = f.stem
                meta = {}
                json_path = f.with_suffix(".json")
                if json_path.exists():
                    try:
                        with open(json_path) as fp:
                            meta = json.load(fp)
                    except Exception:
                        meta = {}
                out[category_name].append((aid, f, meta))

    # 1) Standard layout: assets/<category>/
    for cat in CATEGORIES:
        add_from_folder(base / cat, cat)

    # 2) References layout: assets/references/<folder>/ and nested paths
    refs = base / "references"
    if refs.is_dir():
        for folder_name, category in REFERENCE_FOLDERS:
            add_from_folder(refs / folder_name, category)
        for parent, subfolder, category in REFERENCE_NESTED:
            add_from_folder(refs / parent / subfolder, category)

    return out


def description_for_asset(asset_id: str, image_path: Path, meta: dict, use_vision: bool) -> str:
    """Get descriptive text: from meta, or from GPT-4o if use_vision."""
    if meta.get("structured_description"):
        return meta["structured_description"]
    if meta.get("description"):
        return meta["description"]
    if use_vision:
        try:
            from backend import vision_service
            data = vision_service.analyze_door_image(str(image_path))
            return data.get("raw_text") or data.get("description") or asset_id
        except Exception:
            pass
    return asset_id.replace("-", " ").replace("_", " ").title()


def main():
    ap = argparse.ArgumentParser(description="Ingest assets into FAISS and PostgreSQL")
    ap.add_argument("--assets-dir", default=ASSETS_DIR, help="Base assets directory")
    ap.add_argument("--describe", action="store_true", help="Use GPT-4o to describe images without JSON")
    ap.add_argument("--skip-db", action="store_true", help="Skip PostgreSQL (only update FAISS)")
    args = ap.parse_args()
    base = Path(args.assets_dir).resolve()
    if not base.is_dir():
        print(f"Assets dir not found: {base}")
        sys.exit(1)
    # Store image_path relative to repo root (e.g. backend/assets/...)
    project_root = _REPO_ROOT

    all_assets = find_assets(base)
    conn = None if args.skip_db else metadata_store.get_connection()
    try:
        if conn:
            metadata_store.ensure_schema(conn)
        for category in CATEGORIES:
            items = all_assets.get(category, [])
            if not items:
                print(f"  {category}: no assets")
                continue
            ids = []
            descriptions = []
            for aid, image_path, meta in items:
                desc = description_for_asset(aid, image_path, meta, args.describe)
                ids.append(aid)
                descriptions.append(desc)
                if conn:
                    # Store path relative to project root so /api/asset-file can resolve reliably
                    path_abs = image_path.resolve()
                    try:
                        path_rel = path_abs.relative_to(project_root)
                    except ValueError:
                        path_rel = path_abs
                    path_str = str(path_rel).replace("\\", "/")
                    tags = meta.get("compatibility_tags", meta.get("tags", []))
                    if isinstance(tags, str):
                        tags = [tags] if tags else []
                    metadata_store.insert_asset(
                        conn,
                        id=aid,
                        category=category,
                        image_path=path_str,
                        structured_description=desc,
                        compatibility_tags=tags,
                    )
            if ids and descriptions:
                embeddings = embedding_service.embed_texts(descriptions)
                vector_store.build_index(category, ids, embeddings)
                print(f"  {category}: {len(ids)} assets indexed")
    finally:
        if conn:
            conn.close()
    print("Done.")


if __name__ == "__main__":
    main()
