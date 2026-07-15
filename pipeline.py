"""
Orchestration: run the full design pipeline (vision → embed → retrieve → prompt → generate → store).
Supports full structured door analysis, reference images via images.edit, and system prompt override.
"""
import json
import os
import uuid as uuid_mod
from pathlib import Path
from typing import Any, Optional

from backend import vision_service, embedding_service, vector_store, metadata_store, prompt_builder, engine_service
from backend.engine.run import get_default_system_prompt


def _glass_notes_from_analysis(door_analysis: Optional[dict[str, Any]]) -> Optional[str]:
    if not (door_analysis and isinstance(door_analysis, dict)):
        return None
    gd = door_analysis.get("glass_details")
    if not isinstance(gd, dict) or not gd.get("present"):
        return None
    parts: list[str] = []
    t = (gd.get("glass_type") or "").strip()
    tr = (gd.get("transparency") or "").strip()
    if t:
        parts.append(f"type={t}")
    if tr:
        parts.append(f"transparency={tr}")
    layout = gd.get("layout")
    if isinstance(layout, list) and layout:
        first = layout[0] if isinstance(layout[0], dict) else None
        if first:
            leaf = (first.get("leaf") or "").strip()
            shape = (first.get("shape") or "").strip()
            if leaf or shape:
                parts.append(f"layout={leaf or 'leaf?'} {shape or 'shape?'}")
    if not parts:
        return "glass present; preserve glass areas exactly; add realistic reflections only on existing glass"
    return "glass present; preserve glass areas exactly; " + ", ".join(parts)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_asset_image_path(image_path: str) -> Optional[str]:
    """Resolve asset image_path (relative or absolute) to absolute file path."""
    if not (image_path and image_path.strip()):
        return None
    path = Path(image_path.strip().replace("\\", "/"))
    if path.is_absolute():
        return str(path) if path.is_file() else None
    base = _project_root()
    full = (base / path).resolve()
    try:
        full.relative_to(base)
    except ValueError:
        return None
    return str(full) if full.is_file() else None


def run_design_pipeline(
    door_image_path: str,
    context_text: str = "",
    glass_notes: Optional[str] = None,
    resolution: str = "1024x1024",
    door_weight: float = 0.6,
    selected_assets: Optional[dict[str, str]] = None,
    project_id: Optional[str] = None,
    lighting_mode: Optional[str] = None,
    camera_framing: Optional[str] = None,
    system_prompt_override: Optional[str] = None,
    door_analysis_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Run the full pipeline and return result dict with:
    run_id, generated_path, generated_image_url, prompt, retrieved_assets, similarity_scores, etc.
    If selected_assets is provided (category -> asset_id), use those instead of top-1 retrieval.
    If door_analysis_override is provided (from prior /api/analyze), skip vision and use it.
    When reference images are selected, uses images.edit with door + reference images and high input fidelity.
    """
    # 1. Vision analysis (or use precomputed)
    door_analysis_dict: Optional[dict[str, Any]] = None
    if door_analysis_override is not None:
        door_analysis_dict = door_analysis_override
        door_description = door_analysis_override.get("raw_text") or door_analysis_override.get("description") or ""
    else:
        door_data = vision_service.analyze_door_image(door_image_path)
        door_analysis_dict = door_data
        door_description = door_data.get("raw_text") or door_data.get("description") or ""

    # 2. Embed door description and context
    door_embedding = embedding_service.embed_text(door_description)
    context_embedding: Optional[list[float]] = None
    if context_text and context_text.strip():
        context_embedding = embedding_service.embed_text(context_text.strip())

    # 3. Load FAISS indices and retrieve top per category (or use overrides)
    vector_store.load_all_indices()
    overrides = selected_assets or {}
    top_ids: dict[str, str] = {}
    all_scores: dict[str, list[tuple[str, float]]] = {}

    if overrides:
        top_ids = {cat: overrides[cat] for cat in vector_store.CATEGORIES if overrides.get(cat)}
        all_scores = vector_store.query_all_categories(
            door_embedding,
            context_embedding=context_embedding,
            top_k_per_category=1,
            door_weight=door_weight,
        )
        similarity_scores = {cat: 1.0 for cat in top_ids}
    else:
        top_ids = vector_store.get_top_per_category(
            door_embedding,
            context_embedding=context_embedding,
            door_weight=door_weight,
        )
        all_scores = vector_store.query_all_categories(
            door_embedding,
            context_embedding=context_embedding,
            top_k_per_category=1,
            door_weight=door_weight,
        )
        similarity_scores = {cat: (pairs[0][1] if pairs else 0.0) for cat, pairs in all_scores.items()}

    retrieved_ids = [top_ids.get(cat) for cat in vector_store.CATEGORIES if top_ids.get(cat)]

    # 4. Fetch metadata from PostgreSQL
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        assets_list = metadata_store.get_assets_by_ids(conn, retrieved_ids)
        retrieved_assets = {a["category"]: a for a in assets_list if a.get("category")}

        # Engine system prompt only (ignore website/project overrides for generation)
        # Include the real door ratio in stored system_prompt_used for traceability.
        system_prompt_used = get_default_system_prompt(door_image_path)

        # Build ordered reference image list (door first, then by category order; exclude "doors")
        ref_categories = [c for c in vector_store.CATEGORIES if c != "doors"]
        image_paths = [door_image_path]
        reference_image_labels: list[tuple[str, str]] = []

        for cat in ref_categories:
            if not top_ids.get(cat):
                continue
            asset = retrieved_assets.get(cat)
            if not asset or not asset.get("image_path"):
                continue
            abs_path = _resolve_asset_image_path(asset["image_path"])
            if abs_path:
                image_paths.append(abs_path)
                label = (asset.get("structured_description") or "").strip() or cat.replace("_", " ")
                reference_image_labels.append((cat, label))

        # 5. Build prompt (with full door analysis and reference image labels when applicable)
        prompt = prompt_builder.build_generation_prompt(
            door_description,
            retrieved_assets,
            context_text,
            lighting_mode=lighting_mode,
            camera_framing=camera_framing,
            system_prompt_override=system_prompt_used,
            door_analysis=door_analysis_dict,
            reference_image_labels=reference_image_labels if reference_image_labels else None,
        )

        # 6. Generate image via engine (env → detect → compose → shadow)
        glass_notes_used = (glass_notes or "").strip() or _glass_notes_from_analysis(door_analysis_dict)
        generated_path = engine_service.run_engine_generation(
            door_path=door_image_path,
            user_prompt=context_text or "",
            glass_notes=glass_notes_used,
        )

        filename = Path(generated_path).name
        generated_image_url = f"/api/generated/{filename}"

        # Store door_analysis as JSON string when dict for DB
        door_analysis_for_db: Optional[str] = None
        if door_analysis_dict is not None:
            if isinstance(door_analysis_dict, dict):
                door_analysis_for_db = json.dumps(door_analysis_dict)
            else:
                door_analysis_for_db = str(door_analysis_dict)

        # 7. Store run
        proj_uuid = uuid_mod.UUID(project_id) if project_id else None
        run_id = metadata_store.insert_run(
            conn,
            door_image_path=door_image_path,
            context_text=context_text or None,
            prompt=prompt,
            generated_path=generated_path,
            retrieved_asset_ids=retrieved_ids,
            similarity_scores=similarity_scores,
            project_id=proj_uuid,
            output_size=resolution,
            selected_references=top_ids,
            door_analysis=door_analysis_for_db,
            system_prompt_used=system_prompt_used,
        )
    finally:
        conn.close()

    return {
        "run_id": str(run_id),
        "generated_path": generated_path,
        "generated_image_url": generated_image_url,
        "prompt": prompt,
        "retrieved_assets": [
            {"id": a["id"], "category": a["category"], "structured_description": a.get("structured_description")}
            for a in assets_list
        ],
        "similarity_scores": similarity_scores,
        "output_size": resolution,
        "references_selected": top_ids,
        "door_analysis": door_analysis_dict,
        "user_prompt": context_text,
        "system_prompt": system_prompt_used,
    }
