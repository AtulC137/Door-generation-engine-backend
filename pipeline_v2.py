"""
Soft design pipeline v2: door ref + pixel metadata + strict prompt → images.edit.
No vision AI. Parallel to pipeline.run_design_pipeline.
"""
import uuid as uuid_mod
from pathlib import Path
from typing import Any, Optional

from backend import metadata_store, prompt_builder, image_generator, door_pixels, door_dim_reader
from backend.engine.run import door_aspect


def run_soft_design_pipeline(
    door_image_path: str,
    context_text: str = "",
    glass_notes: Optional[str] = None,
    resolution: str = "1024x1024",
    project_id: Optional[str] = None,
    lighting_mode: Optional[str] = None,
    camera_framing: Optional[str] = None,
    door_analysis_override: Optional[dict[str, Any]] = None,
    soft_prompt_variant: str = "original",
) -> dict[str, Any]:
    """
    Soft fidelity generation: door ref + pixel colors/leaf split + user scene → gpt-image edit.
    door_analysis_override is ignored (kept for API compat).
    soft_prompt_variant: original (default) | archviz (A/B test). Easy switch back = original.
    """
    _ = door_analysis_override  # soft path does not use vision analysis

    variant = (soft_prompt_variant or "original").strip().lower()
    if variant not in prompt_builder.SOFT_PROMPT_VARIANTS:
        variant = "original"

    allow_recolor = prompt_builder.detect_door_color_change_request(context_text)
    system_prompt_used = prompt_builder.get_soft_system_prompt(
        allow_recolor=allow_recolor,
        variant=variant,
    )

    door_w, door_h, door_ratio, _aspect_text = door_aspect(door_image_path)
    output_size = prompt_builder.resolve_soft_output_size(door_w, door_h)
    pixel_meta = door_pixels.extract_door_pixel_metadata(door_image_path)
    labeled_dims = door_dim_reader.read_double_door_dimensions(door_image_path)

    prompt = prompt_builder.build_soft_generation_prompt(
        context_text=context_text,
        lighting_mode=lighting_mode,
        camera_framing=camera_framing,
        glass_notes=glass_notes,
        door_width=door_w,
        door_height=door_h,
        door_ratio=door_ratio,
        door_colors=pixel_meta.get("colors"),
        leaf_split=pixel_meta.get("leaf_split"),
        labeled_dims=labeled_dims,
        allow_recolor=allow_recolor,
        soft_prompt_variant=variant,
    )

    generated_path = image_generator.generate_and_save_with_images(
        image_paths=[door_image_path],
        prompt=prompt,
        size=output_size,
        quality="high",
        input_fidelity="high",
    )

    filename = Path(generated_path).name
    generated_image_url = f"/api/generated/{filename}"

    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        proj_uuid = uuid_mod.UUID(project_id) if project_id else None
        run_id = metadata_store.insert_run(
            conn,
            door_image_path=door_image_path,
            context_text=context_text or None,
            prompt=prompt,
            generated_path=generated_path,
            retrieved_asset_ids=[],
            similarity_scores={},
            project_id=proj_uuid,
            output_size=output_size,
            selected_references={},
            door_analysis=None,
            system_prompt_used=system_prompt_used,
        )
    finally:
        conn.close()

    return {
        "run_id": str(run_id),
        "generated_path": generated_path,
        "generated_image_url": generated_image_url,
        "prompt": prompt,
        "retrieved_assets": [],
        "similarity_scores": {},
        "output_size": output_size,
        "door_aspect": {"width": door_w, "height": door_h, "ratio": door_ratio},
        "door_pixels": pixel_meta,
        "door_labeled_dims": labeled_dims,
        "references_selected": {},
        "door_analysis": None,
        "user_prompt": context_text,
        "system_prompt": system_prompt_used,
        "soft_prompt_variant": variant,
        "pipeline": "soft_v2",
    }
