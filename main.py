"""
Door Design Studio RAG – FastAPI application.
"""
import json
import os
import tempfile
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Body, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response

# Always load backend/.env (prod-safe; cwd-independent)
load_dotenv(Path(__file__).resolve().parent / ".env")

from backend.vector_store import load_all_indices, query_all_categories
from backend import pipeline, pipeline_v2, vision_service, embedding_service, metadata_store, prompt_builder, door_dim_reader
from backend.engine.run import get_default_system_prompt
from backend.visualizer.router import router as visualizer_router


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _generation_dir() -> Path:
    d = os.getenv("OUTPUTS_DIR", "outputs")
    if not os.path.isabs(d):
        d = str(_project_root() / d)
    return Path(d) / "generation"


def _door_inputs_dir() -> Path:
    d = os.getenv("OUTPUTS_DIR", "outputs")
    if not os.path.isabs(d):
        d = str(_project_root() / d)
    return Path(d) / "door_inputs"


def _assets_base_dir() -> Path:
    d = os.getenv("ASSETS_DIR", "assets")
    if not os.path.isabs(d):
        d = str(_project_root() / d)
    return Path(d)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FAISS indices on startup."""
    load_all_indices()
    yield


app = FastAPI(
    title="Door Design Studio RAG API",
    description="Vision analysis, RAG retrieval, and image generation for door design.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://localhost:5173",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(visualizer_router)


@app.get("/health")
def health():
    """Health check for load balancers and dev."""
    return {"status": "ok"}


@app.get("/api/health")
def api_health():
    """API health check."""
    return {"status": "ok", "service": "door-design-studio-rag"}


@app.get("/api/prompt/default")
def get_default_prompt():
    """Return the default system prompt (for Restore Default in System Prompt Editor)."""
    return {"system_prompt": get_default_system_prompt()}


# Serve generated images
_gen_dir = _generation_dir()
_gen_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/generated", StaticFiles(directory=str(_gen_dir)), name="generated")

# Serve persisted door input images
_door_dir = _door_inputs_dir()
_door_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/door-inputs", StaticFiles(directory=str(_door_dir)), name="door_inputs")


@app.get("/api/assets")
def list_assets_api(category: str | None = Query(None, description="Filter by category e.g. doors, glass_style")):
    """List assets for door catalog and reference selection. Optional ?category=."""
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        assets = metadata_store.list_assets(conn, category=category)
        out = []
        for a in assets:
            row = dict(a)
            image_path = (a.get("image_path") or "").replace("\\", "/")
            if image_path:
                row["image_url"] = f"/api/asset-file/{a['id']}"
            else:
                row["image_url"] = None
            out.append(row)
        return out
    finally:
        conn.close()


@app.get("/api/asset-file/{asset_id}")
def serve_asset_file(asset_id: str):
    """Serve an asset image by id. Resolves image_path from DB relative to project root."""
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        asset = metadata_store.get_asset_by_id(conn, asset_id)
        if not asset or not asset.get("image_path"):
            raise HTTPException(404, "Asset not found")
        image_path = (asset["image_path"] or "").strip().replace("\\", "/")
        if not image_path:
            raise HTTPException(404, "Asset not found")
        base = _project_root().resolve()
        if os.path.isabs(image_path):
            full = Path(image_path).resolve()
        else:
            full = (base / image_path).resolve()
        # Path under base check (Python 3.8 compatible; is_relative_to is 3.9+)
        try:
            full.relative_to(base)
        except ValueError:
            raise HTTPException(403, "Invalid path")
        if not full.is_file():
            raise HTTPException(404, "Asset file not found")
        # Prefer media type from extension so JPEGs etc. display correctly
        suffix = full.suffix.lower()
        media_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        media_type = media_types.get(suffix, "application/octet-stream")
        # Return Response with bytes so we never send 304; 304 can omit CORS headers and break fetch()
        content = full.read_bytes()
        return Response(content=content, media_type=media_type)
    finally:
        conn.close()


@app.post("/api/analyze")
def analyze(door_image: UploadFile = File(..., description="Door draft image file")):
    """
    Analyze door structure only (vision). Returns panel_count, symmetry, glass_presence,
    style_classification, placement_type, description, and summary for UI.
    """
    if not door_image.content_type or not door_image.content_type.startswith("image/"):
        raise HTTPException(400, "door_image must be an image file")
    suffix = Path(door_image.filename or "image.png").suffix or ".png"
    if suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        suffix = ".png"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = door_image.file.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            data = vision_service.analyze_door_image(tmp_path)
            description = data.get("description") or data.get("raw_text") or ""
            summary = vision_service.build_analysis_summary(data)
            panel_count = data.get("panel_count")
            symmetry = data.get("symmetry", "symmetric")
            glass = data.get("glass_presence", False)
            if not summary or summary == "Door analyzed.":
                parts = []
                if panel_count is not None:
                    parts.append(f"{panel_count}-panel")
                parts.append(symmetry)
                parts.append("door")
                if glass:
                    parts.append("with central glass insert")
                summary = " ".join(parts) + "." if parts else description
            return {
                "panel_count": panel_count,
                "symmetry": symmetry,
                "glass_presence": glass,
                "style_classification": data.get("style_classification"),
                "placement_type": data.get("placement_type"),
                "description": description,
                "summary": summary,
                "door_analysis": data,
            }
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/door-dimensions")
def door_dimensions(door_image: UploadFile = File(..., description="Door image with printed dimensions")):
    """Read printed dimension labels from double-door catalog images (LLM). Single doors return is_double=false."""
    if not door_image.content_type or not door_image.content_type.startswith("image/"):
        raise HTTPException(400, "door_image must be an image file")
    suffix = Path(door_image.filename or "image.png").suffix or ".png"
    if suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        suffix = ".png"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = door_image.file.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            dims = door_dim_reader.read_double_door_dimensions(tmp_path)
            summary = ""
            if dims.get("is_double"):
                unit = dims.get("unit") or "mm"
                summary = (
                    f"Double door — left {dims.get('left_leaf_width')}{unit}, "
                    f"right {dims.get('right_leaf_width')}{unit} "
                    f"(ratio {dims.get('leaf_ratio')})."
                )
            return {"labeled_dims": dims, "summary": summary}
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        raise HTTPException(500, str(e))


SUGGESTIONS_TOP_K = 5


@app.post("/api/suggestions")
def suggestions(
    door_image: UploadFile = File(..., description="Door draft image file"),
    context: str = Form(""),
):
    """
    Return top-K suggested assets per category for the given door and optional context.
    """
    if not door_image.content_type or not door_image.content_type.startswith("image/"):
        raise HTTPException(400, "door_image must be an image file")
    suffix = Path(door_image.filename or "image.png").suffix or ".png"
    if suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        suffix = ".png"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = door_image.file.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            door_data = vision_service.analyze_door_image(tmp_path)
            door_description = door_data.get("raw_text") or door_data.get("description") or ""
            door_embedding = embedding_service.embed_text(door_description)
            context_embedding = None
            if context and context.strip():
                context_embedding = embedding_service.embed_text(context.strip())
            load_all_indices()
            all_results = query_all_categories(
                door_embedding,
                context_embedding=context_embedding,
                top_k_per_category=SUGGESTIONS_TOP_K,
                door_weight=0.6,
            )
            all_ids = []
            for pairs in all_results.values():
                for aid, _ in pairs:
                    if aid and aid not in all_ids:
                        all_ids.append(aid)
            conn = metadata_store.get_connection()
            try:
                metadata_store.ensure_schema(conn)
                assets_list = metadata_store.get_assets_by_ids(conn, all_ids)
                by_id = {a["id"]: a for a in assets_list}
                out = {}
                for cat, pairs in all_results.items():
                    out[cat] = [
                        {
                            "id": aid,
                            "structured_description": by_id.get(aid, {}).get("structured_description"),
                            "score": round(score, 4),
                            "image_path": by_id.get(aid, {}).get("image_path"),
                        }
                        for aid, score in pairs
                    ]
                return out
            finally:
                conn.close()
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/projects")
def list_projects():
    """List all projects with run count."""
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        projects = metadata_store.list_projects(conn)
        return [
            {"id": str(p["id"]), "name": p["name"], "created_at": p["created_at"], "run_count": p.get("run_count", 0)}
            for p in projects
        ]
    finally:
        conn.close()


@app.post("/api/projects")
def create_project(body: dict = Body(..., embed=True)):
    """Create a new project. Body: { \"name\": \"Project name\" }."""
    name = body.get("name") or ""
    if not name.strip():
        raise HTTPException(400, "name is required")
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        project_id = metadata_store.insert_project(conn, name.strip())
        return {"id": str(project_id), "name": name.strip()}
    finally:
        conn.close()


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    """Get project with its runs (gallery). Includes system_prompt_override."""
    try:
        proj_uuid = uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(400, "Invalid project id")
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        project = metadata_store.get_project_with_runs(conn, proj_uuid)
        if not project:
            raise HTTPException(404, "Project not found")
        runs = project.pop("runs", [])
        for r in runs:
            r["id"] = str(r["id"])
            if r.get("generated_path"):
                r["generated_image_url"] = "/api/generated/" + Path(r["generated_path"]).name
            if r.get("door_image_path"):
                r["door_image_url"] = "/api/door-inputs/" + Path(r["door_image_path"]).name
            r["output_size"] = r.get("output_size")
            r["references_selected"] = r.get("selected_references") or {}
            r["context"] = r.get("context_text")
            r["door_analysis"] = r.get("door_analysis")
            r["user_prompt"] = r.get("context_text")
            r["system_prompt"] = r.get("system_prompt_used")
        return {
            "id": str(project["id"]),
            "name": project["name"],
            "created_at": project["created_at"],
            "system_prompt_override": project.get("system_prompt_override"),
            "runs": runs,
        }
    finally:
        conn.close()


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, body: dict = Body(..., embed=True)):
    """Update project. Body: { \"name\": \"...\", \"system_prompt_override\": \"...\" or null }."""
    try:
        proj_uuid = uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(400, "Invalid project id")
    name = body.get("name") if "name" in body else None
    system_prompt_override = body.get("system_prompt_override") if "system_prompt_override" in body else None
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        updated = metadata_store.update_project(conn, proj_uuid, name=name, system_prompt_override=system_prompt_override)
        if not updated:
            raise HTTPException(404, "Project not found")
        project = metadata_store.get_project_by_id(conn, proj_uuid)
        return {
            "id": str(project["id"]),
            "name": project["name"],
            "system_prompt_override": project.get("system_prompt_override"),
        }
    finally:
        conn.close()


@app.get("/api/runs")
def list_runs(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    project_id: str | None = Query(None),
):
    """List runs for home gallery. Optional ?project_id= to filter by project."""
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        proj_uuid = None
        if project_id:
            try:
                proj_uuid = uuid.UUID(project_id)
            except ValueError:
                raise HTTPException(400, "Invalid project_id")
        runs = metadata_store.list_runs(conn, limit=limit, offset=offset, project_id=proj_uuid)
        for r in runs:
            r["id"] = str(r["id"])
            if r.get("project_id"):
                r["project_id"] = str(r["project_id"])
            if r.get("generated_path"):
                r["generated_image_url"] = "/api/generated/" + Path(r["generated_path"]).name
            if r.get("door_image_path"):
                r["door_image_url"] = "/api/door-inputs/" + Path(r["door_image_path"]).name
            r["output_size"] = r.get("output_size")
            r["references_selected"] = r.get("selected_references") or {}
            r["context"] = r.get("context_text")
            r["door_analysis"] = r.get("door_analysis")
            r["user_prompt"] = r.get("context_text")
            r["system_prompt"] = r.get("system_prompt_used")
        return runs
    finally:
        conn.close()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    """Get a single run by id. Enriched with door_image_url, output_size, references_selected, etc."""
    try:
        run_uuid = uuid.UUID(run_id)
    except ValueError:
        raise HTTPException(400, "Invalid run id")
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        run = metadata_store.get_run_by_id(conn, run_uuid)
        if not run:
            raise HTTPException(404, "Run not found")
        run["id"] = str(run["id"])
        if run.get("project_id"):
            run["project_id"] = str(run["project_id"])
        if run.get("generated_path"):
            run["generated_image_url"] = "/api/generated/" + Path(run["generated_path"]).name
        if run.get("door_image_path"):
            run["door_image_url"] = "/api/door-inputs/" + Path(run["door_image_path"]).name
        run["output_size"] = run.get("output_size")
        run["references_selected"] = run.get("selected_references") or {}
        run["context"] = run.get("context_text")
        run["door_analysis"] = run.get("door_analysis")
        run["user_prompt"] = run.get("context_text")
        run["system_prompt"] = run.get("system_prompt_used")
        return run
    finally:
        conn.close()


@app.patch("/api/runs/{run_id}")
def update_run(run_id: str, body: dict = Body(..., embed=True)):
    """Associate a run with a project. Body: { \"project_id\": \"uuid\" } or null."""
    try:
        run_uuid = uuid.UUID(run_id)
    except ValueError:
        raise HTTPException(400, "Invalid run id")
    project_id = body.get("project_id")
    proj_uuid = None
    if project_id is not None:
        try:
            proj_uuid = uuid.UUID(project_id)
        except (ValueError, TypeError):
            raise HTTPException(400, "Invalid project_id")
    conn = metadata_store.get_connection()
    try:
        metadata_store.ensure_schema(conn)
        updated = metadata_store.update_run_project_id(conn, run_uuid, proj_uuid)
        if not updated:
            raise HTTPException(404, "Run not found")
        return {"run_id": run_id, "project_id": str(proj_uuid) if proj_uuid else None}
    finally:
        conn.close()


@app.post("/api/design")
def design(
    door_image: UploadFile = File(..., description="Door draft image file"),
    context: str = Form(""),
    glass_notes: str = Form(""),
    resolution: str = Form("1024x1024"),
    project_id: str = Form(""),
    selected_assets: str = Form(""),
    lighting_mode: str = Form(""),
    camera_framing: str = Form(""),
    door_analysis: str = Form(""),
):
    """
    Run the design pipeline: vision analysis → RAG retrieval → prompt build → image generation.
    Door image is persisted under outputs/door_inputs/ for result page display.
    Optional: project_id, selected_assets (JSON), lighting_mode, camera_framing, door_analysis (JSON), glass_notes.
    Returns generated_image_url, prompt, retrieved_assets, run_id, output_size, references_selected, door_analysis, user_prompt, system_prompt.
    """
    if not door_image.content_type or not door_image.content_type.startswith("image/"):
        raise HTTPException(400, "door_image must be an image file")
    suffix = Path(door_image.filename or "image.png").suffix or ".png"
    if suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        suffix = ".png"
    overrides = None
    if selected_assets and selected_assets.strip():
        try:
            overrides = json.loads(selected_assets)
            if not isinstance(overrides, dict):
                overrides = None
        except json.JSONDecodeError:
            overrides = None
    door_analysis_override = None
    if door_analysis and door_analysis.strip():
        try:
            parsed = json.loads(door_analysis)
            if isinstance(parsed, dict):
                door_analysis_override = parsed
        except json.JSONDecodeError:
            pass
    door_dir = _door_inputs_dir()
    door_dir.mkdir(parents=True, exist_ok=True)
    persistent_name = f"{uuid.uuid4().hex}{suffix}"
    persistent_path = door_dir / persistent_name
    try:
        content = door_image.file.read()
        persistent_path.write_bytes(content)
        result = pipeline.run_design_pipeline(
            door_image_path=str(persistent_path),
            context_text=context,
            glass_notes=glass_notes.strip() or None,
            resolution=resolution,
            selected_assets=overrides,
            project_id=project_id.strip() or None,
            lighting_mode=lighting_mode.strip() or None,
            camera_framing=camera_framing.strip() or None,
            door_analysis_override=door_analysis_override,
        )
        result["door_image_url"] = f"/api/door-inputs/{persistent_name}"
        return result
    except Exception as e:
        try:
            if persistent_path.exists():
                persistent_path.unlink()
        except Exception:
            pass
        raise HTTPException(500, str(e))


@app.post("/api/design-v2")
def design_v2(
    door_image: UploadFile = File(..., description="Door draft image file"),
    context: str = Form(""),
    glass_notes: str = Form(""),
    resolution: str = Form("1024x1024"),
    project_id: str = Form(""),
    lighting_mode: str = Form(""),
    camera_framing: str = Form(""),
    door_analysis: str = Form(""),
    soft_prompt_variant: str = Form("original"),
):
    """
    Soft design pipeline: vision analysis → soft prompt (door metadata + ref) → images.edit.
    Does not use RAG or engine compose. Parallel to /api/design for A/B testing.
    soft_prompt_variant: original (default) | archviz (11 Labs style test). Switch back = original.
    """
    if not door_image.content_type or not door_image.content_type.startswith("image/"):
        raise HTTPException(400, "door_image must be an image file")
    suffix = Path(door_image.filename or "image.png").suffix or ".png"
    if suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        suffix = ".png"
    door_analysis_override = None
    if door_analysis and door_analysis.strip():
        try:
            parsed = json.loads(door_analysis)
            if isinstance(parsed, dict):
                door_analysis_override = parsed
        except json.JSONDecodeError:
            pass
    door_dir = _door_inputs_dir()
    door_dir.mkdir(parents=True, exist_ok=True)
    persistent_name = f"{uuid.uuid4().hex}{suffix}"
    persistent_path = door_dir / persistent_name
    try:
        content = door_image.file.read()
        persistent_path.write_bytes(content)
        result = pipeline_v2.run_soft_design_pipeline(
            door_image_path=str(persistent_path),
            context_text=context,
            glass_notes=glass_notes.strip() or None,
            resolution=resolution,
            project_id=project_id.strip() or None,
            lighting_mode=lighting_mode.strip() or None,
            camera_framing=camera_framing.strip() or None,
            door_analysis_override=door_analysis_override,
            soft_prompt_variant=soft_prompt_variant.strip() or "original",
        )
        result["door_image_url"] = f"/api/door-inputs/{persistent_name}"
        return result
    except Exception as e:
        try:
            if persistent_path.exists():
                persistent_path.unlink()
        except Exception:
            pass
        raise HTTPException(500, str(e))
