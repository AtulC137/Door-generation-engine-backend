"""
PostgreSQL metadata store for assets, projects, and generation runs.
"""
import os
import json
import uuid
from pathlib import Path
from typing import Any, Optional

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost/door_design_studio")


def get_connection():
    """Return a new connection to PostgreSQL."""
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


def ensure_schema(conn) -> None:
    """Create tables if they do not exist."""
    schema_path = os.path.join(
        os.path.dirname(__file__), "db", "schema.sql"
    )
    with open(schema_path, "r") as f:
        sql = f.read()
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


# --- Projects ---


def insert_project(conn, name: str) -> uuid.UUID:
    """Insert a project and return its id."""
    project_id = uuid.uuid4()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO projects (id, name) VALUES (%s, %s)",
            (str(project_id), name),
        )
    conn.commit()
    return project_id


def list_projects(conn) -> list[dict[str, Any]]:
    """List all projects with run count."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT p.id, p.name, p.created_at,
                   (SELECT COUNT(*) FROM runs r WHERE r.project_id = p.id) AS run_count
            FROM projects p
            ORDER BY p.created_at DESC
            """
        )
        rows = cur.fetchall()
    return [dict(r) for r in rows]


def get_project_by_id(conn, project_id: uuid.UUID) -> Optional[dict[str, Any]]:
    """Fetch a single project by id."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM projects WHERE id = %s", (str(project_id),))
        row = cur.fetchone()
    return dict(row) if row else None


def get_project_with_runs(conn, project_id: uuid.UUID) -> Optional[dict[str, Any]]:
    """Fetch project and its runs (for gallery)."""
    project = get_project_by_id(conn, project_id)
    if not project:
        return None
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM runs WHERE project_id = %s ORDER BY created_at DESC",
            (str(project_id),),
        )
        runs = cur.fetchall()
    project["runs"] = [dict(r) for r in runs]
    return project


def update_project(
    conn,
    project_id: uuid.UUID,
    name: Optional[str] = None,
    system_prompt_override: Optional[str] = None,
) -> bool:
    """Update project name and/or system_prompt_override. Pass None to leave unchanged. Returns True if found."""
    updates = []
    params = []
    if name is not None:
        updates.append("name = %s")
        params.append(name)
    if system_prompt_override is not None:
        updates.append("system_prompt_override = %s")
        params.append(system_prompt_override)
    if not updates:
        return get_project_by_id(conn, project_id) is not None
    params.append(str(project_id))
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE projects SET " + ", ".join(updates) + " WHERE id = %s",
            params,
        )
        updated = cur.rowcount
    conn.commit()
    return updated > 0


# --- Assets ---


def insert_asset(
    conn,
    id: str,
    category: str,
    image_path: str,
    structured_description: Optional[str] = None,
    compatibility_tags: Optional[list[str]] = None,
) -> None:
    """Insert or replace an asset row."""
    tags = compatibility_tags or []
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO assets (id, category, structured_description, compatibility_tags, image_path)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                category = EXCLUDED.category,
                structured_description = EXCLUDED.structured_description,
                compatibility_tags = EXCLUDED.compatibility_tags,
                image_path = EXCLUDED.image_path
            """,
            (id, category, structured_description or "", tags, image_path),
        )
    conn.commit()


def get_asset_by_id(conn, asset_id: str) -> Optional[dict[str, Any]]:
    """Fetch a single asset by id."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM assets WHERE id = %s", (asset_id,))
        row = cur.fetchone()
    return dict(row) if row else None


def get_assets_by_ids(conn, asset_ids: list[str]) -> list[dict[str, Any]]:
    """Fetch multiple assets by id; returns list in same order as requested ids where found."""
    if not asset_ids:
        return []
    with conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM assets WHERE id = ANY(%s)",
            (asset_ids,),
        )
        rows = cur.fetchall()
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in asset_ids if i in by_id]


def list_assets(conn, category: Optional[str] = None) -> list[dict[str, Any]]:
    """List all assets, optionally filtered by category."""
    with conn.cursor() as cur:
        if category:
            cur.execute("SELECT * FROM assets WHERE category = %s ORDER BY id", (category,))
        else:
            cur.execute("SELECT * FROM assets ORDER BY category, id")
        rows = cur.fetchall()
    return [dict(r) for r in rows]


# --- Runs ---


def insert_run(
    conn,
    door_image_path: Optional[str] = None,
    context_text: Optional[str] = None,
    prompt: Optional[str] = None,
    generated_path: Optional[str] = None,
    retrieved_asset_ids: Optional[list[str]] = None,
    similarity_scores: Optional[dict[str, Any]] = None,
    project_id: Optional[uuid.UUID] = None,
    output_size: Optional[str] = None,
    selected_references: Optional[dict[str, str]] = None,
    door_analysis: Optional[str] = None,
    system_prompt_used: Optional[str] = None,
) -> uuid.UUID:
    """Insert a run and return its id."""
    run_id = uuid.uuid4()
    ids_json = json.dumps(retrieved_asset_ids or [])
    scores_json = json.dumps(similarity_scores or {})
    refs_json = json.dumps(selected_references or {})
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO runs (id, door_image_path, context_text, prompt, generated_path,
                retrieved_asset_ids, similarity_scores, project_id, output_size, selected_references, door_analysis, system_prompt_used)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s::jsonb, %s, %s)
            """,
            (
                str(run_id),
                door_image_path,
                context_text,
                prompt,
                generated_path,
                ids_json,
                scores_json,
                str(project_id) if project_id is not None else None,
                output_size,
                refs_json,
                door_analysis,
                system_prompt_used,
            ),
        )
    conn.commit()
    return run_id


def update_run_project_id(conn, run_id: uuid.UUID, project_id: Optional[uuid.UUID]) -> bool:
    """Set project_id on a run. Returns True if a row was updated."""
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE runs SET project_id = %s WHERE id = %s",
            (str(project_id) if project_id is not None else None, str(run_id)),
        )
        updated = cur.rowcount
    conn.commit()
    return updated > 0


def get_run_by_id(conn, run_id: uuid.UUID) -> Optional[dict[str, Any]]:
    """Fetch a run by id."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM runs WHERE id = %s", (str(run_id),))
        row = cur.fetchone()
    return dict(row) if row else None


def list_runs(
    conn,
    limit: int = 20,
    offset: int = 0,
    project_id: Optional[uuid.UUID] = None,
) -> list[dict[str, Any]]:
    """List runs for gallery; optionally filter by project_id."""
    with conn.cursor() as cur:
        if project_id is not None:
            cur.execute(
                """
                SELECT * FROM runs WHERE project_id = %s
                ORDER BY created_at DESC LIMIT %s OFFSET %s
                """,
                (str(project_id), limit, offset),
            )
        else:
            cur.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT %s OFFSET %s",
                (limit, offset),
            )
        rows = cur.fetchall()
    return [dict(r) for r in rows]
