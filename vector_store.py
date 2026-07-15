"""
FAISS vector store: per-category indices for handles, glass, textures, frame_styles.
"""
import os
import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# Categories used in the asset library (match references folder structure)
CATEGORIES = [
    "glass_style",
    "handle",
    "handle_colors",
    "hardware",
    "stone",
    "wood_texture",
    "doors",
]
DEFAULT_FAISS_DIR = "outputs/retrieval/faiss"
DEFAULT_TOP_K = 5

# In-memory: index per category, id list per category (same order as index)
_indices: dict[str, faiss.IndexFlatIP] = {}
_id_lists: dict[str, list[str]] = {}
_dim: Optional[int] = None


def _faiss_dir() -> Path:
    d = os.getenv("FAISS_INDICES_DIR", DEFAULT_FAISS_DIR)
    if not os.path.isabs(d):
        base = Path(__file__).resolve().parent.parent
        d = str(base / d)
    return Path(d)


def _index_path(category: str) -> Path:
    return _faiss_dir() / f"{category}.faiss"


def _ids_path(category: str) -> Path:
    return _faiss_dir() / f"{category}_ids.json"


def get_embedding_dim() -> int:
    """Return embedding dimension (from first index or env)."""
    global _dim
    if _dim is not None:
        return _dim
    dim = os.getenv("EMBEDDING_DIM", "3072")  # text-embedding-3-large
    _dim = int(dim)
    return _dim


def build_index(category: str, ids: list[str], embeddings: list[list[float]]) -> None:
    """Build FAISS index for one category and save to disk. L2-normalize for cosine via IP."""
    if not ids or len(ids) != len(embeddings):
        raise ValueError("ids and embeddings must be same length and non-empty")
    dim = len(embeddings[0])
    for e in embeddings:
        if len(e) != dim:
            raise ValueError("all embeddings must have same dimension")
    vectors = np.array(embeddings, dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    _faiss_dir().mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_index_path(category)))
    with open(_ids_path(category), "w") as f:
        json.dump(ids, f)
    # Update in-memory
    _indices[category] = index
    _id_lists[category] = ids
    global _dim
    _dim = dim


def load_index(category: str) -> bool:
    """Load one category index from disk. Returns True if loaded."""
    ip = _index_path(category)
    ids_p = _ids_path(category)
    if not ip.exists() or not ids_p.exists():
        return False
    _indices[category] = faiss.read_index(str(ip))
    with open(ids_p) as f:
        _id_lists[category] = json.load(f)
    global _dim
    _dim = _indices[category].d
    return True


def load_all_indices() -> None:
    """Load all category indices that exist on disk."""
    for cat in CATEGORIES:
        load_index(cat)


def query(
    category: str,
    query_embedding: list[float],
    top_k: int = DEFAULT_TOP_K,
    door_weight: float = 0.6,
    context_embedding: Optional[list[float]] = None,
) -> list[tuple[str, float]]:
    """
    Query one category. If context_embedding is provided, combine scores:
    score = door_weight * door_sim + (1 - door_weight) * context_sim.
    Returns list of (asset_id, score) sorted by score descending.
    """
    if category not in _indices or category not in _id_lists:
        load_index(category)
    if category not in _indices:
        return []
    index = _indices[category]
    ids = _id_lists[category]
    dim = get_embedding_dim()
    q = np.array([query_embedding], dtype=np.float32)
    if len(query_embedding) != dim:
        raise ValueError(f"query embedding dimension {len(query_embedding)} != index dim {dim}")
    faiss.normalize_L2(q)
    k = min(top_k, index.ntotal)
    if k <= 0:
        return []
    if context_embedding is not None:
        q_ctx = np.array([context_embedding], dtype=np.float32)
        faiss.normalize_L2(q_ctx)
        scores_door, indices_door = index.search(q, k)
        scores_ctx, indices_ctx = index.search(q_ctx, k)
        # Combine: for each candidate id get door and context score then weight
        combined = {}
        for i, idx in enumerate(indices_door[0]):
            if idx >= 0:
                aid = ids[idx]
                sd = float(scores_door[0][i])
                sc = 0.0
                for j, ix in enumerate(indices_ctx[0]):
                    if ix >= 0 and ids[ix] == aid:
                        sc = float(scores_ctx[0][j])
                        break
                combined[aid] = door_weight * sd + (1 - door_weight) * sc
        for i, idx in enumerate(indices_ctx[0]):
            if idx >= 0:
                aid = ids[idx]
                if aid not in combined:
                    sc = float(scores_ctx[0][i])
                    sd = 0.0
                    for j, ix in enumerate(indices_door[0]):
                        if ix >= 0 and ids[ix] == aid:
                            sd = float(scores_door[0][j])
                            break
                    combined[aid] = door_weight * sd + (1 - door_weight) * sc
        sorted_ids = sorted(combined.keys(), key=lambda x: -combined[x])[:top_k]
        return [(aid, combined[aid]) for aid in sorted_ids]
    scores, indices = index.search(q, k)
    out = []
    for i, idx in enumerate(indices[0]):
        if idx >= 0:
            out.append((ids[idx], float(scores[0][i])))
    return out


def query_all_categories(
    door_embedding: list[float],
    context_embedding: Optional[list[float]] = None,
    top_k_per_category: int = DEFAULT_TOP_K,
    door_weight: float = 0.6,
) -> dict[str, list[tuple[str, float]]]:
    """Query each category and return { category: [(id, score), ...] }."""
    result = {}
    for cat in CATEGORIES:
        result[cat] = query(cat, door_embedding, top_k=top_k_per_category, door_weight=door_weight, context_embedding=context_embedding)
    return result


def get_top_per_category(
    door_embedding: list[float],
    context_embedding: Optional[list[float]] = None,
    door_weight: float = 0.6,
) -> dict[str, str]:
    """Return one top asset id per category: { category: asset_id }."""
    all_results = query_all_categories(
        door_embedding, context_embedding, top_k_per_category=1, door_weight=door_weight
    )
    return {cat: (pairs[0][0] if pairs else "") for cat, pairs in all_results.items()}
