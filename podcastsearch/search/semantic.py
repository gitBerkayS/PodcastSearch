"""Embedding search over the passages stored in the BM25 index.

Build the BM25 index first: the semantic index embeds the same chunks in the same order, so BM25, semantic and
hybrid results all refer to the same ``chunk_id`` values.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import NamedTuple

from podcastsearch.io import ROOT, atomic_write_text
from podcastsearch.search.bm25 import BlankQueryError, load_bm25_index

# Hugging Face downloads stay inside the project instead of ~/.cache.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
INDEX_VERSION = 1

_models: dict[str, object] = {}
_indexes: dict[Path, tuple[float, dict, object]] = {}


class SemanticIndexNotFoundError(Exception):
    def __init__(self, path: Path):
        self.path = path
        super().__init__("No semantic index found. Build it after the BM25 index.")


class SemanticBuildReport(NamedTuple):
    chunk_count: int
    model: str
    index_path: Path


def default_semantic_dir() -> Path:
    return ROOT / "data" / "semantic"


def semantic_index_path(model_name: str = DEFAULT_MODEL, directory: Path | None = None) -> Path:
    directory = default_semantic_dir() if directory is None else Path(directory)
    return directory / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', model_name)}.json"


def load_model(model_name: str = DEFAULT_MODEL):
    """Load once per process. Uses Apple GPU (MPS) or CUDA when available."""
    if model_name not in _models:
        import torch
        from sentence_transformers import SentenceTransformer

        if torch.cuda.is_available():
            device, kwargs = "cuda", {"torch_dtype": torch.float16}
        elif torch.backends.mps.is_available():
            device, kwargs = "mps", {"torch_dtype": torch.float16}
        else:
            device, kwargs = "cpu", {}
        if "embeddinggemma" in model_name.lower():
            kwargs = {"torch_dtype": torch.float32}  # fp16 degrades this model's vectors
        _models[model_name] = SentenceTransformer(model_name, device=device, model_kwargs=kwargs)
    return _models[model_name]


def build_semantic_index(
    model_name: str = DEFAULT_MODEL,
    *,
    bm25_index_path: Path | None = None,
    index_path: Path | None = None,
    batch_size: int = 16,
    show_progress: bool = True,
) -> SemanticBuildReport:
    """Embed every chunk in the BM25 index and save vectors next to their chunk records."""
    import numpy as np

    chunks = load_bm25_index(bm25_index_path)["chunks"]
    path = semantic_index_path(model_name) if index_path is None else Path(index_path)
    model = load_model(model_name)
    texts = [chunk["text"] for chunk in chunks]
    if hasattr(model, "encode_document"):
        vectors = model.encode_document(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress
        )
    else:
        vectors = model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress
        )
    vectors = np.asarray(vectors, dtype=np.float32)

    vectors_path = path.with_suffix(".npy")
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = vectors_path.with_name(f".{vectors_path.stem}.{os.getpid()}.tmp.npy")
    np.save(temporary, vectors)
    temporary.replace(vectors_path)
    payload = {
        "version": INDEX_VERSION,
        "model": model_name,
        "dim": int(vectors.shape[1]),
        "vectors_file": vectors_path.name,
        "chunks": chunks,
    }
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False) + "\n")
    _indexes.pop(path, None)
    return SemanticBuildReport(len(chunks), model_name, path)


def _load_index(path: Path):
    import numpy as np

    if not path.is_file():
        raise SemanticIndexNotFoundError(path)
    mtime = path.stat().st_mtime
    cached = _indexes.get(path)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    payload = json.loads(path.read_text(encoding="utf-8"))
    vectors = np.load(path.with_name(payload["vectors_file"]))
    if len(vectors) != len(payload["chunks"]):
        raise SemanticIndexNotFoundError(path)
    _indexes[path] = (mtime, payload, vectors)
    return payload, vectors


def search_semantic(
    query: str,
    limit: int = 10,
    *,
    model_name: str = DEFAULT_MODEL,
    index_path: Path | None = None,
) -> list[dict]:
    """Rank all passages by cosine similarity to the query. Same hit fields as ``search_bm25``."""
    import numpy as np

    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if not query.strip():
        raise BlankQueryError()

    path = semantic_index_path(model_name) if index_path is None else Path(index_path)
    payload, vectors = _load_index(path)
    model = load_model(payload["model"])
    if hasattr(model, "encode_query"):
        query_vector = model.encode_query([query], normalize_embeddings=True)
    else:
        query_vector = model.encode([query], normalize_embeddings=True)
    scores = vectors @ np.asarray(query_vector, dtype=np.float32)[0]
    order = np.argsort(-scores, kind="stable")[:limit]
    chunks = payload["chunks"]
    return [_hit(chunks[int(i)], float(scores[int(i)])) for i in order]


def _hit(chunk: dict, score: float) -> dict:
    hit = {
        "score": score,
        "text": chunk["text"],
        "chunk_id": chunk["chunk_id"],
        "episode_id": chunk["episode_id"],
        "start_sec": chunk["start_sec"],
        "end_sec": chunk["end_sec"],
    }
    if chunk.get("episode_title"):
        hit["episode_title"] = chunk["episode_title"]
    if chunk.get("podcast_title"):
        hit["podcast_title"] = chunk["podcast_title"]
    return hit
