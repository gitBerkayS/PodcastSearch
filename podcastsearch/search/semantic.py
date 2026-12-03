"""Cosine search over the BM25 passages, in the same order and with the same chunk ids."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple

from podcastsearch.io import ROOT, atomic_write_text
from podcastsearch.search.bm25 import BlankQueryError, ChunkCorpusError, _hit, load_bm25_index


DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# Hub commit of the default model. Download uses this snapshot, not whatever main is today.
DEFAULT_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INDEX_VERSION = 1

_CHUNK_FIELDS = ("chunk_id", "episode_id", "text", "start_sec", "end_sec")

_models: dict[str, object] = {}
_indexes: dict[Path, tuple[float, dict, object]] = {}
_publish_seq = 0


class SemanticIndexNotFoundError(Exception):
    """No saved semantic index at the requested path."""

    def __init__(self, path: Path):
        self.path = path
        super().__init__("No semantic index found. Build it after the BM25 index.")


class SemanticIndexUnreadableError(Exception):
    """Index file exists but is not a usable semantic index."""

    def __init__(self, path: Path, reason: str = ""):
        self.path = path
        self.reason = reason
        super().__init__("The semantic index could not be read. Rebuild the index.")


class SemanticBuildReport(NamedTuple):
    chunk_count: int
    model: str
    index_path: Path


def default_semantic_dir() -> Path:
    return ROOT / "data" / "semantic"


def semantic_index_path(model_name: str = DEFAULT_MODEL, directory: Path | None = None) -> Path:
    directory = default_semantic_dir() if directory is None else Path(directory)
    return directory / f"{_model_slug(model_name)}.json"


def model_dir(model_name: str = DEFAULT_MODEL) -> Path:
    """Local weights directory. Search never downloads into this folder."""
    return ROOT / "models" / _model_slug(model_name)


class EmbeddingModelNotFoundError(Exception):
    """The embedding weights are not in ``models/``."""

    def __init__(self, path: Path, model_name: str):
        self.path = path
        self.model_name = model_name
        super().__init__(
            f"No embedding model at {path}. Download it, then search stays offline:\n"
            "python search_podcasts.py --download-model"
        )


def download_model(
    model_name: str = DEFAULT_MODEL,
    dest: Path | None = None,
    revision: str | None = None,
) -> Path:
    """Copy one embedding model into ``models/``. The default model is one Hub commit."""
    if revision is None and model_name == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    directory = model_dir(model_name) if dest is None else Path(dest)
    directory.mkdir(parents=True, exist_ok=True)
    _prepare_hub_env()
    held = {key: os.environ.pop(key, None) for key in _OFFLINE_ENV}
    try:
        _snapshot_download(model_name, directory, revision)
    except ImportError as exc:
        raise ImportError(
            "Semantic search needs torch and sentence-transformers. Install requirements.txt."
        ) from exc
    finally:
        for key, value in held.items():
            if value is not None:
                os.environ[key] = value
    if not _model_files_ready(directory):
        raise EmbeddingModelNotFoundError(directory, model_name)
    return directory


def load_model(model_name: str = DEFAULT_MODEL):
    """Load once per process from ``models/``. CUDA, then Apple MPS, else CPU float32."""
    if model_name not in _models:
        torch = _import_torch()
        directory = _resolve_model_dir(model_name)
        if not _model_files_ready(directory):
            raise EmbeddingModelNotFoundError(directory, model_name)
        # A local folder is enough. Block hub lookups so a search works with no network.
        for key in _OFFLINE_ENV:
            os.environ[key] = "1"
        device, model_kwargs = _select_device(torch, model_name)
        _models[model_name] = _construct_model(directory, device, model_kwargs)
    return _models[model_name]


def build_semantic_index(
    model_name: str = DEFAULT_MODEL,
    *,
    bm25_index_path: Path | None = None,
    index_path: Path | None = None,
    batch_size: int = 16,
    show_progress: bool = True,
) -> SemanticBuildReport:
    """Embed the BM25 passages. A failed save leaves the previous semantic index in place."""
    import numpy as np

    chunks = load_bm25_index(bm25_index_path)["chunks"]
    path = semantic_index_path(model_name) if index_path is None else Path(index_path)
    model = load_model(model_name)
    batch_size = _encode_batch_size(batch_size)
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
    _publish_index(path, model_name, chunks, vectors)
    return SemanticBuildReport(len(chunks), model_name, path)


def load_semantic_index(index_path: Path | None = None) -> dict:
    """Load a saved embedding index, or raise if it is missing or unusable."""
    path = semantic_index_path() if index_path is None else Path(index_path)
    payload, _vectors = _load_index(path)
    return payload


def search_semantic(
    query: str,
    limit: int = 10,
    *,
    model_name: str = DEFAULT_MODEL,
    index_path: Path | None = None,
) -> list[dict]:
    """Top passages by cosine similarity. Ties break on ``chunk_id``.

    Low scores are still returned. BM25 drops passages that share no query term.
    """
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
    score_list = scores.tolist()
    chunks = payload["chunks"]
    order = sorted(range(len(chunks)), key=lambda index: (-score_list[index], chunks[index]["chunk_id"]))
    return [_hit(chunks[index], float(score_list[index])) for index in order[:limit]]


def _publish_index(path: Path, model_name: str, chunks: list[dict], vectors) -> None:
    """Point the json at a new vectors file only after that file reloads cleanly."""
    import numpy as np

    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] < 1:
        raise ChunkCorpusError("semantic vectors do not match the BM25 passages")
    if not np.isfinite(vectors).all():
        raise ChunkCorpusError("semantic vectors are not finite")

    previous = _existing_vectors_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = _new_vectors_path(path)
    try:
        np.save(blob, vectors)
        loaded = np.load(blob)
        if loaded.shape != vectors.shape or not np.isfinite(loaded).all():
            raise ChunkCorpusError("could not serialize the semantic index")
        payload = {
            "chunks": chunks,
            "dim": int(vectors.shape[1]),
            "model": model_name,
            "vectors_file": blob.name,
            "version": INDEX_VERSION,
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        json.loads(text)
        atomic_write_text(path, text)
    except Exception:
        blob.unlink(missing_ok=True)
        raise
    if previous is not None and previous != blob and previous.is_file():
        try:
            previous.unlink()
        except OSError:
            pass  # new index is already in place
    _indexes.pop(path, None)


def _new_vectors_path(path: Path) -> Path:
    """A new file each save. Reusing the pid would overwrite the live vectors."""
    global _publish_seq
    _publish_seq += 1
    return path.with_name(f"{path.stem}.{os.getpid()}.{_publish_seq}.npy")


def _existing_vectors_path(path: Path) -> Path | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    name = payload.get("vectors_file") if isinstance(payload, dict) else None
    if not isinstance(name, str) or Path(name).name != name:
        return None
    return path.with_name(name)


def _load_index(path: Path):
    import numpy as np

    if not path.is_file():
        raise SemanticIndexNotFoundError(path)
    mtime = path.stat().st_mtime
    cached = _indexes.get(path)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SemanticIndexUnreadableError(path, "could not read the index file") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SemanticIndexUnreadableError(path, "index is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise SemanticIndexUnreadableError(path, "index root must be an object")
    name = payload.get("vectors_file")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise SemanticIndexUnreadableError(path, "vectors file name is invalid")
    try:
        vectors = np.load(path.with_name(name))
    except (OSError, ValueError) as exc:
        raise SemanticIndexUnreadableError(path, "could not read the vectors") from exc
    validated = _validate_index(payload, path, vectors)
    _indexes[path] = (mtime, validated, vectors)
    return validated, vectors


def _validate_index(payload: dict, path: Path, vectors) -> dict:
    import numpy as np

    if payload.get("version") != INDEX_VERSION:
        raise SemanticIndexUnreadableError(path, "unsupported index version")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise SemanticIndexUnreadableError(path, "model name is invalid")
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise SemanticIndexUnreadableError(path, "index has no passages")
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or len(vectors) != len(chunks):
        raise SemanticIndexUnreadableError(path, "vectors do not match passages")
    if not np.isfinite(vectors).all():
        raise SemanticIndexUnreadableError(path, "vectors are invalid")
    if payload.get("dim") != int(vectors.shape[1]):
        raise SemanticIndexUnreadableError(path, "vector width does not match")

    seen: set[str] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise SemanticIndexUnreadableError(path, "a passage is not an object")
        for field in _CHUNK_FIELDS:
            if field not in chunk:
                raise SemanticIndexUnreadableError(path, f"a passage is missing {field}")
        chunk_id = chunk["chunk_id"]
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen:
            raise SemanticIndexUnreadableError(path, "a passage chunk_id is invalid")
        if not isinstance(chunk["episode_id"], str) or not chunk["episode_id"]:
            raise SemanticIndexUnreadableError(path, "a passage episode_id is invalid")
        if not isinstance(chunk["text"], str):
            raise SemanticIndexUnreadableError(path, "a passage text is invalid")
        if not _is_finite(chunk["start_sec"]) or not _is_finite(chunk["end_sec"]):
            raise SemanticIndexUnreadableError(path, "a passage timestamp is invalid")
        seen.add(chunk_id)
    return payload


def _is_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _model_slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", model_name)


def _resolve_model_dir(model_name: str) -> Path:
    candidate = Path(model_name)
    if candidate.is_dir():
        return candidate
    return model_dir(model_name)


def _model_files_ready(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    if (path / "pytorch_model.bin").is_file():
        return True
    return any(path.glob("*.safetensors"))


_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _prepare_hub_env() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _import_torch():
    # Windows CPU wheels of torch and numpy each ship libiomp5md.dll.
    if sys.platform == "win32":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    threads = str(os.cpu_count() or 1)
    os.environ.setdefault("OMP_NUM_THREADS", threads)
    os.environ.setdefault("MKL_NUM_THREADS", threads)
    _prepare_hub_env()
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Semantic search needs torch and sentence-transformers. Install requirements.txt."
        ) from exc
    return torch


def _select_device(torch, model_name: str) -> tuple[str, dict]:
    """CUDA fp16 on Windows NVIDIA, MPS fp16 on Apple, float32 on CPU."""
    fp16 = "embeddinggemma" not in model_name.lower()  # fp16 degrades this model's vectors
    if torch.cuda.is_available():
        dtype = torch.float16 if fp16 else torch.float32
        return "cuda", {"torch_dtype": dtype}
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        dtype = torch.float16 if fp16 else torch.float32
        return "mps", {"torch_dtype": dtype}
    try:
        torch.set_num_threads(os.cpu_count() or 1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # thread counts can only be set once per process
    return "cpu", {"torch_dtype": torch.float32}


def _encode_batch_size(batch_size: int) -> int:
    """Larger CUDA batches. CPU stays at 16 so a Windows laptop does not spike RAM."""
    if batch_size != 16:
        return batch_size
    try:
        import torch
    except ImportError:
        return batch_size
    if torch.cuda.is_available():
        return 64
    return batch_size


def _construct_model(path: Path, device: str, model_kwargs: dict):
    from sentence_transformers import SentenceTransformer

    location = os.fspath(path)
    try:
        return SentenceTransformer(
            location,
            device=device,
            model_kwargs=model_kwargs,
            local_files_only=True,
            trust_remote_code=False,
        )
    except TypeError:
        return SentenceTransformer(location, device=device, model_kwargs=model_kwargs)


def _snapshot_download(repo_id: str, local_dir: Path, revision: str | None = None) -> None:
    """Download a full copy of one commit. Windows often cannot create the hub's symlinks."""
    from huggingface_hub import snapshot_download

    kwargs = {"repo_id": repo_id, "local_dir": os.fspath(local_dir)}
    if revision:
        kwargs["revision"] = revision
    try:
        snapshot_download(**kwargs, local_dir_use_symlinks=False)
    except TypeError:
        snapshot_download(**kwargs)
