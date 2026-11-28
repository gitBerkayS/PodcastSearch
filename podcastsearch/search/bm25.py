"""BM25 index over chunk jsonl. Replaced only after a build validates."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import NamedTuple

from podcastsearch.io import ROOT, atomic_write_text


INDEX_VERSION = 1
TOKENIZER_ID = "casefold-alnum-v1"
K1 = 1.5
B = 0.75

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_CHUNK_FIELDS = ("chunk_id", "episode_id", "text", "start_sec", "end_sec")


class ChunkCorpusError(Exception):
    """Chunk files are missing, empty, or not indexable."""


class IndexNotFoundError(Exception):
    """No saved BM25 index at the requested path."""

    def __init__(self, path: Path):
        self.path = path
        super().__init__("No BM25 index found. Build the index before searching.")


class IndexUnreadableError(Exception):
    """Index file exists but is not a usable BM25 index."""

    def __init__(self, path: Path, reason: str = ""):
        self.path = path
        self.reason = reason
        super().__init__("The BM25 index could not be read. Rebuild the index.")


class BlankQueryError(Exception):
    """Query has no searchable text."""

    def __init__(self) -> None:
        super().__init__("Enter a search query.")


class Bm25BuildReport(NamedTuple):
    chunk_count: int
    episode_count: int
    index_path: Path


def tokenize(text: str) -> list[str]:
    """Casefold alnum tokens. Punctuation and underscores split, so ``Golf,`` matches ``golf``."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.casefold())


def default_chunks_dir() -> Path:
    return ROOT / "data" / "chunks"


def default_index_path() -> Path:
    return ROOT / "data" / "bm25" / "index.json"


def default_meta_path() -> Path:
    return ROOT / "data" / "episodes_meta.json"


def build_bm25_index(
    chunks_dir: Path | None = None,
    index_path: Path | None = None,
    meta_path: Path | None = None,
) -> Bm25BuildReport:
    """Index ``*.jsonl`` passages. Replace the index file only after validation."""
    chunks_dir = default_chunks_dir() if chunks_dir is None else Path(chunks_dir)
    index_path = default_index_path() if index_path is None else Path(index_path)
    meta_path = default_meta_path() if meta_path is None else Path(meta_path)

    passages = _read_passages(chunks_dir)
    titles = _load_titles(meta_path)
    for passage in passages:
        episode_title, podcast_title = titles.get(passage["episode_id"], ("", ""))
        passage["episode_title"] = episode_title
        passage["podcast_title"] = podcast_title
    passages.sort(key=lambda passage: passage["chunk_id"])

    doc_terms: list[dict[str, int]] = []
    doc_len: list[int] = []
    for passage in passages:
        counts: dict[str, int] = {}
        for term in tokenize(passage["text"]):
            counts[term] = counts.get(term, 0) + 1
        doc_terms.append(counts)
        doc_len.append(sum(counts.values()))

    corpus_size = len(passages)
    avgdl = sum(doc_len) / corpus_size
    document_frequency: dict[str, int] = {}
    postings: dict[str, list[list[int]]] = {}
    for doc_index, counts in enumerate(doc_terms):
        for term, frequency in counts.items():
            document_frequency[term] = document_frequency.get(term, 0) + 1
            postings.setdefault(term, []).append([doc_index, frequency])
    for pairs in postings.values():
        pairs.sort()

    idf = {
        term: math.log(1.0 + (corpus_size - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }
    payload = {
        "avgdl": avgdl,
        "b": B,
        "chunks": [_stored_chunk(passage) for passage in passages],
        "corpus_size": corpus_size,
        "doc_len": doc_len,
        "idf": idf,
        "k1": K1,
        "postings": postings,
        "tokenizer": TOKENIZER_ID,
        "version": INDEX_VERSION,
    }
    _publish_index(index_path, payload)
    episode_count = len({passage["episode_id"] for passage in passages})
    return Bm25BuildReport(corpus_size, episode_count, index_path)


def load_bm25_index(index_path: Path | None = None) -> dict:
    """Load a saved index, or raise if it is missing or unusable."""
    path = default_index_path() if index_path is None else Path(index_path)
    if not path.is_file():
        raise IndexNotFoundError(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise IndexUnreadableError(path, "could not read the index file") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IndexUnreadableError(path, "index is not valid JSON") from exc
    return _validate_index(payload, path)


def search_bm25(
    query: str,
    limit: int = 10,
    *,
    index_path: Path | None = None,
) -> list[dict]:
    """Rank passages that share a query term. Ties break on ``chunk_id``."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if not query.strip():
        raise BlankQueryError()

    index = load_bm25_index(index_path)
    terms = tokenize(query)
    if not terms:
        return []

    k1 = index["k1"]
    b = index["b"]
    avgdl = index["avgdl"]
    scores: dict[int, float] = {}
    for term in terms:
        idf = index["idf"].get(term)
        if idf is None:
            continue
        for doc_index, frequency in index["postings"][term]:
            scores[doc_index] = scores.get(doc_index, 0.0) + _term_score(
                frequency,
                index["doc_len"][doc_index],
                avgdl,
                idf,
                k1,
                b,
            )

    ranked = [
        doc_index
        for doc_index, score in scores.items()
        if score > 0
    ]
    chunks = index["chunks"]
    ranked.sort(key=lambda doc_index: (-scores[doc_index], chunks[doc_index]["chunk_id"]))
    return [_hit(chunks[doc_index], scores[doc_index]) for doc_index in ranked[:limit]]


def _term_score(
    frequency: int,
    doc_len: int,
    avgdl: float,
    idf: float,
    k1: float,
    b: float,
) -> float:
    """Okapi BM25 term weight. ``idf`` is already non-negative Lucene IDF."""
    if avgdl > 0:
        length_norm = 1.0 - b + b * (doc_len / avgdl)
    else:
        length_norm = 1.0
    return idf * (frequency * (k1 + 1.0)) / (frequency + k1 * length_norm)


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


def _stored_chunk(passage: dict) -> dict:
    return {
        "chunk_id": passage["chunk_id"],
        "end_sec": passage["end_sec"],
        "episode_id": passage["episode_id"],
        "episode_title": passage["episode_title"],
        "podcast_title": passage["podcast_title"],
        "start_sec": passage["start_sec"],
        "text": passage["text"],
    }


def _publish_index(path: Path, payload: dict) -> None:
    """Validate the serialized index, then replace ``path``."""
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ChunkCorpusError(f"could not serialize the BM25 index: {exc}") from exc
    _validate_index(parsed, path)
    atomic_write_text(path, text)


def _read_passages(chunks_dir: Path) -> list[dict]:
    files = _chunk_files(chunks_dir)
    seen: dict[str, tuple[Path, int]] = {}
    passages: list[dict] = []
    for path in files:
        for line_number, record in _iter_records(path):
            chunk_id = record["chunk_id"]
            previous = seen.get(chunk_id)
            if previous is not None:
                first_path, first_line = previous
                raise ChunkCorpusError(
                    f"{path} line {line_number}: duplicate chunk_id {chunk_id!r} "
                    f"(first seen in {first_path} line {first_line})"
                )
            seen[chunk_id] = (path, line_number)
            passages.append(record)
    if not passages:
        raise ChunkCorpusError(
            f"No passages found in {chunks_dir}. The chunk files are empty."
        )
    return passages


def _chunk_files(chunks_dir: Path) -> list[Path]:
    if not chunks_dir.is_dir():
        raise ChunkCorpusError(_missing_chunks_message(chunks_dir))
    files = [
        path
        for path in chunks_dir.glob("*.jsonl")
        if path.is_file() and not path.name.startswith(".")
    ]
    if not files:
        raise ChunkCorpusError(_missing_chunks_message(chunks_dir))
    return sorted(files, key=lambda path: path.name)


def _missing_chunks_message(chunks_dir: Path) -> str:
    return (
        f"No chunk files found in {chunks_dir}. "
        "Chunk episodes before building an index."
    )


def _iter_records(path: Path):
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise ChunkCorpusError(f"{path}: file is not valid UTF-8") from exc
    except OSError as exc:
        raise ChunkCorpusError(f"{path}: could not read chunk file ({exc})") from exc
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        yield line_number, _parse_record(path, line_number, line)


def _parse_record(path: Path, line_number: int, line: str) -> dict:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ChunkCorpusError(
            f"{path} line {line_number}: invalid JSON ({exc.msg})"
        ) from exc
    if not isinstance(record, dict):
        raise ChunkCorpusError(f"{path} line {line_number}: record must be a JSON object")
    for field in _CHUNK_FIELDS:
        if field not in record:
            raise ChunkCorpusError(f"{path} line {line_number}: missing {field}")

    chunk_id = _require_text(record["chunk_id"], path, line_number, "chunk_id")
    episode_id = _require_text(record["episode_id"], path, line_number, "episode_id")
    if episode_id != path.stem:
        raise ChunkCorpusError(
            f"{path} line {line_number}: episode_id {episode_id!r} "
            f"does not match the file name {path.name}"
        )
    text = record["text"]
    if not isinstance(text, str):
        raise ChunkCorpusError(f"{path} line {line_number}: text must be a string")
    if not text.strip():
        raise ChunkCorpusError(f"{path} line {line_number}: text is empty")
    return {
        "chunk_id": chunk_id,
        "episode_id": episode_id,
        "text": text,
        "start_sec": _require_number(record["start_sec"], path, line_number, "start_sec"),
        "end_sec": _require_number(record["end_sec"], path, line_number, "end_sec"),
    }


def _require_text(value: object, path: Path, line_number: int, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChunkCorpusError(f"{path} line {line_number}: {field} must be a non-empty string")
    return value


def _require_number(value: object, path: Path, line_number: int, field: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ChunkCorpusError(f"{path} line {line_number}: {field} must be a finite number")
    return value


def _load_titles(meta_path: Path) -> dict[str, tuple[str, str]]:
    """Map episode id to titles. A missing or bad file leaves titles blank."""
    if not meta_path.is_file():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, list):
        return {}
    titles: dict[str, tuple[str, str]] = {}
    for record in payload:
        if not isinstance(record, dict):
            continue
        episode_id = record.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id.strip():
            continue
        episode_id = episode_id.strip()
        if episode_id in titles:
            continue
        titles[episode_id] = (
            _title_text(record.get("episode_title")),
            _title_text(record.get("podcast_title")),
        )
    return titles


def _title_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _validate_index(payload: object, path: Path) -> dict:
    if not isinstance(payload, dict):
        raise IndexUnreadableError(path, "index root must be an object")
    if payload.get("version") != INDEX_VERSION:
        raise IndexUnreadableError(path, "unsupported index version")
    if payload.get("tokenizer") != TOKENIZER_ID:
        raise IndexUnreadableError(path, "unsupported tokenizer")
    k1 = payload.get("k1")
    b = payload.get("b")
    avgdl = payload.get("avgdl")
    if not _is_finite_number(k1) or k1 <= 0 or not _is_finite_number(b) or not _is_finite_number(avgdl):
        raise IndexUnreadableError(path, "index parameters are invalid")
    if avgdl < 0:
        raise IndexUnreadableError(path, "average document length is invalid")

    chunks = payload.get("chunks")
    doc_len = payload.get("doc_len")
    idf = payload.get("idf")
    postings = payload.get("postings")
    if not isinstance(chunks, list) or not chunks:
        raise IndexUnreadableError(path, "index has no passages")
    if not isinstance(doc_len, list) or len(doc_len) != len(chunks):
        raise IndexUnreadableError(path, "document lengths do not match passages")
    if payload.get("corpus_size") != len(chunks):
        raise IndexUnreadableError(path, "corpus size does not match passages")
    if not isinstance(idf, dict) or not isinstance(postings, dict):
        raise IndexUnreadableError(path, "index statistics are missing")
    if set(idf) != set(postings):
        raise IndexUnreadableError(path, "term statistics do not match postings")

    normalized_chunks: list[dict] = []
    seen_ids: set[str] = set()
    for chunk in chunks:
        normalized = _validate_stored_chunk(chunk, path)
        if normalized["chunk_id"] in seen_ids:
            raise IndexUnreadableError(path, f"duplicate chunk_id {normalized['chunk_id']}")
        seen_ids.add(normalized["chunk_id"])
        normalized_chunks.append(normalized)

    lengths = []
    for length in doc_len:
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise IndexUnreadableError(path, "a document length is invalid")
        lengths.append(length)

    normalized_idf: dict[str, float] = {}
    for term, weight in idf.items():
        if not isinstance(term, str) or not _is_finite_number(weight):
            raise IndexUnreadableError(path, "an idf weight is invalid")
        normalized_idf[term] = float(weight)

    normalized_postings: dict[str, list[tuple[int, int]]] = {}
    counted = [0] * len(chunks)
    for term, pairs in postings.items():
        if not isinstance(term, str) or not isinstance(pairs, list):
            raise IndexUnreadableError(path, "a posting list is invalid")
        normalized_pairs: list[tuple[int, int]] = []
        seen_docs: set[int] = set()
        for pair in pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or isinstance(pair[0], bool)
                or isinstance(pair[1], bool)
                or not isinstance(pair[0], int)
                or not isinstance(pair[1], int)
            ):
                raise IndexUnreadableError(path, f"posting for {term!r} is invalid")
            doc_index, frequency = pair
            if doc_index < 0 or doc_index >= len(chunks) or frequency < 1 or doc_index in seen_docs:
                raise IndexUnreadableError(path, f"posting for {term!r} is invalid")
            seen_docs.add(doc_index)
            counted[doc_index] += frequency
            normalized_pairs.append((doc_index, frequency))
        normalized_postings[term] = normalized_pairs

    if counted != lengths:
        raise IndexUnreadableError(path, "postings do not match document lengths")

    return {
        "path": path,
        "k1": float(k1),
        "b": float(b),
        "avgdl": float(avgdl),
        "idf": normalized_idf,
        "postings": normalized_postings,
        "doc_len": lengths,
        "chunks": normalized_chunks,
    }


def _validate_stored_chunk(chunk: object, path: Path) -> dict:
    if not isinstance(chunk, dict):
        raise IndexUnreadableError(path, "a passage is not an object")
    for field in _CHUNK_FIELDS:
        if field not in chunk:
            raise IndexUnreadableError(path, f"a passage is missing {field}")
    chunk_id = chunk["chunk_id"]
    episode_id = chunk["episode_id"]
    text = chunk["text"]
    if not isinstance(chunk_id, str) or not chunk_id:
        raise IndexUnreadableError(path, "a passage chunk_id is invalid")
    if not isinstance(episode_id, str) or not episode_id:
        raise IndexUnreadableError(path, "a passage episode_id is invalid")
    if not isinstance(text, str):
        raise IndexUnreadableError(path, "a passage text is invalid")
    start_sec = chunk["start_sec"]
    end_sec = chunk["end_sec"]
    if not _is_finite_number(start_sec) or not _is_finite_number(end_sec):
        raise IndexUnreadableError(path, "a passage timestamp is invalid")
    episode_title = chunk.get("episode_title", "")
    podcast_title = chunk.get("podcast_title", "")
    if not isinstance(episode_title, str) or not isinstance(podcast_title, str):
        raise IndexUnreadableError(path, "a passage title is invalid")
    return {
        "chunk_id": chunk_id,
        "episode_id": episode_id,
        "text": text,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "episode_title": episode_title.strip(),
        "podcast_title": podcast_title.strip(),
    }


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
