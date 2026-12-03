"""Checks for semantic search, hybrid fusion, and the labeled-query metrics."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from podcastsearch.search.bm25 import BlankQueryError, ChunkCorpusError, build_bm25_index  # noqa: E402
from podcastsearch.search.cli import fmt_time, main as search_main  # noqa: E402
from podcastsearch.search.evaluate import (  # noqa: E402
    METHODS,
    average_precision,
    evaluate,
    f1_at,
    main as evaluate_main,
    ndcg_at,
    pool,
    precision_at,
    recall_at,
)
from podcastsearch.search.hybrid import RRF_K, search_hybrid  # noqa: E402
from podcastsearch.search.semantic import (  # noqa: E402
    SemanticIndexNotFoundError,
    SemanticIndexUnreadableError,
    _indexes,
    build_semantic_index,
    search_semantic,
)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(body, encoding="utf-8", newline="\n")


def passage(episode_id: str, number: int, text: str, start: float, end: float) -> dict:
    return {
        "chunk_id": f"{episode_id}:{number:04d}",
        "episode_id": episode_id,
        "text": text,
        "start_sec": start,
        "end_sec": end,
    }


class FakeModel:
    def __init__(self, table: dict[str, list[float]]):
        self.table = table

    def _rows(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.table.get(text, [0.0, 0.0]) for text in texts], dtype=np.float32)

    def encode_document(self, texts, **kwargs):
        return self._rows(texts)

    def encode_query(self, texts, **kwargs):
        return self._rows(texts)


class SemanticTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.chunks = self.root / "chunks"
        self.bm25 = self.root / "bm25" / "index.json"
        self.semantic = self.root / "semantic" / "index.json"
        self.meta = self.root / "episodes_meta.json"
        self.chunks.mkdir()
        self.model = FakeModel(
            {
                "alpha": [1.0, 0.0],
                "beta": [0.0, 1.0],
            }
        )
        self._patch = patch("podcastsearch.search.semantic.load_model", side_effect=lambda model_name="x": self.model)
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        _indexes.clear()
        self._tmp.cleanup()

    def build_keyword(self) -> None:
        self.meta.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep",
                        "episode_title": "Episode One",
                        "podcast_title": "Sample Show",
                    }
                ]
            ),
            encoding="utf-8",
        )
        write_jsonl(
            self.chunks / "ep.jsonl",
            [
                passage("ep", 1, "alpha", 12, 18),
                passage("ep", 2, "beta", 20, 30),
            ],
        )
        build_bm25_index(self.chunks, self.bm25, self.meta)

    def build_semantic(self) -> None:
        build_semantic_index(
            "fake/model",
            bm25_index_path=self.bm25,
            index_path=self.semantic,
            show_progress=False,
        )

    def test_cosine_rank_titles_and_tie_break(self) -> None:
        self.build_keyword()
        self.build_semantic()
        hits = search_semantic("alpha", index_path=self.semantic)
        self.assertEqual([hit["chunk_id"] for hit in hits], ["ep:0001", "ep:0002"])
        self.assertAlmostEqual(hits[0]["score"], 1.0)
        self.assertAlmostEqual(hits[1]["score"], 0.0)
        self.assertEqual(hits[0]["text"], "alpha")
        self.assertEqual(hits[0]["start_sec"], 12)
        self.assertEqual(hits[0]["end_sec"], 18)
        self.assertEqual(hits[0]["episode_title"], "Episode One")
        self.assertEqual(hits[0]["podcast_title"], "Sample Show")
        self.assertEqual(search_semantic("alpha", limit=1, index_path=self.semantic)[0]["chunk_id"], "ep:0001")

        tied = {
            "chunks": [
                passage("ep", 2, "z-late", 1, 2),
                passage("ep", 1, "a-early", 3, 4),
            ],
            "dim": 2,
            "model": "fake/model",
            "vectors_file": "tied.npy",
            "version": 1,
        }
        tied["chunks"][0]["chunk_id"] = "z-late"
        tied["chunks"][1]["chunk_id"] = "a-early"
        np.save(self.semantic.with_name("tied.npy"), np.ones((2, 2), dtype=np.float32))
        self.semantic.write_text(json.dumps(tied), encoding="utf-8")
        _indexes.clear()
        self.model.table["q"] = [1.0, 0.0]
        ranked = search_semantic("q", index_path=self.semantic)
        self.assertEqual([hit["chunk_id"] for hit in ranked], ["a-early", "z-late"])

    def test_blank_query_and_missing_or_bad_index(self) -> None:
        with self.assertRaises(SemanticIndexNotFoundError):
            search_semantic("alpha", index_path=self.semantic)
        with self.assertRaises(BlankQueryError):
            search_semantic("  ", index_path=self.semantic)
        with self.assertRaises(ValueError):
            search_semantic("alpha", limit=0, index_path=self.semantic)
        with self.assertRaises(TypeError):
            search_semantic(None, index_path=self.semantic)  # type: ignore[arg-type]

        self.semantic.parent.mkdir(parents=True)
        self.semantic.write_text("{", encoding="utf-8")
        with self.assertRaises(SemanticIndexUnreadableError):
            search_semantic("alpha", index_path=self.semantic)

        self.semantic.write_text(
            json.dumps({"version": 1, "model": "fake/model", "vectors_file": "../secrets.npy", "dim": 2, "chunks": []}),
            encoding="utf-8",
        )
        with self.assertRaises(SemanticIndexUnreadableError) as caught:
            search_semantic("alpha", index_path=self.semantic)
        self.assertEqual(caught.exception.reason, "vectors file name is invalid")

    def test_failed_rebuild_keeps_the_index(self) -> None:
        self.build_keyword()
        self.build_semantic()
        saved = self.semantic.read_bytes()
        named = json.loads(saved)["vectors_file"]
        vectors = (self.semantic.parent / named).read_bytes()

        broken = FakeModel({"alpha": [1.0, 0.0], "beta": [0.0, 1.0]})

        def fail_encode(texts, **kwargs):
            raise RuntimeError("encode failed")

        broken.encode_document = fail_encode
        self.model = broken
        with self.assertRaises(RuntimeError):
            self.build_semantic()
        self.assertEqual(self.semantic.read_bytes(), saved)
        self.assertEqual((self.semantic.parent / named).read_bytes(), vectors)

        self.model = FakeModel({"alpha": [1.0, 0.0], "beta": [0.0, 1.0]})
        _indexes.clear()
        self.assertEqual(search_semantic("alpha", limit=1, index_path=self.semantic)[0]["chunk_id"], "ep:0001")

        with patch("podcastsearch.search.semantic.atomic_write_text", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.build_semantic()
        self.assertEqual(self.semantic.read_bytes(), saved)
        self.assertEqual([path.name for path in self.semantic.parent.glob("*.npy")], [named])
        _indexes.clear()
        self.assertEqual(search_semantic("alpha", limit=1, index_path=self.semantic)[0]["text"], "alpha")

    def test_bad_vectors_do_not_publish(self) -> None:
        self.build_keyword()
        self.model.encode_document = lambda texts, **kwargs: np.zeros((1, 2), dtype=np.float32)  # type: ignore[method-assign]
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build_semantic()
        self.assertIn("do not match", str(caught.exception))
        self.assertFalse(self.semantic.exists())
        self.assertEqual(list(self.semantic.parent.glob("*.npy")), [])

    def test_rebuild_replaces_vectors(self) -> None:
        self.build_keyword()
        self.build_semantic()
        first = json.loads(self.semantic.read_text(encoding="utf-8"))["vectors_file"]

        def flip_documents(texts, **kwargs):
            flipped = {"alpha": [0.0, 1.0], "beta": [1.0, 0.0]}
            return np.asarray([flipped[text] for text in texts], dtype=np.float32)

        self.model.encode_document = flip_documents
        self.build_semantic()
        second = json.loads(self.semantic.read_text(encoding="utf-8"))["vectors_file"]
        self.assertNotEqual(first, second)
        self.assertFalse((self.semantic.parent / first).exists())
        self.assertEqual([path.name for path in self.semantic.parent.glob("*.npy")], [second])
        _indexes.clear()
        self.assertEqual(search_semantic("alpha", limit=1, index_path=self.semantic)[0]["chunk_id"], "ep:0002")


class HybridTests(unittest.TestCase):
    def test_rrf_prefers_agreement_and_breaks_ties_on_chunk_id(self) -> None:
        bm25 = [
            _hit("a", 3),
            _hit("b", 2),
        ]
        semantic = [
            _hit("b", 0.9),
            _hit("c", 0.2),
        ]

        def keyword(query, limit, index_path=None):
            return bm25[:limit]

        def meaning(query, limit, model_name="x", index_path=None):
            return semantic[:limit]

        with patch("podcastsearch.search.hybrid.search_bm25", keyword), patch(
            "podcastsearch.search.hybrid.search_semantic", meaning
        ):
            fused = search_hybrid("q", limit=3, depth=10)
            self.assertEqual([hit["chunk_id"] for hit in fused], ["b", "a", "c"])
            self.assertAlmostEqual(fused[0]["score"], 1 / (RRF_K + 2) + 1 / (RRF_K + 1))
            self.assertEqual(fused[0]["bm25_rank"], 2)
            self.assertEqual(fused[0]["semantic_rank"], 1)
            self.assertIsNone(fused[1]["semantic_rank"])
            self.assertIsNone(fused[2]["bm25_rank"])

            shallow = search_hybrid("q", limit=1, depth=1)
            wide = search_hybrid("q", limit=1, depth=2)
        self.assertEqual(shallow[0]["chunk_id"], "a")
        self.assertEqual(wide[0]["chunk_id"], "b")

        with patch("podcastsearch.search.hybrid.search_bm25", return_value=[_hit("b", 1)]), patch(
            "podcastsearch.search.hybrid.search_semantic", return_value=[_hit("a", 1)]
        ):
            tied = search_hybrid("q", limit=2, depth=1)
        self.assertEqual([hit["chunk_id"] for hit in tied], ["a", "b"])
        self.assertEqual(tied[0]["score"], tied[1]["score"])

    def test_blank_query_and_bad_limit(self) -> None:
        with self.assertRaises(BlankQueryError):
            search_hybrid("  ")
        with self.assertRaises(ValueError):
            search_hybrid("q", limit=True)  # type: ignore[arg-type]


class MetricTests(unittest.TestCase):
    def test_precision_recall_map_and_ndcg(self) -> None:
        ranked = ["a", "b", "c", "d", "e"]
        relevant = {"a": 1, "c": 2}
        self.assertAlmostEqual(precision_at(ranked, relevant, 5), 0.4)
        self.assertAlmostEqual(recall_at(["a", "b"], {"a": 1}, 2), 1.0)
        self.assertEqual(recall_at(["a"], {}, 10), 0.0)
        self.assertAlmostEqual(f1_at(["a", "b"], {"a": 1}, 2), 2 / 3)
        self.assertEqual(f1_at(["z"], {"a": 1}, 2), 0.0)
        self.assertAlmostEqual(average_precision(["miss", "hit"], {"hit": 1}), 0.5)
        self.assertEqual(average_precision(["miss"], {"hit": 1}), 0.0)
        self.assertAlmostEqual(ndcg_at(["a", "c"], {"a": 2, "c": 1}, 2), 1.0)
        self.assertEqual(ndcg_at(["z"], {"a": 1}, 2), 0.0)
        dcg = (2**2 - 1) / math.log2(2)
        idcg = dcg + (2**1 - 1) / math.log2(3)
        self.assertAlmostEqual(ndcg_at(["a", "b"], {"a": 2, "c": 1}, 2), dcg / idcg)

    def test_report_skips_unlabeled_queries(self) -> None:
        queries = [
            {"id": "q01", "query": "one", "relevant": {"a": 2}},
            {"id": "q02", "query": "two", "relevant": {}},
        ]

        def hits(query, limit):
            return [{"chunk_id": "a"}] if query == "one" else [{"chunk_id": "z"}]

        with patch.dict(METHODS, {name: hits for name in METHODS}):
            report = evaluate(queries)
        self.assertIn("Queries evaluated: 1 (of 2)", report)
        self.assertIn("| BM25 | 0.200 | 0.100 | 1.000 | 0.182 | 1.000 | 1.000 |", report)
        self.assertIn("| q01: one | 1.00 | 1.00 | 1.00 |", report)
        self.assertNotIn("q02", report)

    def test_pool_writes_the_labeling_sheet(self) -> None:
        queries = [{"id": "q01", "query": "one", "relevant": {"a": 2}}]

        def hits(query, depth):
            return [{"chunk_id": "a", "text": "alpha text"}]

        with tempfile.TemporaryDirectory() as tmp:
            from podcastsearch.search import evaluate as evaluate_mod

            with patch.dict(METHODS, {name: hits for name in METHODS}), patch.object(
                evaluate_mod, "EVAL_DIR", Path(tmp)
            ):
                pool(queries, 1)
            text = (Path(tmp) / "pool.md").read_text(encoding="utf-8")
        self.assertIn("## q01: one", text)
        self.assertIn("alpha text", text)
        self.assertIn("current grade 2", text)


class OfflineModelTests(unittest.TestCase):
    def test_model_dir_and_ready_files(self) -> None:
        from podcastsearch.search.semantic import _model_files_ready, model_dir

        self.assertEqual(model_dir("Qwen/Qwen3-Embedding-0.6B").name, "Qwen_Qwen3-Embedding-0.6B")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertFalse(_model_files_ready(folder))
            (folder / "config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(_model_files_ready(folder))
            (folder / "model.safetensors").write_bytes(b"x")
            self.assertTrue(_model_files_ready(folder))

    def test_device_picks_cuda_mps_or_cpu_float32(self) -> None:
        from podcastsearch.search.semantic import _select_device

        cpu, _ = _fake_torch()
        device, kwargs = _select_device(cpu, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(device, "cpu")
        self.assertEqual(kwargs["torch_dtype"], "fp32")
        self.assertIn(("inter", 1), cpu.calls)

        cuda, _ = _fake_torch(cuda=True)
        device, kwargs = _select_device(cuda, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(device, "cuda")
        self.assertEqual(kwargs["torch_dtype"], "fp16")
        self.assertEqual(cuda.calls, [])

        gemma_torch, _ = _fake_torch(cuda=True)
        _, kwargs = _select_device(gemma_torch, "google/embeddinggemma-300m")
        self.assertEqual(kwargs["torch_dtype"], "fp32")

        mps, _ = _fake_torch(mps=True)
        device, kwargs = _select_device(mps, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(device, "mps")
        self.assertEqual(kwargs["torch_dtype"], "fp16")

    def test_download_keeps_a_real_copy_and_restores_offline(self) -> None:
        import os

        from podcastsearch.search import semantic

        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "weights"

                def snap(repo_id: str, local_dir: Path, revision: str | None = None) -> None:
                    self.assertIsNone(os.environ.get("HF_HUB_OFFLINE"))
                    self.assertEqual(repo_id, "Qwen/Qwen3-Embedding-0.6B")
                    self.assertEqual(revision, semantic.DEFAULT_REVISION)
                    local_dir.mkdir(parents=True, exist_ok=True)
                    (local_dir / "config.json").write_text("{}", encoding="utf-8")
                    (local_dir / "model.safetensors").write_bytes(b"x")

                with patch.object(semantic, "_snapshot_download", snap):
                    saved = semantic.download_model(dest=dest)
                self.assertEqual(saved, dest)
                self.assertTrue((dest / "model.safetensors").is_file())
        finally:
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            os.environ.pop("HF_HUB_OFFLINE", None)

    def test_load_refuses_the_network_without_local_weights(self) -> None:
        from podcastsearch.search import semantic

        torch, _ = _fake_torch()
        with patch.object(semantic, "_import_torch", return_value=torch), patch.object(
            semantic, "_construct_model"
        ) as construct:
            with self.assertRaises(semantic.EmbeddingModelNotFoundError) as caught:
                semantic.load_model("unit/missing-embed")
        construct.assert_not_called()
        self.assertIn("--download-model", str(caught.exception))
        semantic._models.pop("unit/missing-embed", None)

    def test_load_reads_the_local_folder_offline(self) -> None:
        import os

        from podcastsearch.search import semantic

        torch, _ = _fake_torch()
        loaded = object()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text("{}", encoding="utf-8")
            (folder / "model.safetensors").write_bytes(b"x")
            seen: dict = {}

            def construct(path, device, model_kwargs):
                seen["path"] = Path(path)
                seen["device"] = device
                seen["dtype"] = model_kwargs["torch_dtype"]
                seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
                return loaded

            key = str(folder)
            semantic._models.pop(key, None)
            with patch.object(semantic, "_import_torch", return_value=torch), patch.object(
                semantic, "_construct_model", construct
            ):
                self.assertIs(semantic.load_model(key), loaded)
            semantic._models.pop(key, None)
        self.assertEqual(seen["path"], folder)
        self.assertEqual(seen["device"], "cpu")
        self.assertEqual(seen["dtype"], "fp32")
        self.assertEqual(seen["offline"], "1")

    def test_cuda_batch_grows_and_cpu_batch_stays(self) -> None:
        import sys

        from podcastsearch.search.semantic import _encode_batch_size

        self.assertEqual(_encode_batch_size(8), 8)
        fake = type("Torch", (), {})()
        fake.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: True)})()
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(_encode_batch_size(16), 64)
        cpu = type("Torch", (), {})()
        cpu.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: False)})()
        with patch.dict(sys.modules, {"torch": cpu}):
            self.assertEqual(_encode_batch_size(16), 16)


def _fake_torch(cuda: bool = False, mps: bool = False):
    calls: list[tuple[str, int]] = []

    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return cuda

    class _Mps:
        @staticmethod
        def is_available() -> bool:
            return mps

    class _Backends:
        mps = _Mps()

    class _Torch:
        float16 = "fp16"
        float32 = "fp32"
        cuda = _Cuda()
        backends = _Backends()

        @staticmethod
        def set_num_threads(count: int) -> None:
            calls.append(("intra", count))

        @staticmethod
        def set_num_interop_threads(count: int) -> None:
            calls.append(("inter", count))

    torch = _Torch()
    torch.calls = calls
    return torch, calls


def _tk_available() -> bool:
    try:
        import tkinter as tk
    except Exception:
        return False
    try:
        root = tk.Tk()
    except Exception:
        return False
    try:
        root.withdraw()
        root.update_idletasks()
    finally:
        root.destroy()
    return True


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _tk_available():
            raise unittest.SkipTest("tkinter display is not available")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.chunks = self.root / "chunks"
        self.bm25 = self.root / "bm25" / "index.json"
        self.semantic = self.root / "semantic" / "index.json"
        self.meta = self.root / "episodes_meta.json"
        self.chunks.mkdir()
        self.apps: list[object] = []
        self.model = FakeModel({"alpha": [1.0, 0.0], "beta": [0.0, 1.0]})
        self._patch = patch(
            "podcastsearch.search.semantic.load_model",
            side_effect=lambda model_name="x": self.model,
        )
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        for app in self.apps:
            try:
                app.destroy()
            except Exception:
                pass
        _indexes.clear()
        self._tmp.cleanup()

    def _track(self, app):
        app.withdraw()
        self.apps.append(app)
        app.update_idletasks()
        return app

    def _text(self, app) -> str:
        return app.results.get("1.0", "end")

    def _write_corpus(self) -> None:
        self.meta.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep",
                        "episode_title": "Episode One",
                        "podcast_title": "Sample Show",
                    }
                ]
            ),
            encoding="utf-8",
        )
        write_jsonl(
            self.chunks / "ep.jsonl",
            [
                passage("ep", 1, "alpha", 12, 18),
                passage("ep", 2, "beta", 20, 30),
            ],
        )
        build_bm25_index(self.chunks, self.bm25, self.meta)

    def test_embedding_window_builds_and_searches(self) -> None:
        from embedding_test_gui import EmbeddingSearchTestApp

        app = self._track(
            EmbeddingSearchTestApp(
                chunks_dir=self.chunks,
                bm25_index_path=self.bm25,
                meta_path=self.meta,
                index_path=self.semantic,
                model_name="fake/model",
            )
        )
        self.assertEqual(app.title(), "Embedding Search Test")
        self.assertEqual(app.build_button.cget("text"), "Build / Rebuild Index")
        self.assertIn("No semantic index found", self._text(app))

        app.query_var.set("   ")
        app.on_search()
        self.assertIn("Enter a search query.", self._text(app))

        app.on_build()
        self.assertFalse(app.busy)
        self.assertIn("No chunk files found", self._text(app))
        self.assertFalse(self.bm25.exists())
        self.assertFalse(self.semantic.exists())

        self._write_corpus()
        app.on_build()
        self.assertFalse(app.busy)
        self.assertIn("Indexed 1 episode and 2 chunks.", self._text(app))
        app.query_var.set("alpha")
        app.on_search()
        shown = self._text(app)
        self.assertIn("Episode One", shown)
        self.assertIn("Sample Show", shown)
        self.assertIn("alpha", shown)
        self.assertIn("0:12", shown)
        self.assertNotIn("embedding #", shown)

    def test_hybrid_window_shows_both_ranks(self) -> None:
        from hybrid_test_gui import HybridSearchTestApp

        app = self._track(
            HybridSearchTestApp(
                chunks_dir=self.chunks,
                bm25_index_path=self.bm25,
                meta_path=self.meta,
                semantic_index_path=self.semantic,
                model_name="fake/model",
            )
        )
        self.assertEqual(app.title(), "Hybrid Search Test")
        self.assertIn("No BM25 index found", self._text(app))

        self._write_corpus()
        app.on_build()
        self.assertFalse(app.busy)
        self.assertIn("Indexed 1 episode and 2 chunks.", self._text(app))
        app.query_var.set("alpha")
        app.on_search()
        shown = self._text(app)
        self.assertIn("alpha", shown)
        self.assertIn("BM25 #1, embedding #1", shown)


class CliTests(unittest.TestCase):
    def test_clock_and_rejected_limits(self) -> None:
        self.assertEqual(fmt_time(0), "0:00")
        self.assertEqual(fmt_time(12.9), "0:12")
        self.assertEqual(fmt_time(3661), "1:01:01")
        self.assertEqual(search_main(["-k", "0", "hello"]), 2)
        self.assertEqual(evaluate_main(["--depth", "0"]), 2)

    def test_missing_embedding_packages_name_the_requirements_file(self) -> None:
        import importlib.util

        if importlib.util.find_spec("sentence_transformers") is not None:
            self.skipTest("sentence-transformers is installed")
        from podcastsearch.search.semantic import load_model

        with self.assertRaises(ImportError) as caught:
            load_model("fake/not-installed")
        self.assertIn("requirements.txt", str(caught.exception))

    def test_entry_points_call_package_mains(self) -> None:
        import evaluate_search
        import search_podcasts

        self.assertIs(search_podcasts.main, search_main)
        self.assertIs(evaluate_search.main, evaluate_main)

    def test_download_model_command_exits_without_reading_stdin(self) -> None:
        from pathlib import Path

        with patch("podcastsearch.search.cli.download_model", return_value=Path("models/Qwen_Qwen3-Embedding-0.6B")) as download:
            self.assertEqual(search_main(["--download-model"]), 0)
        download.assert_called_once_with("Qwen/Qwen3-Embedding-0.6B")


def _hit(chunk_id: str, score: float) -> dict:
    return {
        "score": score,
        "text": chunk_id,
        "chunk_id": chunk_id,
        "episode_id": "ep",
        "start_sec": 0,
        "end_sec": 1,
    }


if __name__ == "__main__":
    unittest.main()
