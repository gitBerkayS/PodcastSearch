"""Checks for the BM25 index, keyword search, and the test window."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from podcastsearch.search.bm25 import (  # noqa: E402
    K1,
    B,
    BlankQueryError,
    ChunkCorpusError,
    IndexNotFoundError,
    IndexUnreadableError,
    build_bm25_index,
    default_chunks_dir,
    default_meta_path,
    search_bm25,
    tokenize,
)
from bm25_test_gui import SearchTestApp  # noqa: E402
from search_window import (  # noqa: E402
    NO_MATCHES_MESSAGE,
    format_timestamp,
    indexed_message,
    render_hits,
)


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(body, encoding="utf-8", newline="\n")


def passage(episode_id: str, number: int, text: str, start: float, end: float, chunk_id: str | None = None) -> dict:
    return {
        "chunk_id": chunk_id or f"{episode_id}:{number:04d}",
        "episode_id": episode_id,
        "text": text,
        "start_sec": start,
        "end_sec": end,
    }


def reference_idf(corpus_size: int, document_frequency: int) -> float:
    return math.log(1.0 + (corpus_size - document_frequency + 0.5) / (document_frequency + 0.5))


def reference_term_score(tf: int, doc_len: int, avgdl: float, idf: float) -> float:
    length_norm = 1.0 - B + B * (doc_len / avgdl)
    return idf * (tf * (K1 + 1.0)) / (tf + K1 * length_norm)


class Bm25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.chunks = self.root / "chunks"
        self.index = self.root / "bm25" / "index.json"
        self.meta = self.root / "episodes_meta.json"
        self.chunks.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def build(self) -> object:
        return build_bm25_index(self.chunks, self.index, self.meta)

    def search(self, query: str, limit: int = 10) -> list[dict]:
        return search_bm25(query, limit=limit, index_path=self.index)

    def test_tokenizer_case_punctuation_and_numbers(self) -> None:
        self.assertEqual(tokenize("Golf, GOLF"), ["golf", "golf"])
        self.assertEqual(tokenize("RTX-3070"), ["rtx", "3070"])
        self.assertEqual(tokenize("(3070)"), ["3070"])
        self.assertEqual(tokenize("3070,"), tokenize("3070"))
        self.assertEqual(tokenize("Café"), tokenize("café"))
        self.assertEqual(tokenize("..."), [])
        self.assertEqual(tokenize(""), [])

    def test_ranking_length_numbers_case_and_ties(self) -> None:
        write_jsonl(
            self.chunks / "ep.jsonl",
            [
                passage("ep", 1, "golf", 12, 18),
                passage("ep", 2, "Golf, is a sport", 20, 30.5),
                passage("ep", 3, "The RTX-3070 review", 40, 55),
                passage("ep", 4, "nothing else here really", 60, 70),
            ],
        )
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
        report = self.build()
        self.assertEqual(report.chunk_count, 4)
        self.assertEqual(report.episode_count, 1)

        golf = self.search("GOLF")
        self.assertEqual([hit["chunk_id"] for hit in golf], ["ep:0001", "ep:0002"])
        self.assertNotIn("ep:0004", [hit["chunk_id"] for hit in golf])
        self.assertEqual(self.search("golf,"), golf)
        self.assertGreater(golf[0]["score"], golf[1]["score"])

        # idf(N=4, df=2): "golf" once in a 1-term passage and once in a 4-term passage
        idf = reference_idf(4, 2)
        avgdl = (1 + 4 + 4 + 4) / 4
        self.assertAlmostEqual(golf[0]["score"], reference_term_score(1, 1, avgdl, idf))
        self.assertAlmostEqual(golf[1]["score"], reference_term_score(1, 4, avgdl, idf))
        self.assertEqual(golf[0]["text"], "golf")
        self.assertEqual(golf[0]["start_sec"], 12)
        self.assertEqual(golf[0]["end_sec"], 18)
        self.assertEqual(golf[1]["end_sec"], 30.5)
        self.assertEqual(golf[0]["episode_title"], "Episode One")
        self.assertEqual(golf[0]["podcast_title"], "Sample Show")

        numbered = self.search("3070")
        self.assertEqual([hit["chunk_id"] for hit in numbered], ["ep:0003"])
        self.assertEqual(self.search("(3070)"), numbered)
        self.assertEqual(self.search("307"), [])
        self.assertEqual(self.search("golfer"), [])
        self.assertEqual(self.search("..."), [])

        top = self.search("golf", limit=1)
        self.assertEqual(len(top), 1)
        self.assertEqual(top[0]["chunk_id"], "ep:0001")

    def test_score_beats_chunk_id_and_ties_use_chunk_id(self) -> None:
        write_jsonl(self.chunks / "a.jsonl", [passage("a", 1, "shared phrase here", 1, 2, chunk_id="z-late")])
        write_jsonl(self.chunks / "b.jsonl", [passage("b", 1, "shared phrase here", 3, 4, chunk_id="a-early")])
        self.build()
        tied = self.search("shared")
        self.assertEqual([hit["chunk_id"] for hit in tied], ["a-early", "z-late"])
        self.assertEqual(tied[0]["score"], tied[1]["score"])

        write_jsonl(self.chunks / "a.jsonl", [passage("a", 1, "golf is a very long passage with extra words", 1, 2)])
        write_jsonl(self.chunks / "b.jsonl", [passage("b", 1, "golf", 3, 4)])
        self.build()
        ranked = self.search("golf")
        self.assertEqual(ranked[0]["chunk_id"], "b:0001")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_blank_query_is_distinct_from_zero_matches(self) -> None:
        with self.assertRaises(BlankQueryError):
            search_bm25("   ", index_path=self.index)
        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "golf", 0, 1)])
        self.build()
        with self.assertRaises(BlankQueryError):
            self.search(" \n\t ")
        self.assertEqual(self.search("zzzz-not-a-term"), [])

    def test_missing_and_unreadable_index(self) -> None:
        with self.assertRaises(IndexNotFoundError):
            self.search("golf")
        self.index.parent.mkdir(parents=True)
        self.index.write_text("{", encoding="utf-8")
        with self.assertRaises(IndexUnreadableError):
            self.search("golf")

    def test_titles_omitted_when_metadata_has_none(self) -> None:
        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "golf", 1, 2)])
        self.build()
        hit = self.search("golf")[0]
        self.assertNotIn("episode_title", hit)
        self.assertNotIn("podcast_title", hit)

    def test_repeated_build_is_identical_and_failed_build_keeps_the_index(self) -> None:
        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "alpha marker", 5, 6)])
        self.build()
        first = self.index.read_bytes()
        first_hits = self.search("alpha")
        self.build()
        self.assertEqual(self.index.read_bytes(), first)
        self.assertEqual(self.search("alpha"), first_hits)

        write_jsonl(
            self.chunks / "ep.jsonl",
            [
                passage("ep", 1, "alpha marker", 5, 6),
                {"chunk_id": "ep:0002", "episode_id": "ep"},
            ],
        )
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build()
        message = str(caught.exception)
        self.assertIn("ep.jsonl line 2", message)
        self.assertIn("missing text", message)
        self.assertEqual(self.index.read_bytes(), first)
        self.assertEqual(self.search("alpha")[0]["text"], "alpha marker")
        self.assertFalse(list(self.index.parent.glob("*.tmp")))
        self.assertFalse(list(self.index.parent.glob(".*tmp")))

    def test_invalid_records_name_the_file_and_line(self) -> None:
        good = json.dumps(passage("ep", 1, "ok", 0, 1), ensure_ascii=False)
        (self.chunks / "ep.jsonl").write_text(good + "\nnot-json\n", encoding="utf-8")
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build()
        self.assertIn("ep.jsonl line 2", str(caught.exception))
        self.assertIn("invalid JSON", str(caught.exception))
        self.assertFalse(self.index.exists())

        write_jsonl(
            self.chunks / "ep.jsonl",
            [passage("ep", 1, "ok", 0, 1), passage("other", 1, "nope", 1, 2)],
        )
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build()
        self.assertIn("ep.jsonl line 2", str(caught.exception))
        self.assertIn("does not match the file name", str(caught.exception))

        (self.chunks / "ep.jsonl").unlink()
        write_jsonl(
            self.chunks / "a.jsonl",
            [passage("a", 1, "one", 0, 1, chunk_id="shared-id")],
        )
        write_jsonl(
            self.chunks / "b.jsonl",
            [passage("b", 1, "two", 0, 1, chunk_id="shared-id")],
        )
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build()
        message = str(caught.exception)
        self.assertIn("b.jsonl line 1", message)
        self.assertIn("a.jsonl line 1", message)
        self.assertIn("shared-id", message)

    def test_empty_corpus_does_not_replace_an_existing_index(self) -> None:
        with self.assertRaises(ChunkCorpusError) as caught:
            self.build()
        self.assertIn("No chunk files found", str(caught.exception))
        self.assertFalse(self.index.exists())

        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "keep me", 1, 2)])
        self.build()
        saved = self.index.read_bytes()
        (self.chunks / "ep.jsonl").unlink()
        with self.assertRaises(ChunkCorpusError):
            self.build()
        self.assertEqual(self.index.read_bytes(), saved)
        self.assertEqual(self.search("keep")[0]["text"], "keep me")

    def test_rebuild_drops_removed_and_changed_passages(self) -> None:
        write_jsonl(
            self.chunks / "ep.jsonl",
            [
                passage("ep", 1, "alpha stays", 1, 2),
                passage("ep", 2, "beta leaves", 3, 4),
            ],
        )
        write_jsonl(self.chunks / "ep.jsonl.stamp", [])
        (self.chunks / "ep.jsonl.stamp").write_text("not json", encoding="utf-8")
        (self.chunks / "notes.txt").write_text("beta leaves", encoding="utf-8")
        self.build()
        self.assertEqual(self.search("beta")[0]["chunk_id"], "ep:0002")

        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "alpha stays", 1, 2)])
        self.build()
        self.assertEqual(self.search("beta"), [])
        self.assertEqual(self.search("alpha")[0]["chunk_id"], "ep:0001")

        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "alpha replaced", 9, 11)])
        self.build()
        self.assertEqual(self.search("stays"), [])
        replaced = self.search("replaced")
        self.assertEqual(replaced[0]["text"], "alpha replaced")
        self.assertEqual(replaced[0]["start_sec"], 9)
        self.assertEqual(replaced[0]["end_sec"], 11)

    def test_new_process_searches_the_saved_index(self) -> None:
        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "persist this marker", 8, 9)])
        self.build()
        env = os.environ.copy()
        env["BM25_INDEX"] = str(self.index)
        env["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os\n"
                "from pathlib import Path\n"
                "from podcastsearch.search import search_bm25\n"
                "hits = search_bm25('marker', index_path=Path(os.environ['BM25_INDEX']))\n"
                "print(hits[0]['chunk_id'])\n"
                "print(hits[0]['text'])\n",
            ],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.stdout.splitlines(), ["ep:0001", "persist this marker"])

    def test_saved_episode_chunks_match_the_source_file(self) -> None:
        files = sorted(path for path in default_chunks_dir().glob("*.jsonl") if path.is_file())
        if not files:
            self.skipTest("no saved chunk files")
        report = build_bm25_index(default_chunks_dir(), self.index, default_meta_path())
        self.assertGreater(report.chunk_count, 0)
        self.assertGreater(report.episode_count, 0)
        saved = _load_saved_chunks(files)
        hits = search_bm25("microphone", limit=10, index_path=self.index)
        self.assertTrue(hits)
        self.assertEqual(
            [hit["chunk_id"] for hit in hits],
            [hit["chunk_id"] for hit in search_bm25("Microphone,", limit=10, index_path=self.index)],
        )
        meta = _load_meta(default_meta_path())
        for hit in hits:
            source = saved[hit["chunk_id"]]
            self.assertIn("microphone", tokenize(hit["text"]))
            self.assertEqual(hit["text"], source["text"])
            self.assertEqual(hit["start_sec"], source["start_sec"])
            self.assertEqual(hit["end_sec"], source["end_sec"])
            self.assertEqual(hit["episode_id"], source["episode_id"])
            row = meta[hit["episode_id"]]
            self.assertEqual(hit.get("episode_title"), row.get("episode_title"))
            self.assertEqual(hit.get("podcast_title"), row.get("podcast_title"))


def _load_saved_chunks(files: list[Path]) -> dict[str, dict]:
    saved: dict[str, dict] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            saved[record["chunk_id"]] = record
    return saved


def _load_meta(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["episode_id"]: row for row in rows if isinstance(row, dict) and "episode_id" in row}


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


class TimestampTests(unittest.TestCase):
    def test_clock_format(self) -> None:
        self.assertEqual(format_timestamp(0), "0:00")
        self.assertEqual(format_timestamp(12), "0:12")
        self.assertEqual(format_timestamp(12.9), "0:12")
        self.assertEqual(format_timestamp(60), "1:00")
        self.assertEqual(format_timestamp(3599.2), "59:59")
        self.assertEqual(format_timestamp(3661), "1:01:01")


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _tk_available():
            raise unittest.SkipTest("tkinter display is not available")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.chunks = self.root / "chunks"
        self.index = self.root / "bm25" / "index.json"
        self.meta = self.root / "episodes_meta.json"
        self.chunks.mkdir()
        self.apps: list[SearchTestApp] = []

    def tearDown(self) -> None:
        for app in self.apps:
            try:
                app.destroy()
            except Exception:
                pass
        self._tmp.cleanup()

    def open_app(self, **kwargs) -> SearchTestApp:
        app = SearchTestApp(
            chunks_dir=kwargs.get("chunks_dir", self.chunks),
            index_path=kwargs.get("index_path", self.index),
            meta_path=kwargs.get("meta_path", self.meta),
        )
        app.withdraw()
        self.apps.append(app)
        app.update_idletasks()
        return app

    def build(self, app: SearchTestApp) -> None:
        app.on_build()
        self.assertFalse(app.busy)

    def widget_text(self, app: SearchTestApp) -> str:
        return app.results.get("1.0", "end").strip()

    def _search_via_new_gui(
        self,
        query: str,
        chunks_dir: Path | None = None,
        meta_path: Path | None = None,
    ) -> str:
        """Open the test window in a new process and search the saved index."""
        env = os.environ.copy()
        env.update(
            {
                "CHUNKS": str(self.chunks if chunks_dir is None else chunks_dir),
                "BM25_INDEX": str(self.index),
                "BM25_META": str(self.meta if meta_path is None else meta_path),
                "BM25_QUERY": query,
                "PYTHONIOENCODING": "utf-8",
            }
        )
        completed = subprocess.run(
            [sys.executable, "-c", _GUI_PROBE],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout.strip()

    def test_distinct_messages(self) -> None:
        app = self.open_app()
        self.assertEqual(app.build_button.cget("text"), "Build / Rebuild Index")
        self.assertEqual(app.search_button.cget("text"), "Search")
        self.assertIn("No BM25 index found", self.widget_text(app))

        self.build(app)
        self.assertIn("No chunk files found", self.widget_text(app))
        self.assertFalse(self.index.exists())

        app.query_var.set("   ")
        app.on_search()
        self.assertEqual(self.widget_text(app), "Enter a search query.")

        write_jsonl(self.chunks / "ep.jsonl", [passage("ep", 1, "golf is here", 12, 20)])
        self.build(app)
        self.assertEqual(self.widget_text(app), indexed_message(1, 1))

        app.query_var.set("zzzz-not-a-term")
        app.on_search()
        self.assertEqual(self.widget_text(app), NO_MATCHES_MESSAGE)
        self.assertEqual(app.status.cget("text"), NO_MATCHES_MESSAGE)

        self.index.write_text("{", encoding="utf-8")
        app.query_var.set("golf")
        app.on_search()
        self.assertIn("could not be read", self.widget_text(app))

    def test_results_restart_removal_and_failed_rebuild(self) -> None:
        self.meta.write_text(
            json.dumps(
                [
                    {
                        "episode_id": "ep",
                        "episode_title": "Displayed Episode",
                        "podcast_title": "Displayed Show",
                    }
                ]
            ),
            encoding="utf-8",
        )
        write_jsonl(
            self.chunks / "ep.jsonl",
            [passage("ep", 1, "Pull on up to that microphone, please.", 12, 40.5)],
        )
        write_jsonl(
            self.chunks / "other.jsonl",
            [passage("other", 1, "A removable beta passage.", 3, 4)],
        )
        app = self.open_app()
        self.build(app)
        self.assertEqual(self.widget_text(app), indexed_message(2, 2))

        app.query_var.set("Microphone")
        app.on_search()
        hits = search_bm25("Microphone", index_path=self.index)
        self.assertEqual(self.widget_text(app), render_hits(hits))
        self.assertIn("Displayed Episode", self.widget_text(app))
        self.assertIn("Displayed Show", self.widget_text(app))
        self.assertIn("0:12", self.widget_text(app))
        self.assertIn("Pull on up to that microphone, please.", self.widget_text(app))

        (self.chunks / "other.jsonl").unlink()
        self.build(app)
        self.assertEqual(self.widget_text(app), indexed_message(1, 1))
        app.query_var.set("beta")
        app.on_search()
        self.assertEqual(self.widget_text(app), NO_MATCHES_MESSAGE)
        app.query_var.set("microphone")
        app.on_search()
        self.assertIn("Pull on up to that microphone, please.", self.widget_text(app))
        shown = self.widget_text(app)

        saved = self.index.read_bytes()
        (self.chunks / "broken.jsonl").write_text("{not json}\n", encoding="utf-8")
        self.build(app)
        self.assertIn("broken.jsonl line 1", self.widget_text(app))
        self.assertIn("The previous index is unchanged.", self.widget_text(app))
        self.assertEqual(self.index.read_bytes(), saved)
        app.query_var.set("microphone")
        app.on_search()
        self.assertEqual(self.widget_text(app), shown)
        app.destroy()
        self.assertEqual(self._search_via_new_gui("microphone"), shown)

    def test_real_chunks_display_matches_the_saved_passage(self) -> None:
        files = sorted(path for path in default_chunks_dir().glob("*.jsonl") if path.is_file())
        if not files:
            self.skipTest("no saved chunk files")
        app = self.open_app(chunks_dir=default_chunks_dir(), meta_path=default_meta_path())
        self.build(app)
        self.assertIn("Indexed ", self.widget_text(app))
        app.query_var.set("microphone")
        app.on_search()
        hits = search_bm25("microphone", index_path=self.index)
        self.assertEqual(self.widget_text(app), render_hits(hits))
        source = _load_saved_chunks(files)[hits[0]["chunk_id"]]
        self.assertEqual(hits[0]["text"], source["text"])
        self.assertEqual(hits[0]["start_sec"], source["start_sec"])
        self.assertEqual(hits[0]["end_sec"], source["end_sec"])
        self.assertIn(source["text"], self.widget_text(app))
        self.assertIn(format_timestamp(source["start_sec"]), self.widget_text(app))
        self.assertIn(hits[0].get("episode_title") or hits[0]["episode_id"], self.widget_text(app))
        shown = self.widget_text(app)
        app.destroy()
        reopened = self._search_via_new_gui(
            "microphone",
            chunks_dir=default_chunks_dir(),
            meta_path=default_meta_path(),
        )
        self.assertEqual(reopened, shown)


_GUI_PROBE = """
import os
import sys
from pathlib import Path

root = Path.cwd()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "TEST"))
from bm25_test_gui import SearchTestApp

app = SearchTestApp(
    chunks_dir=Path(os.environ["CHUNKS"]),
    index_path=Path(os.environ["BM25_INDEX"]),
    meta_path=Path(os.environ["BM25_META"]),
)
app.withdraw()
app.update_idletasks()
app.query_var.set(os.environ["BM25_QUERY"])
app.on_search()
print(app.results.get("1.0", "end").strip())
app.destroy()
"""


if __name__ == "__main__":
    unittest.main()
