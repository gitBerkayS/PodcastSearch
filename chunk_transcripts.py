#!/usr/bin/env python3
"""CLI entry point for transcript chunking."""

from __future__ import annotations

import sys

from podcastsearch.chunk.cli import (
    chunk_transcript_file,
    iter_transcripts,
    main,
    parse_args,
)
from podcastsearch.chunk.passages import (
    DEFAULT_MAX_WORDS,
    DEFAULT_OVERLAP_SEGMENTS,
    build_chunks,
    count_units,
    dumps_jsonl,
    prepare_segments,
)
from podcastsearch.io import ROOT, atomic_write_text

__all__ = [
    "DEFAULT_MAX_WORDS",
    "DEFAULT_OVERLAP_SEGMENTS",
    "ROOT",
    "atomic_write_text",
    "build_chunks",
    "chunk_transcript_file",
    "count_units",
    "dumps_jsonl",
    "iter_transcripts",
    "main",
    "parse_args",
    "prepare_segments",
]

if __name__ == "__main__":
    sys.exit(main())
