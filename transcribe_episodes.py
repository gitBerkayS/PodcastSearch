#!/usr/bin/env python3
"""CLI entry point for Parakeet transcription."""

from __future__ import annotations

import sys

from podcastsearch.io import ROOT, atomic_write_text, configure_stdio
from podcastsearch.transcribe.audio import iter_pcm_windows
from podcastsearch.transcribe.cli import main, parse_args, transcribe_episode
from podcastsearch.transcribe.constants import (
    DEFAULT_OVERLAP_SEC,
    DEFAULT_WINDOW_SEC,
    SAMPLE_RATE,
)
from podcastsearch.transcribe.metadata import (
    load_episodes,
    prepare_audio_root,
    resolve_audio_path,
    transcript_is_complete,
    transcript_path,
)
from podcastsearch.transcribe.model import default_threads, load_recognizer, transcribe_audio
from podcastsearch.transcribe.text import (
    commit_bounds,
    group_words,
    reconcile_overlap,
    render_tokens,
    tokens_to_words,
)

__all__ = [
    "DEFAULT_OVERLAP_SEC",
    "DEFAULT_WINDOW_SEC",
    "ROOT",
    "SAMPLE_RATE",
    "atomic_write_text",
    "commit_bounds",
    "configure_stdio",
    "default_threads",
    "group_words",
    "iter_pcm_windows",
    "load_episodes",
    "load_recognizer",
    "main",
    "parse_args",
    "prepare_audio_root",
    "reconcile_overlap",
    "render_tokens",
    "resolve_audio_path",
    "tokens_to_words",
    "transcribe_audio",
    "transcribe_episode",
    "transcript_is_complete",
    "transcript_path",
]

if __name__ == "__main__":
    sys.exit(main())
