#!/usr/bin/env python3
"""CLI entry point for BM25, semantic, and hybrid search."""

from __future__ import annotations

import sys

from podcastsearch.search.cli import main

if __name__ == "__main__":
    sys.exit(main())
