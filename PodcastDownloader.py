#!/usr/bin/env python3
"""CLI entry point for the built-in RSS downloads."""

from podcastsearch.download.engine import *  # noqa: F403
from podcastsearch.download.engine import main

if __name__ == "__main__":
    main()
