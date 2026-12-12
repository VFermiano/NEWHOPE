#!/usr/bin/env python3
"""Compatibility launcher for the packaged Gaia reference catalogue builder."""

from __future__ import annotations

import sys
from pathlib import Path

# Keep ``python gaia_reference.py`` working from a source checkout without an
# editable install. Installed users can call the ``gaia-reference`` entry point.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from newhope_pipeline.astrometry.gaia_reference import *  # noqa: F403, E402
from newhope_pipeline.astrometry.gaia_reference import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
