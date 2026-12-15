#!/usr/bin/env python3
"""Write each source demonstration of a source file into its own file (``tmg.generation.generators._sources.
write_single_sources``): the single-source runs of scripts/rescue_rate.sh on a generator whose official script loads every
demonstration of its input file (the Isaac Lab generators; ``generation.protocol.num_source_demos`` 1 with
``source_demo_start`` k reads ``<source folder>/single/<stem>_demo<k>.hdf5``). Existing files are kept.

  python scripts/rescue_split_sources.py <data root>/sources/dexmimicgen/pick_place/source.hdf5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tmg.generation.generators._sources import count_demos, write_single_sources  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    for path in write_single_sources(args.source):
        print(f"{path}  ({count_demos(path)} demonstration)")


if __name__ == "__main__":
    main()
