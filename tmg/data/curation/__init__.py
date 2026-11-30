"""Dataset curation: scoring the successes of a pool and keeping a subset (``base``), and the curators (``deminf``,
``demo_score``)."""
from tmg.data.curation.base import CURATORS, CurationError, DemoTable, Scores, build_curator, keep

__all__ = ["CURATORS", "CurationError", "DemoTable", "Scores", "build_curator", "keep"]
