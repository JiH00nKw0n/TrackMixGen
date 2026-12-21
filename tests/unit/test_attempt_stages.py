"""Failure-stage breakdown of generation attempts (``tmg.analysis.attempt_stages``)."""
import json

import pytest

from tmg.analysis import attempt_stages as st

SIGNALS = ["grasp_1", "insert_1", "grasp_2", None]


def _row(success, **first):
    return {"success": success, "term_first": first}


def test_stage_of():
    assert st.stage_of({}, SIGNALS, False) == 0
    assert st.stage_of({"grasp_1": 10}, SIGNALS, False) == 1
    assert st.stage_of({"grasp_1": 10, "insert_1": 50, "grasp_2": -1}, SIGNALS, False) == 2
    assert st.stage_of({"grasp_1": 10, "insert_1": 50, "grasp_2": 80}, SIGNALS, False) == 3
    assert st.stage_of({"grasp_1": 10}, SIGNALS, True) == 4          # success counts as having completed everything


def test_breakdown_and_compare(tmp_path):
    rows = [_row(False), _row(False, grasp_1=1), _row(False, grasp_1=1, insert_1=5, grasp_2=9),
            _row(True, grasp_1=1, insert_1=5, grasp_2=9)]
    b = st.breakdown(rows, SIGNALS, ["g1", "i1", "g2", "i2"])
    assert b["attempts"] == 4 and b["successes"] == 1
    reached = [s["reached"] for s in b["subtasks"]]
    failed = [s["failed"] for s in b["subtasks"]]
    assert reached == [4, 3, 2, 2] and failed == [1, 1, 0, 1]
    assert b["subtasks"][3]["success_given_reached"][0] == pytest.approx(0.5)
    p, lo, hi = b["success"]
    assert p == pytest.approx(0.25) and 0 <= lo < p < hi <= 1
    d = st.compare(b, b)
    assert d["success"][0] == 0 and d["subtasks"][1]["fail_share"][0] == 0

    pool = tmp_path / "pool"
    rec = pool / "chunks" / "seed1" / "records"
    rec.mkdir(parents=True)
    (rec / "attempts.jsonl").write_text("\n".join(json.dumps(dict(r, attempt=i)) for i, r in enumerate(rows)) + "\n")
    got = st.read_attempts(pool)
    assert len(got) == 4 and got[0]["chunk"] == "seed1"


def test_wilson_and_diff():
    p, lo, hi = st.wilson(0, 10)
    assert p == 0 and lo == 0 and hi > 0
    assert st.wilson(0, 0)[0] != st.wilson(0, 0)[0]                  # NaN for no attempts
    d, lo, hi = st.diff_ci(60, 100, 40, 100)
    assert d == pytest.approx(0.2) and lo < 0.2 < hi
