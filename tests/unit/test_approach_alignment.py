"""Alignment at the entrance plane (``tmg.analysis.approach_alignment``): geometry helpers, classification, summary."""
import math

import numpy as np
import pytest

from tmg.analysis import approach_alignment as al


def test_lateral_axial_and_angle():
    lat, s, perp = al.lateral_and_axial([0.003, 0.004, 0.02], [0, 0, 0], [0, 0, 2])
    assert lat == pytest.approx(0.005) and s == pytest.approx(0.02)
    np.testing.assert_allclose(perp, [0.003, 0.004, 0])
    assert al.axis_angle_deg([0, 0, 1], [0, 0, -1]) == pytest.approx(0.0)
    assert al.axis_angle_deg([0, 1, 0], [0, 0, 1]) == pytest.approx(90.0)
    assert al.axis_angle_deg([0, math.sin(0.1), math.cos(0.1)], [0, 0, 1]) == pytest.approx(math.degrees(0.1))


def test_box_extent():
    rot = np.eye(3)
    assert al.box_extent([0, 0, 1], rot, [0.1, 0.2, 0.3], [0, 0, 1]) == pytest.approx(1.3)
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)          # 90 deg about z: half sizes swap in x, y
    assert al.box_extent([0, 0, 0], r, [0.1, 0.2, 0.3], [1, 0, 0]) == pytest.approx(0.2)


def test_classify_and_crossing():
    assert al.classify(False, 5, 10, -1) == "prior_failure"
    assert al.classify(True, -1, -1, -1) == "grasp_failure"
    assert al.classify(True, 5, -1, -1) == "not_reached"
    assert al.classify(True, 5, 20, 12) == "early_collision"
    assert al.classify(True, 5, -1, 12) == "early_collision"
    assert al.classify(True, 5, 20, 25) == "measured"
    assert al.first_crossing([0.05, 0.03, 0.009, 0.0], 0.01, 0) == 2
    assert al.first_crossing([0.05, 0.03], 0.01, 0) == -1


def test_summary_counts_bins_and_pairs():
    def row(label, scene, cat, lat, ok):
        return {"label": label, "insertion": "x", "category": cat, "lateral_mm": lat, "angle_deg": "1.0", "final_success": ok,
                "insertion_success": ok, "scene_key": scene, "contact_at_cross": "0", "error": ""}
    rows = [row("a", "s1", "measured", "0.5", 1), row("a", "s2", "measured", "4.0", 0), row("a", "s3", "grasp_failure", "", 0),
            row("b", "s1", "measured", "1.5", 1), row("b", "s2", "early_collision", "", 0)]
    out = al.summarize_rows(rows)
    a = out["arms"]["x|a"]
    assert a["categories"] == {"measured": 2, "grasp_failure": 1}
    assert a["success_by_lateral_mm"]["0-1"]["n"] == 1 and a["success_by_lateral_mm"]["3-5"]["success"][0] == 0
    assert a["insertion_success_given_measured"][0] == pytest.approx(0.5)
    p = out["paired"]["x|a|b"]
    assert p["shared_scenes"] == 2 and p["both_measured"] == 1


def test_median_ci_and_bins():
    m, lo, hi = al.median_ci(np.arange(101.0))
    assert m == 50 and lo < 50 < hi
    assert al.bin_label(0.5, al.LATERAL_BINS) == "0-1" and al.bin_label(7, al.LATERAL_BINS) == ">=5"


def test_yaw_folded_to_symmetry():
    z = [0, 0, 1]
    assert al.yaw_deg([1, 0, 0], [1, 0, 0], z, 90) == pytest.approx(0)
    assert al.yaw_deg([0, 1, 0], [1, 0, 0], z, 90) == pytest.approx(0)          # quarter turn of a square: same pose
    assert al.yaw_deg([0, 1, 0], [1, 0, 0], z, 180) == pytest.approx(90)
    c, s_ = math.cos(math.radians(10)), math.sin(math.radians(10))
    assert al.yaw_deg([c, s_, 0], [1, 0, 0], z, 90) == pytest.approx(10)
    assert al.yaw_deg([c, -s_, 0], [1, 0, 0], z, 90) == pytest.approx(10)
