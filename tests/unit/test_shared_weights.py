"""Shared weights across segments (``mixing.reuse_weights``) and per-segment random seeds (``method.segment_seeds``)."""
import numpy as np
import pytest

from tmg.config import compose, resolved
from tmg.generation.generators.mimicgen import runtime
from tmg.generation.method import skillmix
from tmg.generation.method.interfaces import build_method


def test_reused_weights_apply_unchanged_or_refuse():
    w = np.array([0.0, 0.7, 0.3, 0.0])
    got, flag, removed = skillmix.reused_weights(w, 0, 1, [0, 1, 2, 3], 4)
    np.testing.assert_array_equal(got, w)
    assert flag == "none" and removed == 0
    got[1] = 0                                                       # a copy: the stored vector is not changed
    assert w[1] == 0.7
    with pytest.raises(ValueError, match="not compatible"):          # default: never renormalized
        skillmix.reused_weights(w, 0, 1, [0, 1, 3], 4)
    with pytest.raises(ValueError, match="sources"):
        skillmix.reused_weights(w, 0, 1, [0, 1, 2, 3], 5)
    with pytest.raises(ValueError, match="applied none"):
        skillmix.reused_weights(None, 0, 1, [0, 1, 2, 3], 4)


def test_reused_weights_renormalize_or_fall_back():
    w = np.array([0.1, 0.6, 0.3, 0.0])
    got, flag, removed = skillmix.reused_weights(w, 0, 1, [0, 1, 3], 4, "renormalize")
    np.testing.assert_allclose(got, [0.1 / 0.7, 0.6 / 0.7, 0.0, 0.0])
    assert flag == "renormalized" and removed == pytest.approx(0.3)
    own = np.array([0.0, 0.0, 0.0, 1.0])
    got, flag, removed = skillmix.reused_weights(w, 0, 1, [3], 4, "renormalize", own)
    np.testing.assert_array_equal(got, own)
    assert flag == "fallback_own" and removed == pytest.approx(1.0)
    with pytest.raises(ValueError, match="reuse_incompatible"):
        skillmix.reused_weights(w, 0, 1, [3], 4, "drop")


def test_reuse_only_from_earlier_subtask():
    with pytest.raises(ValueError, match="earlier subtask"):
        skillmix.SkillMixer(rule="randmix", reuse_weights={0: 1})
    mixer = skillmix.SkillMixer(rule="randmix", reuse_weights={1: 0})
    assert mixer.describe()["reuse_weights"] == {"1": 0}


def test_segment_seeds_are_fixed_and_distinct():
    a = runtime.segment_seed(30001, 5, 2)
    assert a == runtime.segment_seed(30001, 5, 2)
    assert len({a, runtime.segment_seed(30001, 5, 1), runtime.segment_seed(30001, 6, 2), runtime.segment_seed(30002, 5, 2)}) == 4


def test_method_configs_of_the_comparison():
    common = ["generator=mimicgen", "task=square", "scene=ours", "selection=ours", "generation=pool_robosuite_lowdim"]
    a = resolved(compose("generate", common + ["method=skillmix_segment_seeds"]))["method"]
    b = resolved(compose("generate", common + ["method=skillmix_shared_weights"]))["method"]
    base = resolved(compose("generate", common + ["method=skillmix"]))["method"]
    assert a["segment_seeds"] and b["segment_seeds"] and "segment_seeds" not in base
    assert b["mixing"]["reuse_weights"] == {1: 0} and b["mixing"]["reuse_incompatible"] == "renormalize"
    assert "reuse_weights" not in a["mixing"]
    strip = lambda m: {k: v for k, v in m["mixing"].items() if not k.startswith("reuse_")}   # noqa: E731
    assert strip(a) == strip(b) == base["mixing"]                    # otherwise the same SkillMix as the 12/18 Square data
    assert build_method(b, chunk_seed=1).segment_seeds and not build_method(base, chunk_seed=1).segment_seeds


def test_reuse_reference_replaces_only_the_pick():
    m = build_method({"name": "x", "reuse_reference": {1: 0}, "segment_seeds": True}, chunk_seed=1)
    rt = object.__new__(runtime.MimicGenRuntime)
    rt.method, rt._selected, rt._drawn = m, {}, {}
    assert rt.select_reference(0, 3) == 3
    assert rt.select_reference(1, 7) == 3 and rt._drawn[1] == 7
    with pytest.raises(ValueError, match="earlier subtask"):
        build_method({"name": "x", "reuse_reference": {0: 1}}, chunk_seed=1)
    plain = build_method({"name": "x"}, chunk_seed=1)
    rt.method, rt._selected, rt._drawn = plain, {}, {}
    assert rt.select_reference(1, 7) == 7


def test_two_by_two_method_configs():
    common = ["generator=mimicgen", "task=square", "scene=ours", "selection=ours", "generation=pool_robosuite_lowdim"]
    get = lambda m: resolved(compose("generate", common + [f"method={m}"]))["method"]   # noqa: E731
    a, b, c, d = (get(m) for m in ("skillmix_segment_seeds", "skillmix_shared_weights", "skillmix_shared_reference",
                                   "skillmix_shared_reference_weights"))
    assert all(x["segment_seeds"] for x in (a, b, c, d))
    assert c["reuse_reference"] == {1: 0} == d["reuse_reference"] and "reuse_reference" not in a and "reuse_reference" not in b
    assert c["mixing"] == a["mixing"] and d["mixing"] == b["mixing"]
