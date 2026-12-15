"""Source ranking by episode success (tmg.generation.source_ranking) and the ranked_subset source rule that reads it."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tmg.config import CONFIGS_ROOT
from tmg.core.chunks import CHUNK_DONE, CHUNK_SPEC, CHUNKS_DIR
from tmg.core.layout import ATTEMPTS_JSONL, RECORDS_DIR
from tmg.generation.method.interfaces import AttemptPlan, build_method
from tmg.generation.method.source_select import RankedSubset, SourceSelectMixer
from tmg.generation.source_ranking import (
    RankingError,
    build_ranking,
    count_pools,
    load_ranking,
    ranking_path,
    render_ranking,
    wilson_interval,
)


def mimicgen_config(strategy="random", per_subtask=False, subtasks=2):
    return {"experiment": {"generation": {"select_src_per_subtask": per_subtask}},
            "task": {"task_spec": {f"subtask_{k + 1}": {"selection_strategy": strategy} for k in range(subtasks)}}}


def write_chunk(pool, name, attempts, *, method=None, config=None, done=True, folder_seen_as="/data/x"):
    """A finished chunk whose spec stores its paths as another machine saw them (``folder_seen_as``)."""
    chunk = Path(pool) / CHUNKS_DIR / name
    (chunk / RECORDS_DIR).mkdir(parents=True)
    (chunk / "mg_config.json").write_text(json.dumps(config or mimicgen_config()))
    spec = {"generator": "mimicgen", "folder": f"{folder_seen_as}/{name}",
            "generator_config": f"{folder_seen_as}/{name}/mg_config.json", "method": method or {"name": "none", "mixing": {"enabled": False}}}
    (chunk / CHUNK_SPEC).write_text(json.dumps(spec))
    lines = [json.dumps({"attempt": i, "src_demo_inds": s, "success": ok}) + "\n" for i, (s, ok) in enumerate(attempts)]
    (chunk / RECORDS_DIR / ATTEMPTS_JSONL).write_text("".join(lines))
    if done:
        (chunk / CHUNK_DONE).write_text("{}")
    return chunk


def test_wilson_interval_brackets_the_rate():
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high and high - low == pytest.approx(0.192, abs=0.002)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0) and wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_counts_and_order_of_uniform_pools(tmp_path):
    pool_a, pool_b = tmp_path / "a", tmp_path / "b"
    write_chunk(pool_a, "seed1", [([0, 0], True), ([1, 1], False), ([2, 2], True), ([1, 1], True)])
    write_chunk(pool_a, "seed2", [([2, 2], True)], done=False)                 # unfinished: not read
    write_chunk(pool_b, "seed1", [([0, 0], False)])                            # a copy of a chunk already read: skipped
    write_chunk(pool_b, "seed3", [([0, 0], False), ([2, 2], True)])
    counts = count_pools([pool_a, pool_b], 3)
    assert counts.attempts == [2, 2, 2] and counts.successes == [1, 1, 2] and counts.chunks == 2
    content = build_ranking("mimicgen", "coffee", counts, basis="test")
    assert content["order"] == [2, 0, 1]                                       # rate ties go to the lower index
    assert content["sources"][2]["rate"] == 1.0 and content["attempts"] == 6 and content["successes"] == 4
    path = tmp_path / "r.yaml"
    path.write_text(render_ranking(content))
    ranking = load_ranking(str(path))
    assert ranking.order == (2, 0, 1) and ranking.top(2) == [2, 0] and len(ranking.sha256) == 64
    with pytest.raises(RankingError, match="top_k must be in"):
        ranking.top(4)


def test_pools_that_do_not_draw_uniformly_once_per_attempt_are_refused(tmp_path):
    write_chunk(tmp_path / "nn", "seed1", [([0, 0], True)], config=mimicgen_config("nearest_neighbor_object"))
    with pytest.raises(RankingError, match="uniform draw once per attempt"):
        count_pools([tmp_path / "nn"], 2)
    write_chunk(tmp_path / "per", "seed1", [([0, 1], True)], config=mimicgen_config(per_subtask=True))
    with pytest.raises(RankingError, match="select_src_per_subtask=True"):
        count_pools([tmp_path / "per"], 2)
    mix = {"name": "skillmix", "mixing": {"enabled": True, "type": "skillmix"}}
    write_chunk(tmp_path / "mix", "seed1", [([0, 0], True)], method=mix)
    with pytest.raises(RankingError, match="changes the replayed source"):
        count_pools([tmp_path / "mix"], 2)
    top1 = {"name": "source_top1", "mixing": {"enabled": True, "type": "source_select", "rule": "ranked_subset", "top_k": 1}}
    write_chunk(tmp_path / "top1", "seed1", [([0, 0], True)], method=top1)
    with pytest.raises(RankingError, match="changes the replayed source"):
        count_pools([tmp_path / "top1"], 2)
    write_chunk(tmp_path / "two", "seed1", [([0, 1], True)])
    with pytest.raises(RankingError, match="replayed sources \\[0, 1\\]"):
        count_pools([tmp_path / "two"], 2)


def test_the_ranked_subset_over_every_source_is_a_ranking_pool_and_missing_sources_refuse(tmp_path):
    uniform = {"name": "source_uniform", "mixing": {"enabled": True, "type": "source_select", "rule": "ranked_subset",
                                                    "top_k": None}}
    write_chunk(tmp_path / "u", "seed1", [([0, 0, 0], True), ([1, 1, 1], False)], method=uniform,
                config=mimicgen_config("nearest_neighbor_object", per_subtask=True, subtasks=3))
    counts = count_pools([tmp_path / "u"], 3)
    assert counts.attempts == [1, 1, 0] and counts.pools[0]["selection"] == ["ranked_subset_all"]
    with pytest.raises(RankingError, match="source\\(s\\) \\[2\\]"):
        build_ranking("mimicgen", "square", counts)


def plan(num_sources=4):
    eye = [np.eye(4)] * num_sources
    return AttemptPlan(current_eef_pose=np.eye(4), current_object_poses=[np.eye(4)], src_object_poses=[eye],
                       segment_starts=[eye], segment_ends=[eye])


def ranking_file(tmp_path, order):
    content = {"generator": "mimicgen", "task": "t", "num_sources": len(order), "order": list(order)}
    path = tmp_path / "rank.yaml"
    path.write_text(yaml.safe_dump(content))
    return str(path)


def test_top_k_draws_only_among_the_best_sources_reproducibly(tmp_path):
    path = ranking_file(tmp_path, [3, 1, 0, 2])
    top1 = RankedSubset(top_k=1, ranking=path, chunk_seed=5)
    assert {top1.choose(plan())[0] for _ in range(20)} == {3}
    draws = [RankedSubset(top_k=3, ranking=path, chunk_seed=5) for _ in range(2)]
    seq = [[d.choose(plan())[0] for _ in range(300)] for d in draws]
    assert seq[0] == seq[1] and set(seq[0]) == {3, 1, 0}                    # same chunk seed, same draws
    assert all(abs(seq[0].count(j) / 300 - 1 / 3) < 0.1 for j in (3, 1, 0))
    other = RankedSubset(top_k=3, ranking=path, chunk_seed=6)
    assert [other.choose(plan())[0] for _ in range(300)] != seq[0]
    assert top1.describe()["candidates"] == [3] and top1.describe()["ranking_sha256"]
    with pytest.raises(RuntimeError, match="ranks 4 sources, the attempt has 3"):
        top1.choose(plan(3))


def test_every_source_without_a_ranking_and_config_errors(tmp_path):
    uniform = RankedSubset(top_k=None, ranking=None, chunk_seed=1)
    assert {uniform.choose(plan(5))[0] for _ in range(400)} == set(range(5))
    assert uniform.describe() == {"rule": "ranked_subset", "top_k": None, "candidates": None}
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer or null"):
            RankedSubset(top_k=bad, ranking=ranking_file(tmp_path, [0, 1]), chunk_seed=0)
    with pytest.raises(ValueError, match="needs mixing.ranking"):
        RankedSubset(top_k=1, ranking=None, chunk_seed=0)
    with pytest.raises(ValueError, match="needs mixing.top_k"):
        build_method({"name": "x", "mixing": {"enabled": True, "type": "source_select", "rule": "ranked_subset"}}, chunk_seed=0)


@pytest.mark.parametrize("name,top_k", [("source_top1", 1), ("source_top3", 3), ("source_uniform", None)])
def test_the_method_files_build_the_rule(tmp_path, name, top_k):
    cfg = yaml.safe_load((Path(CONFIGS_ROOT) / "experiment" / "method" / f"{name}.yaml").read_text())
    assert cfg["name"] == name and cfg["mixing"]["top_k"] == top_k and cfg["labels"] == "executed"
    if top_k is not None:
        assert cfg["mixing"]["ranking"] == "${generator.name}/${task.name}"
        cfg["mixing"]["ranking"] = ranking_file(tmp_path, [4, 2, 0, 1, 3])     # the interpolation, resolved
    method = build_method(cfg, chunk_seed=7)
    assert isinstance(method.mixer, SourceSelectMixer) and method.mixer.wants_plan
    assert method.mixer.describe()["rule"] == "ranked_subset" and method.mixer.describe()["top_k"] == top_k


def test_ranking_path_names():
    assert ranking_path("mimicgen/coffee").parts[-3:] == ("mimicgen", "source_ranking", "coffee.yaml")
    assert ranking_path("x/y.yaml") == Path("x/y.yaml")
    with pytest.raises(RankingError, match="<generator>/<task>"):
        ranking_path("coffee")
