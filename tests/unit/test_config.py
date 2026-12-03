
import pytest

from tmg.config import compose, resolved


def test_generate_composes_and_resolves(monkeypatch, tmp_path):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    cfg = compose("generate", ["task=square"])
    plain = resolved(cfg)
    assert plain["generator"]["name"] == "mimicgen"
    assert plain["task"]["name"] == "square"
    assert plain["method"]["name"] == "none"
    assert plain["output"] == f"{tmp_path}/pools/mimicgen/square/official_d1/official/none/pilot20"
    assert plain["selection"]["name"] == "official"
    assert plain["task"]["source"].startswith(str(tmp_path))


def test_unknown_key_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    with pytest.raises(Exception):
        compose("generate", ["task=square", "generation.attemptz=3"])


def test_plus_override_is_refused():
    with pytest.raises(ValueError):
        compose("generate", ["task=square", "+extra=1"])


def test_method_variants_compose(monkeypatch, tmp_path):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    plain = resolved(compose("generate", ["task=square", "method=skillmix"]))
    assert plain["method"]["name"] == "skillmix" and plain["method"]["mixing"]["enabled"] is True
    assert plain["method"]["mixing"]["type"] == "skillmix" and plain["method"]["mixing"]["rule"] == "softmax"
    assert plain["method"]["mixing"]["coefficients"] == "mimicgen/square"
    assert "tracking" not in plain["method"] and "sources" not in plain["method"]
    sparse = resolved(compose("generate", ["task=square", "method=skillmix_sparsemax"]))
    assert sparse["method"]["name"] == "skillmix_sparsemax" and sparse["method"]["mixing"]["rule"] == "sparsemax"
    assert {k: v for k, v in sparse["method"]["mixing"].items() if k != "rule"} == \
        {k: v for k, v in plain["method"]["mixing"].items() if k != "rule"}          # everything else from skillmix
    sample = resolved(compose("generate", ["task=square", "method=skillmix_sample"]))
    assert sample["method"]["name"] == "skillmix_sample" and sample["method"]["mixing"]["single_source"] == "sample"
    assert sample["method"]["mixing"]["rule"] == "softmax" and plain["method"]["mixing"]["single_source"] == "best"
    assert {k: v for k, v in sample["method"]["mixing"].items() if k != "single_source"} == \
        {k: v for k, v in plain["method"]["mixing"].items() if k != "single_source"}   # everything else from skillmix
    plain = resolved(compose("generate", ["task=square", "method=none"]))
    assert plain["method"] == {"name": "none", "mixing": {"enabled": False}, "tracking": {"enabled": False}}   # identity kept


def test_check_scene_composes_for_every_mimicgen_task(tmp_path):
    for task in ("square", "coffee", "threading", "stack_three", "hammer_cleanup", "mug_cleanup", "three_piece_assembly"):
        cfg = resolved(compose("check_scene", [f"task={task}", "scene=ours", f"paths.root={tmp_path}"]))
        assert cfg["output"].endswith(f"scene_check/mimicgen/{task}/ours") and cfg["resets"] == 200


def test_generator_method_overrides_merge():
    from tmg.generation.base import apply_method_overrides

    method = {"name": "skillmix", "mixing": {"rule": "softmax", "gripper_events": None}, "labels": "executed"}
    gen = {"name": "dexmimicgen", "method_overrides": {"skillmix": {"mixing": {"gripper_events": {"type": "closure"}}}}}
    merged = apply_method_overrides(method, gen)
    assert merged["mixing"] == {"rule": "softmax", "gripper_events": {"type": "closure"}} and merged["labels"] == "executed"
    assert merged["overrides_from_generator"] == "dexmimicgen" and apply_method_overrides(method, {"name": "mimicgen"}) == method


def test_serve_port_override():
    from tmg.config import compose

    cfg = compose("serve", ["checkpoint=/x", "server.port=8772"])
    assert cfg.server.port == 8772 and cfg.server.host == cfg.evaluation.server.host


def test_select_checkpoint_uses_the_run_path_of_train():
    from tmg.config import compose

    ov = ["task=square", "observation=low_dim", "policy=diffusion_policy", "seed=3"]
    assert compose("select_checkpoint", ov).output == compose("train", ov).output


def test_every_generation_config_composes_and_is_named_after_its_file(tmp_path, monkeypatch):
    """Generation configs live flat (full pools) or under test/ (small runs); each composes alone and its `name`, which
    names the pool folder, equals the file name (the test/ folder is not part of the path)."""
    import pathlib
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    root = pathlib.Path(__file__).resolve().parents[2] / "configs/experiment/generation"
    files = sorted(root.glob("*.yaml")) + sorted((root / "test").glob("*.yaml"))
    assert len(files) >= 9
    for f in files:
        option = f.stem if f.parent == root else f"test/{f.stem}"
        plain = resolved(compose("generate", ["generator=mimicgen", "task=square", "scene=ours", "method=none", f"generation={option}"]))
        g = plain["generation"]
        assert g["name"] == f.stem and {"attempts", "chunk", "seed_offset", "protocol"} <= set(g), option
        assert plain["output"].endswith(f"/none/{f.stem}"), option


def test_selection_rule_is_independent_of_the_pool_config(monkeypatch, tmp_path):
    """selection=official|ours sets the source selection of any robosuite pool and names a folder after the scene."""
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    for generation in ("pool_robosuite_image", "pool_robosuite_lowdim", "pool_unmix", "test/pilot20"):
        official = resolved(compose("generate", ["generator=mimicgen", "task=square", "scene=ours", f"generation={generation}"]))
        ours = resolved(compose("generate", ["generator=mimicgen", "task=square", "scene=ours", "selection=ours", f"generation={generation}"]))
        assert official["generation"]["protocol"]["select_src_per_subtask"] is None and official["generation"]["protocol"]["selection_strategy"] is None
        assert ours["generation"]["protocol"]["select_src_per_subtask"] is True and ours["generation"]["protocol"]["selection_strategy"] == "random"
        name = generation.split("/")[-1]
        assert official["output"].endswith(f"/square/ours/official/none/{name}") and ours["output"].endswith(f"/square/ours/ours/none/{name}")
    ds = resolved(compose("dataset", ["generator=mimicgen", "task=square", "scene=ours", "selection=ours", "generation=pool_robosuite_lowdim", "observation=low_dim"]))
    assert "/square/ours/ours/none/pool_robosuite_lowdim" in ds["pool"] and "/square/ours/ours/none/pool_robosuite_lowdim/low_dim/" in ds["output"]
    fit = resolved(compose("fit_coefficients", ["generator=mimicgen", "task=square", "scene=ours", "selection=ours"]))
    assert [p.split("/pools/")[1] for p in fit["randmix_pools"]] == ["mimicgen/square/ours/ours/skillmix_randmix/pool_randmix"]
    assert [p.split("/pools/")[1] for p in fit["unmix_pools"]] == ["mimicgen/square/ours/ours/none/pool_unmix"]
    assert fit["rules"] == ["softmax", "sparsemax"]                # the fit writes every fitted rule unless told otherwise


def test_nearest_selection_sets_the_strategy_and_names_its_own_pools_and_rule_file(monkeypatch, tmp_path):
    """selection=nearest: nearest-neighbour selection (nn_k 3) at every subtask, the per-attempt or per-subtask choice left
    to the task, pools in a folder of their own, and a rule file of its own for SkillMix and for the fit; the rule file
    names of the other selection rules stay as they were (they are part of every finished chunk's identity)."""
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = ["generator=mimicgen", "task=square", "scene=ours", "method=skillmix"]
    nearest = resolved(compose("generate", [*args, "selection=nearest", "generation=pool_robosuite_image"]))
    protocol = nearest["generation"]["protocol"]
    assert protocol["selection_strategy"] == "nearest_neighbor_object" and protocol["selection_strategy_kwargs"] == {"nn_k": 3}
    assert protocol["select_src_per_subtask"] is None
    assert nearest["output"].endswith("/square/ours/nearest/skillmix/pool_robosuite_image")
    assert nearest["method"]["mixing"]["coefficients"] == "mimicgen/nearest/square"
    for selection in ("ours", "official"):
        other = resolved(compose("generate", [*args, f"selection={selection}", "generation=pool_robosuite_image"]))
        assert other["method"]["mixing"]["coefficients"] == "mimicgen/square"
    fit = resolved(compose("fit_coefficients", ["generator=mimicgen", "task=square", "scene=ours", "selection=nearest"]))
    assert fit["rule"] == "mimicgen/nearest/square" and fit["output"].endswith("/fit_coefficients/mimicgen/nearest/square/ours/nearest")
    assert [p.split("/pools/")[1] for p in fit["randmix_pools"]] == ["mimicgen/square/ours/nearest/skillmix_randmix/pool_randmix"]
    assert [p.split("/pools/")[1] for p in fit["unmix_pools"]] == ["mimicgen/square/ours/nearest/none/pool_unmix"]
    assert resolved(compose("fit_coefficients", ["generator=mimicgen", "task=square", "scene=ours"]))["rule"] == "mimicgen/square"


def test_skillmix_nearest_takes_k_from_the_selection_and_has_its_own_rule_file_and_randmix_folder(monkeypatch, tmp_path):
    """method=skillmix_nearest: candidates = the nn_k nearest sources of selection=nearest, a rule file and a randmix
    method name of its own (the fit must read pools made with the same candidates); it needs a selection with nn_k."""
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = ["generator=mimicgen", "task=stack_three", "scene=ours", "selection=nearest", "method=skillmix_nearest"]
    cfg = resolved(compose("generate", [*args, "generation=pool_robosuite_image"]))
    mixing = cfg["method"]["mixing"]
    assert mixing["candidates"] == {"type": "nearest", "k": 3} and mixing["coefficients"] == "mimicgen/skillmix_nearest/stack_three"
    assert cfg["output"].endswith("/stack_three/ours/nearest/skillmix_nearest/pool_robosuite_image")
    wider = resolved(compose("generate", [*args, "generation=pool_unmix", "selection.selection_strategy_kwargs.nn_k=5"]))
    assert wider["method"]["mixing"]["candidates"]["k"] == 5 == wider["generation"]["protocol"]["selection_strategy_kwargs"]["nn_k"]
    randmix = resolved(compose("generate", [*args, "generation=pool_unmix", "generation.name=pool_randmix",
                                            "method.mixing.rule=randmix", "method.name=skillmix_nearest_randmix"]))
    assert randmix["output"].endswith("/stack_three/ours/nearest/skillmix_nearest_randmix/pool_randmix")
    fit = resolved(compose("fit_coefficients", ["generator=mimicgen", "task=stack_three", "scene=ours", "selection=nearest",
                                                "rule=mimicgen/skillmix_nearest/stack_three", "randmix_method=skillmix_nearest_randmix"]))
    assert [p.split("/pools/")[1] for p in fit["randmix_pools"]] == ["mimicgen/stack_three/ours/nearest/skillmix_nearest_randmix/pool_randmix"]
    assert [p.split("/pools/")[1] for p in fit["unmix_pools"]] == ["mimicgen/stack_three/ours/nearest/none/pool_unmix"]
    assert fit["output"].endswith("/fit_coefficients/mimicgen/skillmix_nearest/stack_three/ours/nearest")
    # MimicGen with selection=ours (random selection): neither the selection nor the generator names an nn_k, the
    # config has none and the mixer refuses to be built
    no_k = resolved(compose("generate", ["generator=mimicgen", "task=stack_three", "scene=ours", "selection=ours",
                                         "method=skillmix_nearest", "generation=pool_unmix"]))
    assert no_k["method"]["mixing"]["candidates"] == {"type": "nearest", "k": None}
    from tmg.generation.method.skillmix import build_candidates
    with pytest.raises(ValueError, match="candidates.k"):
        build_candidates(no_k["method"]["mixing"]["candidates"])


@pytest.mark.parametrize("generator, task", [("softmimicgen", "rope"), ("softmimicgen", "towel"), ("softmimicgen", "jenga"),
                                             ("dexmimicgen", "microwave"), ("dexmimicgen", "bottle_door"), ("dexmimicgen", "pick_place")])
def test_skillmix_nearest_of_the_isaac_lab_generators_takes_k_from_the_generator(monkeypatch, tmp_path, generator, task):
    """SoftMimicGen and DexMimicGen keep their official source selection under selection=ours, so method=skillmix_nearest
    reads k from the generator file (``selection_nn_k``, the official nn_k), ranks with the official strategy at run time,
    and has its rule file and randmix pools next to those of skillmix; the fit reads the unmix pool both methods share."""
    from tmg.generation.base import apply_method_overrides

    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    args = [f"generator={generator}", f"task={task}", "scene=ours", "selection=ours", "method=skillmix_nearest"]
    cfg = resolved(compose("generate", [*args, "generation=pool_isaac"]))
    mixing = cfg["method"]["mixing"]
    assert cfg["generator"]["selection_nn_k"] == 3 and mixing["candidates"] == {"type": "nearest", "k": 3}
    assert mixing["coefficients"] == f"{generator}/skillmix_nearest/{task}" and mixing["randmix_method"] == "skillmix_nearest_randmix"
    assert cfg["output"].endswith(f"/{task}/ours/ours/skillmix_nearest/pool_isaac")
    randmix = resolved(compose("generate", [*args, "generation=pool_unmix", "generation.name=pool_randmix",
                                            "method.mixing.rule=randmix", "method.name=skillmix_nearest_randmix"]))
    assert randmix["output"].endswith(f"/{task}/ours/ours/skillmix_nearest_randmix/pool_randmix")
    fit = resolved(compose("fit_coefficients", [f"generator={generator}", f"task={task}", "scene=ours", "selection=ours",
                                                f"rule={generator}/skillmix_nearest/{task}", "randmix_method=skillmix_nearest_randmix"]))
    assert [p.split("/pools/")[1] for p in fit["randmix_pools"]] == [f"{generator}/{task}/ours/ours/skillmix_nearest_randmix/pool_randmix"]
    assert [p.split("/pools/")[1] for p in fit["unmix_pools"]] == [f"{generator}/{task}/ours/ours/none/pool_unmix"]
    # the generator's overrides reach both method names: the GR1 hands' closure events, as for skillmix
    plain = resolved(compose("generate", [f"generator={generator}", f"task={task}", "scene=ours", "selection=ours",
                                          "method=skillmix", "generation=pool_isaac"]))
    events = apply_method_overrides(plain["method"], plain["generator"])["mixing"].get("gripper_events")
    for made in (cfg, randmix):
        merged = apply_method_overrides(made["method"], made["generator"])["mixing"]
        assert merged.get("gripper_events") == events
        assert merged["candidates"] == {"type": "nearest", "k": 3, "ties": "include"}     # tied sources are all candidates
    assert (events is not None) == (generator == "dexmimicgen")
    assert "candidates" not in plain["method"]["mixing"]              # method skillmix is unchanged (chunk identities)


def test_fit_pools_take_their_chunk_size_from_the_generator(monkeypatch, tmp_path):
    """The SkillMix fit pools (generation=pool_unmix) have chunks of 50 attempts, CP-Gen's 25 (the pools of the committed
    rules), without an override on the command line."""
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    sizes = {g: resolved(compose("generate", [f"generator={g}", f"task={t}", "scene=ours", "selection=ours",
                                              "generation=pool_unmix"]))["generation"]
             for g, t in (("mimicgen", "square"), ("cpgen", "coffee"))}
    assert (sizes["mimicgen"]["attempts"], sizes["mimicgen"]["chunk"]) == (2000, 50)
    assert (sizes["cpgen"]["attempts"], sizes["cpgen"]["chunk"]) == (2000, 25)
