"""Publishing the baseline datasets without a network or a simulator: the re-render configs of the three baselines and a
curated (tagged) file as the re-render source, the dataset checks (``tmg.data.dataset_check``) on small synthetic files,
and the uploader (``tmg.data.publish``) against a stand-in for the Hugging Face API."""
import json
import re
import types
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from tests.unit.test_rerender import make_source
from tests.unit.test_rerender import run as rerender
from tmg import CONFIGS_ROOT
from tmg.config import compose, dump_yaml, resolved
from tmg.core.io_json import read_json, write_json
from tmg.data import dataset_check as dc
from tmg.data import publish as pub
from tmg.data.union import PART_ATTR, PART_DEMO_ATTR, UNION_ATTR, write_subset

SMALL, LARGE = 16, 32            # stand-ins for 84 and 224
KEPT = ["demo_1", "demo_3", "demo_4"]
CARDS = sorted((CONFIGS_ROOT / "publish").glob("*.yaml"))
FORBIDDEN = ("softmax", "sparsemax", "skillmix")


# re-render configs ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("generation", "method", "source", "repo"), [
    ("hub_mininter_highres", "mininter", "mininter/pool_robosuite_image/image/n1000_seed0.hdf5", "Mayfull/Mimicgen-mininter-highresolution"),
    ("hub_deminf_highres", "none", "none/union_topup/image/n1000_seed0_deminf_c1500.hdf5", "Mayfull/Mimicgen-deminf-highresolution"),
    ("hub_demo_score_highres", "none", "none/union_topup/image/n1000_seed0_demo_score_c1500.hdf5", "Mayfull/Mimicgen-demoscore-highresolution"),
])
def test_the_baseline_datasets_are_rendered_again_from_their_own_files(generation, method, source, repo, tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    choices = ["task=coffee", f"method={method}", f"generation={generation}"]
    plain = resolved(compose("rerender", choices))
    cond = f"{tmp_path}/datasets/mimicgen/coffee/ours/official"
    assert plain["source"] == f"{cond}/{source}"
    assert plain["output"] == f"{cond}/{method}/{generation}/image_highres/n1000_seed0.hdf5"      # no tag: its own generation name
    assert plain["observation"]["image_size"] == [224, 224] and plain["renderer"] == "egl" and plain["verify"]["demos"] is None
    fetched = resolved(compose("dataset", [*choices, "observation=image_highres"]))               # the same path, fetched elsewhere
    hub = fetched["generation"]["hub"]
    assert fetched["output"] == plain["output"] and (hub["repo_id"], hub["filename"]) == (repo, "coffee.hdf5")
    assert hub["made_with"] == {"generator": "mimicgen", "scene": "ours", "selection": "official", "method": method,
                                "observation": "image_highres"}


def test_a_generation_without_a_tag_keeps_its_source_name(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_DATA_ROOT", str(tmp_path))
    assert resolved(compose("rerender", ["task=coffee"]))["source"].endswith("/none/hub_baseline/image/n1000_seed0.hdf5")


# synthetic files --------------------------------------------------------------------------------------------------------
def make_union(path: Path, demos: int = 5) -> Path:
    """A union file: rendered demos (``make_source``) with the origin attributes of ``tmg.data.union``."""
    make_source(path, demos=demos, size=(SMALL, SMALL))
    with h5py.File(path, "r+") as f:
        f["data"].attrs[UNION_ATTR] = json.dumps({"parts": [{"name": "existing"}, {"name": "topup"}]})
        for j in range(demos):
            demo = f["data"][f"demo_{j}"]
            demo.attrs[PART_ATTR], demo.attrs[PART_DEMO_ATTR] = ("existing", f"demo_{j}") if j < 3 else ("topup", f"demo_{j - 3}")
            demo.attrs["attempt"] = 2 * j
    return path


@pytest.fixture
def files(tmp_path):
    """The union, the curated file kept from it (tagged name) and its re-render at the larger size."""
    union = make_union(tmp_path / "union_topup" / "n5_seed0.hdf5")
    curated = tmp_path / "union_topup" / "n3_seed0_deminf_c5.hdf5"
    write_subset(curated, union, KEPT, {"curation": "deminf"})
    highres = tmp_path / "hub_deminf_highres" / "n3_seed0.hdf5"
    rerender(curated, highres, image_size=(LARGE, LARGE))
    return types.SimpleNamespace(union=union, curated=curated, highres=highres, tmp=tmp_path)


def check(*argv) -> tuple[int, dict]:
    out = Path(argv[argv.index("--file") + 1]).with_suffix(".check.json")
    code = dc.main([*map(str, argv), "--out", str(out)])
    return code, read_json(out)


def failed(report: dict) -> list[str]:
    return [name for name, c in report["checks"].items() if not c["ok"]]


# the re-render of a curated file --------------------------------------------------------------------------------------
def test_a_curated_file_is_a_rerender_source_and_keeps_the_origin_of_every_demo(files):
    with h5py.File(files.highres, "r") as f, h5py.File(files.curated, "r") as c:
        data = f["data"]
        assert [data[f"demo_{j}"].attrs["union_demo"] for j in range(3)] == KEPT
        assert [data[f"demo_{j}"].attrs[PART_ATTR] for j in range(3)] == ["existing", "topup", "topup"]
        assert data.attrs["curation"] == "deminf" and data.attrs[UNION_ATTR] == c["data"].attrs[UNION_ATTR]
        assert data["demo_0"]["obs"]["agentview_image"].shape[1:] == (LARGE, LARGE, 3)
        assert np.array_equal(data["demo_2"]["actions"][()], c["data"]["demo_2"]["actions"][()])
        record = json.loads(data.attrs["rerender"])
    assert record["source"]["file"] == "n3_seed0_deminf_c5.hdf5" and record["verification"]["demos"] == 3


# the curated check ----------------------------------------------------------------------------------------------------
def test_the_curated_check_passes_on_both_resolutions(files, capsys):
    code, report = check("curated", "--file", files.curated, "--resolution", SMALL, "--demos", 3, "--trace", "union", "--union", files.union)
    assert code == 0 and report["ok"] and set(report["checks"]) == {"demos", "trace", "model_file", "images"}
    assert report["checks"]["trace"]["traced"] == 3 and report["checks"]["trace"]["candidates"] == 5
    code, report = check("curated", "--file", files.highres, "--resolution", LARGE, "--demos", 3, "--trace", "union", "--union", files.union,
                         "--source", files.curated, "--renderer", "egl")
    assert code == 0 and report["ok"], failed(report)
    assert {"equal_except_images", "record_source_md5", "verified_every_demo", "env_args_camera_size"} <= set(report["checks"])
    assert "[dataset_check] curated OK" in capsys.readouterr().out


def test_the_curated_check_names_what_is_wrong(files):
    base = ["curated", "--file", files.curated, "--trace", "union"]
    code, report = check(*base, "--resolution", SMALL, "--demos", 4)
    assert code == 1 and failed(report) == ["demos"]
    code, report = check(*base, "--resolution", LARGE, "--demos", 3)                       # the 84 file passed off as the 224 one
    assert code == 1 and failed(report) == ["images"] and report["checks"]["images"]["count"] == 6
    with h5py.File(files.curated, "r+") as f:
        del f["data"]["demo_0"].attrs["model_file"]
        del f["data"]["demo_1"].attrs["union_demo"]
        f["data"]["demo_2"].attrs["part_demo"] = "demo_0"                                  # the union says topup/demo_1
    code, report = check(*base, "--resolution", SMALL, "--demos", 3, "--union", files.union)
    assert code == 1 and failed(report) == ["trace", "model_file"]
    trace = report["checks"]["trace"]
    assert trace["missing"] == ["demo_1"] and len(trace["not_in_union"]) == 1 and "demo_2" in trace["not_in_union"][0]
    assert report["checks"]["model_file"]["missing"] == ["demo_0"]


def test_a_candidate_kept_twice_and_another_unions_record_are_refused(files):
    with h5py.File(files.curated, "r+") as f:
        f["data"]["demo_1"].attrs["union_demo"] = "demo_1"
        f["data"]["demo_1"].attrs["part_demo"] = "demo_1"
        f["data"]["demo_1"].attrs["part"] = "existing"
    code, report = check("curated", "--file", files.curated, "--resolution", SMALL, "--demos", 3, "--trace", "union")
    assert code == 1 and failed(report) == ["trace"] and "demo_1/existing/demo_1" in report["checks"]["trace"]["repeated"][0]
    other = make_union(files.tmp / "other" / "n5_seed0.hdf5")
    with h5py.File(other, "r+") as f:
        f["data"].attrs[UNION_ATTR] = json.dumps({"parts": [{"name": "another"}]})
    code, report = check("curated", "--file", files.highres, "--resolution", LARGE, "--demos", 3, "--trace", "union", "--union", other)
    assert code == 1 and report["checks"]["trace"]["same_parts_record"] is False


def test_a_rerendered_file_must_equal_its_source_except_the_images(files):
    with h5py.File(files.highres, "r+") as f:
        f["data"]["demo_1"]["actions"][0, 0] += 1.0
    code, report = check("curated", "--file", files.highres, "--resolution", LARGE, "--demos", 3, "--trace", "union",
                         "--source", files.curated, "--renderer", "egl")
    assert code == 1 and failed(report) == ["equal_except_images"]
    assert report["checks"]["equal_except_images"]["problems"] == ["demo_1/actions: values differ"]
    code, report = check("rerender", "--file", files.highres, "--source", files.union, "--resolution", LARGE, "--demos", 3, "--renderer", "mesa")
    assert code == 1 and {"equal_except_images", "record_source_md5", "record_size_renderer"} <= set(failed(report))


def test_a_dataset_of_its_own_pool_traces_to_chunk_and_attempt(tmp_path):
    """MinInter: the dataset of a pool; its demos carry ``chunk`` and ``attempt``. The ``pool`` mode reads the pool folder."""
    path = make_source(tmp_path / "n4_seed0.hdf5", demos=4, size=(SMALL, SMALL))
    code, report = check("curated", "--file", path, "--resolution", SMALL, "--demos", 4, "--trace", "pool")
    assert code == 1 and report["checks"]["trace"]["missing"] == ["demo_0", "demo_1", "demo_2", "demo_3"]       # no attempt stored
    with h5py.File(path, "r+") as f:
        for j in range(4):
            f["data"][f"demo_{j}"].attrs["attempt"] = j // 2                              # demos 0, 1 and 2, 3 from one attempt each
    code, report = check("curated", "--file", path, "--resolution", SMALL, "--demos", 4, "--trace", "pool")
    assert code == 1 and len(report["checks"]["trace"]["repeated"]) == 2
    with h5py.File(path, "r+") as f:
        for j in range(4):
            f["data"][f"demo_{j}"].attrs["attempt"] = j
    assert check("curated", "--file", path, "--resolution", SMALL, "--demos", 4, "--trace", "pool")[0] == 0
    code, report = check("curated", "--file", path, "--resolution", SMALL, "--demos", 4, "--trace", "pool", "--union", path)
    assert code == 1 and report["checks"]["trace"]["problem"] == "--union needs --trace union"
    pool = tmp_path / "pool"
    dump_yaml({"cluster": {"render": "egl"}, "selection": {"name": "official"}, "method": {"name": "mininter"}}, pool / "resolved_config.yaml")
    write_json(pool / "DONE.json", {"attempts": 10, "successes": 4, "plan": [{"seed": 1}, {"seed": 2}]})
    args = ["pool", "--file", path, "--pool", pool, "--resolution", SMALL, "--demos", 4, "--renderer", "egl", "--selection", "official"]
    assert check(*args, "--method", "mininter", "--first-chunk-seed", 1)[0] == 0
    code, report = check(*args, "--method", "none", "--first-chunk-seed", 1)
    assert code == 1 and failed(report) == ["pool"]


# the uploader ---------------------------------------------------------------------------------------------------------
TOKEN = "hf_secret_value_of_the_test"


class FakeHub:
    """Stand-in for ``huggingface_hub.HfApi``: repositories are dicts of ``{path: bytes}`` in memory."""

    def __init__(self, repos=None, private=(), corrupt=False):
        self.repos = {k: dict(v) for k, v in (repos or {}).items()}
        self.private, self.corrupt, self.calls = set(private), corrupt, []

    def repo_exists(self, repo_id, *, repo_type):
        return repo_id in self.repos

    def create_repo(self, repo_id, *, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, repo_type, private))
        self.repos[repo_id] = {}

    def repo_info(self, repo_id, *, repo_type):
        return types.SimpleNamespace(private=repo_id in self.private)

    def list_repo_tree(self, repo_id, *, repo_type):
        return [types.SimpleNamespace(path=p) for p in self.repos[repo_id]]

    def get_paths_info(self, repo_id, paths, *, repo_type):
        import hashlib

        return [types.SimpleNamespace(path=p, size=len(self.repos[repo_id][p]),
                                      lfs={"sha256": hashlib.sha256(self.repos[repo_id][p]).hexdigest()})
                for p in paths if p in self.repos[repo_id]]

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        content = path_or_fileobj if isinstance(path_or_fileobj, bytes) else Path(path_or_fileobj).read_bytes()
        if self.corrupt and path_in_repo.endswith(".hdf5"):
            content = content[:-1]
        self.calls.append(("upload_file", repo_id, path_in_repo, commit_message))
        self.repos[repo_id][path_in_repo] = content
        return types.SimpleNamespace(oid="abc123")

    def hf_hub_download(self, repo_id, filename, *, repo_type, local_dir):
        path = Path(local_dir) / filename
        path.write_bytes(self.repos[repo_id][filename])
        return str(path)


@pytest.fixture
def upload(tmp_path):
    """``upload(hub, task=..., ...)`` runs the command line on a small dataset file with ``hub`` as the API."""
    env = tmp_path / ".env"
    env.write_text(f"OTHER=1\nexport HF_TOKEN=\"{TOKEN}\"\n")
    card = tmp_path / "card.yaml"
    card.write_text(yaml.safe_dump({"title": "Datasets of a baseline", "summary": "One file per task.", "method": "The baseline rule.",
                                    "source": "Candidates of the official dataset.", "frontmatter": {"tags": ["mimicgen"]},
                                    "images": {SMALL: "Small frames.", LARGE: "Large frames."}, "forbidden_words": list(FORBIDDEN)}))
    tokens = []

    def run(hub, *, task="coffee", repo="owner/Baseline", resolution=SMALL, size=SMALL, sidecar_text=None, extra=(), card_file=card):
        file = make_source(tmp_path / f"{task}_{size}" / "n3_seed0_deminf_c5.hdf5", demos=3, size=(size, size))
        sidecar = file.with_name("n3_seed0_deminf_c5.DATASET.json")
        sidecar.write_text(sidecar_text or json.dumps({"path": str(file), "demos": 3}))

        def factory(token):
            tokens.append(token)
            return hub

        code = pub.main(["--repo-id", repo, "--resolution", str(resolution), "--task", task, "--file", str(file), "--sidecar", str(sidecar),
                         "--card", str(card_file), "--env-file", str(env), "--state-dir", str(tmp_path / "state"), *extra],
                        hub_factory=factory)
        return code, file

    run.tokens, run.tmp, run.card = tokens, tmp_path, card
    return run


def test_the_first_upload_creates_a_public_repository_with_the_file_its_sidecar_and_a_readme(upload, capsys):
    hub = FakeHub()
    code, file = upload(hub)
    assert code == 0 and upload.tokens == [TOKEN]
    assert hub.calls[0] == ("create_repo", "owner/Baseline", "dataset", False)                     # public
    assert [c[2] for c in hub.calls[1:]] == ["coffee.hdf5", "coffee.DATASET.json", "README.md"]    # one <task>.hdf5 at the root
    repo = hub.repos["owner/Baseline"]
    assert repo["coffee.hdf5"] == file.read_bytes()
    readme = repo["README.md"].decode()
    assert readme.startswith("---\ntags:\n- mimicgen\n---\n\n# Datasets of a baseline\n") and "Small frames." in readme
    assert "The baseline rule." in readme and "Candidates of the official dataset." in readme and "Large frames." not in readme
    assert f"| coffee | `coffee.hdf5` | 3 | {SMALL}x{SMALL} | {file.stat().st_size} | `{pub.file_sha256(file)}` |" in readme
    state = read_json(upload.tmp / "state" / f"coffee.upload_{SMALL}.json")
    assert state["ok"] and state["repo_created"] and state["remote_sha256"] == state["sha256"] and state["sidecar_uploaded"]
    out = capsys.readouterr()
    assert "created as a public dataset repository" in out.out and "equal the local file" in out.out
    assert TOKEN not in out.out + out.err and TOKEN not in json.dumps(state) and TOKEN not in readme


def test_a_later_upload_keeps_the_other_tasks_rows_and_the_repositorys_layout(upload):
    hub = FakeHub()
    upload(hub)
    first = hub.repos["owner/Baseline"]["README.md"].decode()
    del hub.repos["owner/Baseline"]["coffee.DATASET.json"]            # a repository that keeps no sidecars
    code, _ = upload(hub, task="square")
    readme = hub.repos["owner/Baseline"]["README.md"].decode()
    rows = pub.parse_rows(readme)
    assert code == 0 and sorted(rows) == ["coffee", "square"] and rows["coffee"] == pub.parse_rows(first)["coffee"]
    assert "square.DATASET.json" not in hub.repos["owner/Baseline"] and not any(c[0] == "create_repo" for c in hub.calls[4:])
    upload(hub, task="square", extra=["--sidecars", "always"])
    assert "square.DATASET.json" in hub.repos["owner/Baseline"] and sorted(pub.parse_rows(hub.repos["owner/Baseline"]["README.md"].decode())) == ["coffee", "square"]
    private = FakeHub(repos={"owner/Baseline": {}}, private={"owner/Baseline"})
    assert upload(private)[0] == 0 and not any(c[0] == "create_repo" for c in private.calls)        # used as it is
    assert read_json(upload.tmp / "state" / f"coffee.upload_{SMALL}.json")["repo_private"] is True


def test_a_file_that_arrives_with_other_bytes_fails_and_leaves_the_readme_alone(upload, capsys):
    hub = FakeHub(corrupt=True)
    code, _ = upload(hub)
    assert code == 1 and sorted(hub.repos["owner/Baseline"]) == ["coffee.hdf5"]
    state = read_json(upload.tmp / "state" / f"coffee.upload_{SMALL}.json")
    assert not state["ok"] and state["remote_bytes"] == state["bytes"] - 1 and not state["readme_updated"]
    assert "DIFFER from the local file" in capsys.readouterr().out


def test_nothing_is_sent_when_a_local_check_fails(upload, capsys):
    hub = FakeHub()
    assert upload(hub, resolution=LARGE)[0] == 2                                                   # the file holds the small frames
    assert f"holds camera frames of [({SMALL}, {SMALL})], the command says resolution {LARGE}" in capsys.readouterr().err
    card = yaml.safe_load(upload.card.read_text())
    named = upload.tmp / "named.yaml"
    named.write_text(yaml.safe_dump({**card, "method": "Unlike the SkillMix rule, ..."}))
    assert upload(hub, card_file=named)[0] == 2 and "forbidden words ['skillmix']" in capsys.readouterr().err
    incomplete = upload.tmp / "incomplete.yaml"
    incomplete.write_text(yaml.safe_dump({k: v for k, v in card.items() if k != "forbidden_words"}))
    assert upload(hub, card_file=incomplete)[0] == 2 and "lacks ['forbidden_words']" in capsys.readouterr().err
    assert hub.calls == [] and hub.repos == {}
    assert upload(hub, sidecar_text='{"pool": "/data/pools/x/skillmix/softmax_rule"}')[0] == 2    # the repository exists now, empty
    assert "sidecar" in (err := capsys.readouterr().err) and "['softmax', 'skillmix']" in err and hub.repos == {"owner/Baseline": {}}
    assert upload(hub, sidecar_text='{"pool": "/data/pools/x/skillmix"}', extra=["--sidecars", "never"])[0] == 0
    assert sorted(hub.repos["owner/Baseline"]) == ["README.md", "coffee.hdf5"]
    env = upload.tmp / "empty.env"
    env.write_text("HF_TOKEN=\n")
    with pytest.raises(pub.PublishError, match="no HF_TOKEN line in .*empty.env"):
        pub.read_token(env)


def test_a_readme_written_by_hand_is_replaced_only_on_request(upload, capsys):
    hub = FakeHub(repos={"owner/Baseline": {"README.md": b"# Written by hand\n"}})
    assert upload(hub)[0] == 2 and "pass --replace-readme" in capsys.readouterr().err
    assert hub.repos["owner/Baseline"] == {"README.md": b"# Written by hand\n"}                     # nothing was uploaded
    assert upload(hub, extra=["--replace-readme"])[0] == 0
    assert sorted(pub.parse_rows(hub.repos["owner/Baseline"]["README.md"].decode())) == ["coffee"]


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.stem)
def test_the_shipped_cards_describe_only_the_baseline_and_its_source(card):
    loaded = pub.Card.load(card)
    assert {w.lower() for w in loaded.forbidden_words} >= set(FORBIDDEN)
    assert 84 in loaded.images and set(loaded.images) <= {84, 224}      # the source-subset cards ship 84x84 only
    for resolution in sorted(loaded.images):
        readme = pub.render_readme(loaded, resolution, {"coffee": ("coffee", "coffee.hdf5", "1000", "84x84", "1", "0" * 64)})
        assert not pub.forbidden_in(readme, FORBIDDEN) and "## Method" in readme and "## Source data" in readme
        assert not re.search(r"et al|arxiv|\b(19|20)\d\d\b|\bEq\.", readme, re.IGNORECASE)      # no citation: the method by its name only
        assert pub.parse_rows(readme) == {"coffee": ("coffee", "coffee.hdf5", "1000", "84x84", "1", "0" * 64)}

