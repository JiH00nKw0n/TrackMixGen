"""A variant of a run: run_tag (a suffix of the run's policy folder) and instruction_file (the task's language prompt of
π0/π0.5 replaced in training and evaluation), and the Makefile passing them (RUN_TAG, INSTRUCTION_FILE; dry runs)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tmg.config import compose, resolved

REPO = Path(__file__).resolve().parents[2]
BASE = ["generator=cpgen", "task=mug_cleanup", "scene=ours", "selection=ours", "method=skillmix", "generation=hub_rerender",
        "observation=image_highres", "policy=pi05", "seed=202601"]
PROMPT = "Open the drawer, grasp the mug, lift it, place it standing upright in the drawer, and close the drawer."


def test_defaults_are_unchanged():
    plain = resolved(compose("train", BASE))
    assert plain["output"].endswith("/image_highres/pi05/seed202601") and plain["run_tag"] == ""
    assert plain["task"]["instruction"] == "Open the drawer, put the mug inside upright, and close the drawer."


def test_run_tag_and_instruction_file(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(PROMPT + "\n")
    for command in ("train", "select_checkpoint"):
        plain = resolved(compose(command, [*BASE, "run_tag=_promptC", f"instruction_file={prompt}"]))
        assert plain["output"].endswith("/image_highres/pi05_promptC/seed202601")
        assert plain["task"]["instruction"] == PROMPT and plain["instruction_file"] == str(prompt)
    ev = resolved(compose("eval", ["generator=cpgen", "task=mug_cleanup", "scene=ours", "observation=image_highres",
                                   "checkpoint=/x", f"instruction_file={prompt}"]))
    assert ev["task"]["instruction"] == PROMPT
    (tmp_path / "empty.txt").write_text("  \n")
    with pytest.raises(ValueError, match="empty"):
        resolved(compose("train", [*BASE, f"instruction_file={tmp_path / 'empty.txt'}"]))
    with pytest.raises(FileNotFoundError):
        resolved(compose("train", [*BASE, f"instruction_file={tmp_path / 'missing.txt'}"]))


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_makefile_passes_the_variant():
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "RUN_TAG", "INSTRUCTION_FILE", "CLUSTER")}

    def dry(*args):
        return subprocess.run(["make", "-n", "-C", str(REPO), *args], env=env, capture_output=True, text=True, check=True).stdout

    common = ["GENERATOR=cpgen", "TASK=mug_cleanup", "POLICY=pi05"]
    for target in ("train", "select-checkpoint"):
        assert "run_tag=" not in dry(target, *common) and "instruction_file=" not in dry(target, *common)
        out = dry(target, *common, "RUN_TAG=_promptC", "INSTRUCTION_FILE=/p/prompt.txt")
        assert "run_tag=_promptC" in out and "instruction_file=/p/prompt.txt" in out
    assert "instruction_file=/p/prompt.txt" in dry("eval", *common, "INSTRUCTION_FILE=/p/prompt.txt")
    assert "instruction_file=" not in dry("eval", *common)
