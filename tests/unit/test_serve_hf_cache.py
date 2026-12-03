"""HF_HOME_DIR: the policy server reads a host Hugging Face cache offline and read-only (π0.5's gated PaliGemma tokenizer
where the serving container has no token); unset, the commands are what they were. Dry runs and a stand-in ``make``,
nothing is started."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("make") is None or shutil.which("bash") is None, reason="make and bash needed")
OFFLINE = ("HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1")


def dry_run(*args):
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "HF_HOME_DIR", "CLUSTER", "ISAAC_GPU")}
    return subprocess.run(["make", "-n", "-C", str(REPO), *args], env=env, capture_output=True, text=True, check=True).stdout


def serve(cluster, *more):
    out = dry_run("serve-detached", f"CLUSTER={cluster}", "CKPT=/data/runs/r/checkpoints/100", "PORT=9100", *more)
    return [line for line in out.splitlines() if "serve checkpoint=" in line or "serve-start" in line or "test -d" in line]


def test_docker_server_mounts_the_cache_read_only_and_goes_offline(tmp_path):
    plain = "\n".join(serve("local"))
    assert "/hf" not in plain and "OFFLINE" not in plain and "HF_HOME" not in plain       # unchanged without the variable
    lines = serve("local", f"HF_HOME_DIR={tmp_path}")
    cached = "\n".join(lines)
    assert lines[0].startswith(f'test -d "{tmp_path}"')                                   # checked before anything starts
    assert f"-v {tmp_path}:/hf:ro" in cached and "-e HF_HOME=/hf" in cached and all(f"-e {v}" in cached for v in OFFLINE)
    assert "TOKEN" not in cached.upper().replace("TOKENIZER", "")                         # no token reaches the server


def test_singularity_server_binds_the_cache_read_only_and_goes_offline(tmp_path):
    plain = "\n".join(serve("a100"))
    assert "HF_HOME=/data/.cache/huggingface" in plain and ":/hf:ro" not in plain and "OFFLINE" not in plain
    cached = "\n".join(serve("a100", f"HF_HOME_DIR={tmp_path}"))
    assert f"-B {tmp_path}:/hf:ro" in cached and "HF_HOME=/hf,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1" in cached
    assert "/data/.cache/huggingface" not in cached and "TOKEN" not in cached.upper()


def test_native_server_gets_the_cache_in_its_environment(tmp_path):
    plain = "\n".join(serve("kakao"))
    assert "HF_HOME" not in plain and "OFFLINE" not in plain
    cached = "\n".join(serve("kakao", f"HF_HOME_DIR={tmp_path}"))
    assert f"env HF_HOME={tmp_path} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3" in cached


def test_a_cache_that_is_not_a_folder_stops_the_server_start(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "CLUSTER")}
    done = subprocess.run(["make", "-s", "-C", str(REPO), "serve-detached", "CLUSTER=local", "CKPT=/data/x",
                           f"HF_HOME_DIR={tmp_path / 'missing'}"], env=env, capture_output=True, text=True)
    assert done.returncode != 0 and "is not a folder" in done.stdout + done.stderr


@pytest.mark.parametrize("target", ["validate", "evaluate"])
def test_validate_and_evaluate_hand_the_cache_to_the_evaluation_script(tmp_path, target):
    out = dry_run(target, "CLUSTER=local", "RUN=/r", "CKPT=/c", "TASK=square", f"HF_HOME_DIR={tmp_path}")
    assert f"HF_HOME_DIR={tmp_path} " in out and "evaluate_checkpoint.sh" in out
    assert "HF_HOME_DIR= " in dry_run(target, "CLUSTER=local", "RUN=/r", "CKPT=/c", "TASK=square")


@pytest.mark.parametrize("cache", [None, "set"])
def test_the_evaluation_script_starts_every_server_with_the_cache(tmp_path, cache):
    """scripts/evaluate_checkpoint.sh with a stand-in make: each serve-detached call carries HF_HOME_DIR (empty when unset)."""
    calls = tmp_path / "calls"
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "make").write_text(f"#!/bin/sh\necho \"$*\" >> '{calls}'\ncase \"$*\" in *print-data-root*|*print-runtime-data-root*) "
                                 f"echo /data ;; esac\nexit 0\n")
    (binary / "make").chmod(0o755)
    run = tmp_path / "run"
    (run / "checkpoints" / "100").mkdir(parents=True)
    (run / "checkpoints" / "100" / "checkpoint.json").write_text("{}")
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "HF_HOME_DIR", "ISAAC_GPU")}
    env.update(PATH=f"{binary}:{env['PATH']}", RUN=str(run), TASK="square", SHARDS="2", PORT="9200", SPLIT="test")
    if cache:
        env["HF_HOME_DIR"] = str(tmp_path / "hf")
    done = subprocess.run(["bash", str(REPO / "scripts" / "evaluate_checkpoint.sh")], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    starts = [c for c in calls.read_text().splitlines() if c.split()[3:4] == ["serve-detached"]]
    assert len(starts) == 2
    assert all(c.endswith(f"HF_HOME_DIR={tmp_path / 'hf'}" if cache else "HF_HOME_DIR=") for c in starts)
