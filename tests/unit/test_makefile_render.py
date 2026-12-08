"""RENDER of the robosuite and CP-Gen images (Makefile dry runs, nothing executes): egl by default, mesa as an option for
policies trained on Mesa datasets (made before 2026-11-22), which are evaluated with the renderer they were trained on."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")


def dry_run(*args, check=True):
    env = {k: v for k, v in os.environ.items() if k not in ("RENDER", "CLUSTER", "MAKEFLAGS", "CUDA_VISIBLE_DEVICES")}
    return subprocess.run(["make", "-n", "-C", str(REPO), *args], env=env, capture_output=True, text=True, check=check)


def test_eval_renders_with_egl_by_default_and_with_mesa_when_asked():
    egl = dry_run("eval", "CLUSTER=isaac", "GENERATOR=cpgen", "IMAGE=cpgen", "CUDA_VISIBLE_DEVICES=3").stdout
    assert "TMG_RENDER=egl" in egl and "MUJOCO_EGL_DEVICE_ID=3" in egl
    mesa = dry_run("eval", "CLUSTER=isaac", "GENERATOR=cpgen", "IMAGE=cpgen", "RENDER=mesa", "CUDA_VISIBLE_DEVICES=3").stdout
    assert "TMG_RENDER=mesa" in mesa and "MUJOCO_EGL_DEVICE_ID" not in mesa    # docker: Mesa finds its software device
    a100 = dry_run("eval", "CLUSTER=a100", "GENERATOR=cpgen", "IMAGE=cpgen", "RENDER=mesa").stdout
    assert "TMG_RENDER=mesa" in a100 and "MUJOCO_EGL_DEVICE_ID=8" in a100       # Singularity: Mesa's device after the 8 GPUs


def test_another_renderer_is_refused():
    out = dry_run("eval", "CLUSTER=isaac", "GENERATOR=cpgen", "IMAGE=cpgen", "RENDER=opengl", check=False)
    assert out.returncode != 0 and "RENDER must be egl or mesa" in out.stderr
