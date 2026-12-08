#!/usr/bin/env python3
"""Run an installed tmg environment without a container; manage only owned policy servers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NVIDIA_EGL_VENDOR = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"   # the host driver's EGL vendor file (libglvnd)


def runtime_environment(image: str, data_root: str) -> tuple[Path, dict[str, str]]:
    """Return an environment's interpreter and process-local paths, without changing the host."""
    if image == "isaaclab-dex":
        raise ValueError("native runtime: 'isaaclab-dex' now means the AutoData stack (Isaac Lab 3.0 with Arena, see "
                         "docker/isaaclab-dex.Dockerfile); scripts/bootstrap_native.py has no stage for it yet, run the docker image")
    if image not in {"isaaclab-soft", "train", "robosuite", "cpgen"}:
        raise ValueError(f"native runtime does not support {image!r}")
    root = Path(os.environ.get("TMG_NATIVE_ROOT") or "~/.local/share/tmg-native").expanduser().resolve()
    venv = root / "envs" / image
    python = venv / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Run scripts/bootstrap_native.py {image} first: {python}")
    env = dict(os.environ)
    env.update(TMG_DATA_ROOT=str(Path(data_root).resolve()), TMG_IMAGE=f"native/{image}",
               VIRTUAL_ENV=str(venv), PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1")
    env["PATH"] = f"{venv / 'bin'}:{root / 'tools/usr/bin'}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(REPO) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HOME", str(Path(data_root) / ".cache/huggingface"))
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    graphics = root / "graphics/environment.json"
    if graphics.is_file():
        additions = json.loads(graphics.read_text())
        for key, value in additions.items():
            if key == "LD_LIBRARY_PATH" and env.get(key):
                value += ":" + env[key]
            env[key] = value
    if image in {"robosuite", "cpgen"}:
        # kakao (2026-11-26): MuJoCo offscreen rendering through libglvnd from the sysgl conda env with NVIDIA's EGL vendor
        # of the host driver (EGL only, as in the containers); checkouts of the image under <root>/src/<image>
        sysgl = root / "envs/sysgl"
        env["LD_LIBRARY_PATH"] = f"{sysgl / 'lib'}" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = NVIDIA_EGL_VENDOR
        env["MUJOCO_GL"] = env["PYOPENGL_PLATFORM"] = "egl"
        env["TMG_MIMICGEN_SRC"] = str(root / "src" / image / "mimicgen")
        if image == "cpgen":
            env["TMG_CPGEN_SRC"] = str(root / "src/cpgen/cpgen")
            env.setdefault("PYTORCH3D_NO_EXTENSION", "1")
    if image.startswith("isaaclab"):
        env["TMG_ISAACLAB_SRC"] = str(root / "src" / image / "IsaacLab")
    if image == "isaaclab-soft":
        env["TMG_SOFTMIMICGEN_SRC"] = str(root / "src" / image / "SoftMimicGen")
    return python, env


def process_identity(pid: int):
    """Use Linux start ticks to reject stale or recycled PIDs."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text.rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def server_records(data_root: str, host: str | None = None) -> Path:
    """The folder of this host's server records: ``<data root>/native_servers/<host name>``.

    A record names a process by its PID and start ticks, which mean something only on the host that started it, and a
    server name is its port (``tmg-serve-<port>``). On a data root shared by several hosts (Kakao: one GPFS for both GPU
    nodes) one folder for all hosts let the second host's ``serve-start`` on the same port overwrite the first host's
    record; the first host's ``serve-stop`` then found a PID that was not its own and left its servers running
    (2026-12-01: six π0.5 servers stayed on each of two GPUs and the next trainings there ran out of memory).
    """
    return Path(data_root).resolve() / "native_servers" / (host or socket.gethostname())


def server(args):
    """Start or stop the exact process recorded for this server name on this host, under a file lock."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        raise ValueError("unsafe server name")
    folder = server_records(args.data_root)
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / f"{args.name}.json"
    with (folder / f"{args.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(record.read_text()) if record.exists() else None
        alive = (previous and previous.get("start_ticks") is not None
                 and process_identity(previous["pid"]) == previous["start_ticks"])
        if args.action == "serve-stop":
            if alive:
                os.killpg(previous["pid"], signal.SIGTERM)
                for _ in range(100):
                    if process_identity(previous["pid"]) is None:
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError("owned policy server did not exit; record preserved")
            if previous:
                previous["stopped_at"] = time.time()
                record.write_text(json.dumps(previous, indent=2))
            return
        if alive:
            raise RuntimeError(f"server already running: {record}")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))  # refuse a port owned by another process
        python, env = runtime_environment("train", args.data_root)
        command = [str(python), "-m", "tmg", "serve", f"checkpoint={args.checkpoint}",
                   "server.host=127.0.0.1", f"server.port={args.port}", *args.override]
        with (folder / f"{args.name}.log").open("ab") as log:
            proc = subprocess.Popen(command, env=env, cwd=REPO, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        ticks = process_identity(proc.pid)
        record.write_text(json.dumps({"pid": proc.pid, "start_ticks": ticks, "command": command,
                                     "started_at": time.time()}, indent=2))
        if ticks is None:
            raise RuntimeError(f"policy server exited at launch; see {folder / (args.name + '.log')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "python", "serve-start", "serve-stop"])
    parser.add_argument("--image", default="isaaclab-soft")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--name")
    parser.add_argument("--port", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--override", action="append", default=[], help="extra tmg serve override (repeatable)")
    args, rest = parser.parse_known_args()
    if args.action.startswith("serve-"):
        server(args)
    else:
        python, env = runtime_environment(args.image, args.data_root)
        rest = rest[1:] if rest[:1] == ["--"] else rest
        argv = [str(python)] + (["-m", "tmg"] if args.action == "run" else []) + rest
        os.execve(python, argv, env)


if __name__ == "__main__":
    main()
