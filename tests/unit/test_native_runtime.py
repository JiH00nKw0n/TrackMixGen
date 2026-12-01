"""Native dispatch must preserve host paths and never stop a server it did not start."""
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]


def test_native_make_dispatches_without_docker(tmp_path):
    root = tmp_path / "native"
    executable = root / "envs/isaaclab-soft/bin/python"
    executable.parent.mkdir(parents=True)
    output = tmp_path / "call.json"
    executable.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        f"open({str(output)!r},'w').write(json.dumps(dict(args=sys.argv[1:],data=os.environ['TMG_DATA_ROOT'],"
        "source=os.environ['TMG_ISAACLAB_SRC'],soft_source=os.environ['TMG_SOFTMIMICGEN_SRC'])))\n"
    )
    executable.chmod(0o755)
    data = tmp_path / "data"
    env = dict(os.environ, TMG_NATIVE_ROOT=str(root), TMG_DATA_ROOT=str(data))
    subprocess.run(["make", "-s", "sources", "CLUSTER=pod", "IMAGE=isaaclab-soft",
                    "GENERATOR=softmimicgen", "TASK=rope"], cwd=REPO, env=env, check=True)
    call = json.loads(output.read_text())
    assert call["args"] == ["-m", "tmg", "sources", "generator=softmimicgen", "task=rope"]
    assert call["data"] == str(data)
    assert call["source"] == str(root / "src/isaaclab-soft/IsaacLab")
    assert call["soft_source"] == str(root / "src/isaaclab-soft/SoftMimicGen")


def test_runtime_paths_keep_native_root_but_translate_containers(tmp_path):
    env = dict(os.environ, TMG_DATA_ROOT=str(tmp_path))
    for cluster, expected in [("pod", str(tmp_path)), ("ada", "/data")]:
        result = subprocess.check_output(["make", "-s", "print-runtime-data-root", f"CLUSTER={cluster}"],
                                         cwd=REPO, env=env, text=True)
        assert result.strip() == expected


def test_failed_server_start_does_not_stop_existing_server(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    calls = tmp_path / "calls"
    fake_make = binary / "make"
    fake_make.write_text(f'''#!/bin/sh
echo "$*" >> '{calls}'
case "$*" in
  *print-data-root*|*print-runtime-data-root*) echo '{tmp_path}/data' ;;
  *serve-detached*) exit 1 ;;
esac
''')
    fake_make.chmod(0o755)
    env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}", RUN=f"{tmp_path}/data/run/seed202601",
               CKPT=f"{tmp_path}/data/run/seed202601/checkpoints/0010000", TASK="rope", CLUSTER="pod")
    result = subprocess.run(["bash", "scripts/evaluate_checkpoint.sh"], cwd=REPO, env=env,
                            capture_output=True, check=False)
    assert result.returncode != 0
    assert "serve-detached" in calls.read_text()
    assert "serve-stop" not in calls.read_text()


def load_native_runtime():
    """scripts/native_runtime.py as a module (it is a script, not part of the package)."""
    spec = importlib.util.spec_from_file_location("native_runtime", REPO / "scripts" / "native_runtime.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_server_records_are_kept_per_host(tmp_path, monkeypatch):
    """Two hosts that share a data root keep their records apart, so the same server name (the same port) on both
    never names the other host's PID."""
    native = load_native_runtime()
    assert native.server_records(str(tmp_path)) == tmp_path.resolve() / "native_servers" / socket.gethostname()
    monkeypatch.setattr(native.socket, "gethostname", lambda: "gpu-0-0")
    first = native.server_records(str(tmp_path))
    monkeypatch.setattr(native.socket, "gethostname", lambda: "gpu-1-sub-0")
    second = native.server_records(str(tmp_path))
    assert first != second and first.parent == second.parent == tmp_path.resolve() / "native_servers"
    assert native.server_records(str(tmp_path), host="gpu-0-0") == first


def test_serve_stop_ignores_the_record_another_host_wrote(tmp_path, monkeypatch):
    """A record of the same name written by another host (with a PID that is alive here: this test's own) is not this
    host's: serve-stop signals nothing and leaves that record untouched."""
    native = load_native_runtime()
    other = native.server_records(str(tmp_path), host="other-host")
    other.mkdir(parents=True)
    record = {"pid": os.getpid(), "start_ticks": native.process_identity(os.getpid()), "command": ["x"], "started_at": 0.0}
    (other / "tmg-serve-26120.json").write_text(json.dumps(record))
    signalled = []
    monkeypatch.setattr(native.os, "killpg", lambda pid, sig: signalled.append(pid))
    monkeypatch.setattr(native.socket, "gethostname", lambda: "this-host")
    native.server(SimpleNamespace(action="serve-stop", name="tmg-serve-26120", data_root=str(tmp_path)))
    assert signalled == []
    assert json.loads((other / "tmg-serve-26120.json").read_text()) == record
    assert not (native.server_records(str(tmp_path)) / "tmg-serve-26120.json").exists()
