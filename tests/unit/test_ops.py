"""ops/ (server operation scripts in a public repository): every file passes the secret scan, holds no server path or user
folder, and every shell script parses."""
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
OPS = REPO / "ops"
FILES = sorted(p for p in OPS.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def scanner():
    spec = importlib.util.spec_from_file_location("ops_secret_scan", OPS / "common" / "secret_scan.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_file_under_ops_passes_the_secret_scan(monkeypatch):
    monkeypatch.delenv("TMG_HOME", raising=False)              # no .env of this machine: the patterns alone decide
    scan = scanner()
    assert FILES and scan.scan(FILES) == []


def test_the_secret_scan_still_finds_secrets_and_lets_code_pass(tmp_path, monkeypatch):
    monkeypatch.delenv("TMG_HOME", raising=False)
    scan = scanner()
    sample = tmp_path / "sample.sh"
    # 192.0.2.7: a documentation address (RFC 5737)
    sample.write_text("api_key = 'Zx8Q2mPq7RwL'\nexport HF_TOKEN=hf_" + "a" * 34 + "\nhost 192.0.2.7\n"
                      "export API_KEY=abcd1234XYZ\n"
                      "api = HfApi(token=tok)\ntok = [l for l in f if l.startswith(\"HF_TOKEN=\")][0]\n"
                      "export HF_TOKEN=$(cat \"$F\")\nserver 0.0.0.0 and 127.0.0.1\n")
    kinds = sorted({(line, kind.split()[0]) for _f, line, kind, _v in scan.scan([sample])})
    assert {line for line, _ in kinds} == {1, 2, 3, 4}                # the code lines 5-8 are not secrets
    assert (2, "hf") in kinds and (3, "IPv4") in kinds
    assert scan.scan([tmp_path / ".env"]) == [(str(tmp_path / ".env"), 0, "forbidden file name", ".env")]


def test_ops_holds_no_server_path_and_no_user_folder():
    literal = re.compile(r"/home/[A-Za-z]|/mnt/[A-Za-z]|/Users/|/root/")
    hits = [f"{p.relative_to(REPO)}:{n}" for p in FILES for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1)
            if literal.search(line)]
    assert hits == []


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")
@pytest.mark.parametrize("script", [p for p in FILES if p.suffix == ".sh"], ids=lambda p: str(p.relative_to(OPS)))
def test_shell_scripts_parse_and_ask_for_their_variables(script):
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True).returncode == 0
    text = script.read_text()
    if "$TMG_HOME" in text:
        assert 'export TMG_HOME="${TMG_HOME:?' in text                # stops at once without the work folder


def test_python_scripts_compile():
    for p in FILES:
        if p.suffix == ".py":
            compile(p.read_text(), str(p), "exec")
