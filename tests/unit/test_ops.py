"""ops/ (server operation scripts in a public repository): every file passes the secret scan, holds no server path or user
folder, and every shell script parses."""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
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


# Samples of the scan. The token-shaped strings are built at run time from parts, so no token-shaped literal is in this
# file (they are not real credentials: repeated letters).
FAKE = {"github": "gh" + "p_" + "A1b2" * 9, "github_pat": "github" + "_pat_" + "11AB" * 6, "aws": "AK" + "IA" + "Q7" * 8,
        "sk": "s" + "k-" + "proj" + "Xy9" * 7}
CAUGHT = [
    ("password=abc/Def123", "key"),                                   # a value with / under a secret-like key
    ("api_key: Zx8/Q2+mPq==", "key"),
    ('password: "hunter"', "key"),                                    # quoted lower-case literals
    ("\"token\": 'abcdefgh'", "key"),
    ('"TOKEN": "ABCD1234EFGH"', "key"),                               # upper case without an underscore: a value
    (f"remote = {FAKE['github']}", "github"),
    (f"GH={FAKE['github_pat']}", "github"),
    (f"aws {FAKE['aws']}", "aws"),
    (f"client({FAKE['sk']})", "sk-"),
    ("git clone https://someone:s3cretPass@example.org/repo.git", "url"),
    ("huggingface-cli login --token abcdEFGH1234", "command-line"),
    ("tool --password=hunter2", "command-line"),
    ("curl --api-key 'Zx8Q2mPq7RwL'", "command-line"),
]
NOT_CAUGHT = [
    "api = HfApi(token=tok)",                                         # code that names a value
    "token = load_token(ENV_FILE)",
    'tok = [l for l in f if l.startswith("HF_TOKEN=")][0]',
    'huggingface-cli login --token "$HF_TOKEN"',                      # variables
    "tool --password $PASS --api-key ${KEY}",
    'ap.add_argument("--token", default=None)',
    "git clone https://someone:$PASS@example.org/repo.git",
    "export HF_TOKEN_PATH=/run/hf_token",                             # paths and settings
    "token_path: /run/hf_token",
    '"tokenizer_name": "google/paligemma-3b-pt-224"',
    "max_tokens: 50",
    "password: null",
    'export HF_TOKEN=$(cat "$F")',
    'secret: ""',
    'TOKEN_KEY = "HF_TOKEN"',                                         # the name of an environment variable
]


@pytest.mark.parametrize("line,kind", CAUGHT, ids=[k + str(i) for i, (_l, k) in enumerate(CAUGHT)])
def test_the_secret_scan_catches(tmp_path, monkeypatch, line, kind):
    monkeypatch.delenv("TMG_HOME", raising=False)
    sample = tmp_path / "sample.txt"
    sample.write_text(line + "\n")
    hits = scanner().scan([sample])
    assert hits and any(h[2].startswith(kind) for h in hits), hits


@pytest.mark.parametrize("line", NOT_CAUGHT)
def test_the_secret_scan_lets_code_variables_and_settings_pass(tmp_path, monkeypatch, line):
    monkeypatch.delenv("TMG_HOME", raising=False)
    sample = tmp_path / "sample.txt"
    sample.write_text(line + "\n")
    assert scanner().scan([sample]) == []


def test_ops_passes_the_scan_with_the_values_of_a_tmg_home_env_file(tmp_path, monkeypatch):
    """With TMG_HOME set the values of its .env are searched too: ops/ holds none of them, a file that holds one is caught."""
    (tmp_path / ".env").write_text("export HF_TOKEN=abcdEFGH5678wxyz\nOTHER='Zz99yy88xx77'\n")
    monkeypatch.setenv("TMG_HOME", str(tmp_path))
    scan = scanner()
    assert scan.scan(FILES) == []
    leak = tmp_path / "leak.txt"
    leak.write_text("the value Zz99yy88xx77 in a log line\n")
    assert [h[2] for h in scan.scan([leak])] == [".env value"]


def test_scripts_that_count_our_processes_define_the_user():
    for p in FILES:
        text = p.read_text()
        if re.search(r"\$ME\b", text):
            assert "ME=$(id -un)" in text, p


def test_uploaders_import_the_scanner_of_their_own_checkout(tmp_path, monkeypatch):
    """hf_ckpt_mover.py imports ops/common/secret_scan.py by its own location; a copy without it stops with a message."""
    monkeypatch.setenv("TMG_HOME", str(tmp_path))
    spec = importlib.util.spec_from_file_location("ops_mover", OPS / "kakao" / "hf_ckpt_upload" / "hf_ckpt_mover.py")
    mover = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mover)
    assert Path(mover.scan.__code__.co_filename).resolve() == (OPS / "common" / "secret_scan.py").resolve()
    loose = tmp_path / "a" / "b" / "hf_ckpt_mover.py"
    loose.parent.mkdir(parents=True)
    shutil.copy(OPS / "kakao" / "hf_ckpt_upload" / "hf_ckpt_mover.py", loose)
    done = subprocess.run([sys.executable, str(loose), "--help"], env={**os.environ, "TMG_HOME": str(tmp_path)},
                          capture_output=True, text=True)
    assert done.returncode != 0 and "secret scanner not found" in done.stderr
    for script in (OPS / "kakao" / "softdex_1202" / "hub.py", OPS / "kakao" / "hub_stage" / "nearest_rerender.sh"):
        text = script.read_text()
        assert "TMG_HOME\"], \"setup\")" not in text and "secret scanner not found" in text


def test_the_checkpoint_mover_gives_every_dataset_its_own_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TMG_HOME", str(tmp_path))
    spec = importlib.util.spec_from_file_location("ops_mover2", OPS / "kakao" / "hf_ckpt_upload" / "hf_ckpt_mover.py")
    mover = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mover)
    table = {("mimicgen", "official", "none", "hub_baseline_highres"): "baseline",
             ("mimicgen", "official", "none", "hub_baseline_highres_regen"): "official_regen",
             ("mimicgen", "ours", "skillmix", "hub_highres"): "skillmix",
             ("mimicgen", "nearest", "skillmix_nearest", "hub_highres_nearest"): "skillmix_nearest",
             ("cpgen", "official", "none", "hub_rerender_baseline"): "baseline",
             ("cpgen", "ours", "skillmix", "hub_rerender"): "skillmix",
             ("cpgen", "ours", "skillmix_nearest", "hub_rerender"): "skillmix_nearest"}
    assert {k: mover.kind_of(*k) for k in table} == table
    assert mover.kind_of("mimicgen", "official", "none", "hub_baseline") == "official-none-hub_baseline"
    # since 2026-12-19 the Stack Three file of hub_highres is the SkillMix-nearest file: the same data, the same path
    assert mover.kind_of("mimicgen", "nearest", "skillmix_nearest", "hub_highres") == "skillmix_nearest"
    paths = set()
    for generator, sel, meth, gen in table:
        run = tmp_path / "tmg_data" / "runs" / generator / "square" / "ours" / sel / meth / gen / "image_highres" / "pi05" / "seed202601"
        info = mover.run_info(str(run))
        paths.add(f"{info['prefix']}{info['task']}/{info['kind']}/seed{info['seed']}")
    assert len(paths) == len(table)                                   # no two datasets share a path
    assert "square/official_regen/seed202601" in paths and "cpgen/square/skillmix_nearest/seed202601" in paths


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
