"""Secret scan before an upload to a PUBLIC Hugging Face repository (and of ops/ in this public code repository,
tests/unit/test_ops.py) (user 2026-12-03: private storage is nearly full; new checkpoint uploads go to public repos,
provided no secret is uploaded).

Every file to be uploaded that is not a tensor or binary file is read as text and checked line by line for:
  - the token values of $TMG_HOME/.env (exact match; read at every scan, skipped when TMG_HOME is not set)
  - known token formats: Hugging Face (hf_ + 30 or more characters), GitHub (ghp_/gho_/ghu_/ghs_/ghr_ + 36, github_pat_),
    AWS access key ids (AKIA + 16), and sk- API keys (OpenAI style, 20 or more characters)
  - a key named like token / api_key / secret / password / passwd / authorization with a value (`KEY: value`, `KEY=value`,
    `"key": "value"`). Not secrets: an empty value, null / none / true / false, a number, a value that starts like a path
    (/ ~ .) or a variable ($VAR, ${VAR}), punctuation only, and keys that name settings rather than secrets (tokenizer...,
    ..._path, ..._file, ..._dir, ..._name, ..._type, max_tokens, num_tokens). An unquoted value that is code naming a value
    (a lower-case identifier without digits or a call, as in `HfApi(token=tok)` or `token = load_token(...)`) is not a
    secret either, nor the name of an environment variable (upper case with an underscore, "HF_TOKEN"); any other QUOTED
    value is a literal and is flagged whatever its case, and so is any other value containing /.
  - Authorization headers (Bearer / Basic / token ...)
  - private keys (-----BEGIN ... PRIVATE KEY-----)
  - IPv4 addresses, except loopback (127.x.x.x) and 0.0.0.0 (the local policy-server address)
  - URLs with a key / token / secret / signature query parameter (LightWheel and other dev-API endpoints), and URLs with
    a user name and a password before the host (a password that is a variable, $VAR, is not flagged)
  - the command-line options token, password, passwd, api-key and secret (with two leading dashes) followed by a literal
    (not by a variable, $VAR or "$VAR")
  - .env style lines (NAME=value) whose name contains TOKEN, KEY, SECRET or PASSWORD (not a ..._PATH / _FILE / _DIR
    name, and not a value that is a shell expansion, $VAR or $(...), or a path)
Files that must never be uploaded are refused by name: .env*, ssh config, id_rsa*/id_ed25519*, *.pem, *.key, .netrc.
A hit is reported as <file>:<line>: <kind> <masked value> (the first 4 characters, then ***); the caller uploads nothing.
Binary detection: known tensor/array extensions, or a NUL byte in the first 8 KiB.
  python secret_scan.py <file or folder> ...     exit 0 clean, 1 with hits (printed)"""
import os, re, sys
from pathlib import Path


def env_file():
    """$TMG_HOME/.env, or None without TMG_HOME (read when a scan starts, not at import)."""
    return os.path.join(os.environ["TMG_HOME"], ".env") if os.environ.get("TMG_HOME") else None


BINARY_EXT = {".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".npz", ".npy", ".hdf5", ".h5", ".pkl", ".png", ".jpg", ".mp4", ".gif"}
FORBIDDEN = re.compile(r"(^\.env.*$|^id_(rsa|ed25519|ecdsa).*$|.*\.pem$|.*\.key$|^\.netrc$|^config$)")
KEYED = re.compile(r"""(?i)["']?(?P<key>[A-Za-z0-9_.-]*(token|api[_-]?key|secret|passw(or)?d|authorization)[A-Za-z0-9_.-]*)["']?"""
                   r"""\s*[:=]\s*(?P<quote>["']?)(?P<value>[^"'\s,}\]]*)""")
# keys that name a setting, not a secret
SETTING_KEY = re.compile(r"(?i)tokeniz|[_.-](path|file|dir|name|type)$|^(max|num|n)[_.-]?(new[_.-]?)?tokens$")
PATTERNS = [
    ("hf token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("authorization header", re.compile(r"(?i)\bauthorization\s*:\s*(bearer|basic|token)\s+\S+")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("url with key", re.compile(r"(?i)https?://\S*[?&](api[_-]?key|key|token|secret|sig|signature|access_token)=[^&\s\"']+")),
    ("env line", re.compile(r"^\s*(export\s+)?(?![A-Z0-9_]*_(PATH|FILE|DIR)=)[A-Z0-9_]*(TOKEN|KEY|SECRET|PASSWORD)[A-Z0-9_]*"
                            r"=(?![\"']?[$/~])\S+")),
    ("github token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("sk- api key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("url with password", re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s/:@\"']+:(?![\"']?\$)[^\s/@\"']+@[^\s/\"']+")),
    ("command-line secret", re.compile(r"(?i)--(token|password|passwd|api[-_]key|secret)(=|\s+)(?![\"']?\$|-)[\"']?[^\s\"']+")),
]
# code that names a value rather than holding one: a lower-case identifier without digits (tok, token, load_token), a call
# (load_token(...)), either followed by closing punctuation (`tok)`), or punctuation only (the `")` after HF_TOKEN= in
# startswith("HF_TOKEN="))
CODE_VALUE = re.compile(r"[a-z_][a-z_.]*(\(.*|[^A-Za-z0-9]*)|[^A-Za-z0-9]+")
ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+")
IPV4 = re.compile(r"(?<![\d.])((?:\d{1,3}\.){3}\d{1,3})(?![\d.])")


def env_secrets():
    out, path = [], env_file()
    if path is None:
        return out
    try:
        for line in open(path):
            s = line.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if "=" in s and not s.startswith("#"):
                v = s.split("=", 1)[1].strip().strip("\"'")
                if len(v) >= 8:
                    out.append(v)
    except OSError:
        pass
    return out


def mask(v):
    return v[:4] + "***"


def keyed_secret(key, quote, v):
    """Whether the value ``v`` of a secret-like ``key`` is a secret (module docstring); ``quote``: the quote it opens with."""
    if SETTING_KEY.search(key) or not v or v.lower() in {"null", "none", "true", "false", "~"}:
        return False
    if v.startswith(("/", "~", "$", ".")) or re.fullmatch(r"[-+0-9.eE]+", v) or re.fullmatch(r"[^A-Za-z0-9]+", v):
        return False
    if ENV_NAME.fullmatch(v):                                  # the name of an environment variable ("HF_TOKEN")
        return False
    return bool(quote) or CODE_VALUE.fullmatch(v) is None      # a quoted literal, or unquoted text that is not code


def is_binary(p):
    if p.suffix.lower() in BINARY_EXT:
        return True
    with open(p, "rb") as f:
        return b"\0" in f.read(8192)


def scan(files):
    """[(file, line number, kind, masked value)] for the given files (Path or str)."""
    hits, secrets = [], env_secrets()
    for p in map(Path, files):
        if FORBIDDEN.match(p.name):
            hits.append((str(p), 0, "forbidden file name", p.name)); continue
        if not p.is_file() or is_binary(p):
            continue
        with open(p, errors="replace") as f:
            for n, line in enumerate(f, 1):
                for s in secrets:
                    if s in line:
                        hits.append((str(p), n, ".env value", mask(s)))
                for kind, rx in PATTERNS:
                    for m in rx.finditer(line):
                        hits.append((str(p), n, kind, mask(m.group(0))))
                for m in KEYED.finditer(line):
                    if keyed_secret(m.group("key"), m.group("quote"), m.group("value")):
                        hits.append((str(p), n, f"key {m.group('key')}", mask(m.group("value"))))
                for m in IPV4.finditer(line):
                    ip = m.group(1); octets = [int(x) for x in ip.split(".")]
                    if max(octets) <= 255 and octets[0] != 127 and ip != "0.0.0.0":
                        hits.append((str(p), n, "IPv4 address", mask(ip)))
    return hits


def files_under(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
    return out


if __name__ == "__main__":
    fs = files_under(sys.argv[1:])
    hits = scan(fs)
    for h in hits:
        print(f"{h[0]}:{h[1]}: {h[2]} {h[3]}")
    print(f"secret scan: {len(fs)} files, {len(hits)} hits")
    sys.exit(1 if hits else 0)
