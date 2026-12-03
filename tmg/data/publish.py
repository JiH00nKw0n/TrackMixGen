"""Publish one dataset file to a Hugging Face dataset repository, once, and check what arrived.

    python -m tmg.data.publish --repo-id <owner/name> --resolution <84|224> --task <task> --file <local.hdf5> \\
        --sidecar <local DATASET.json> --card <card.yaml> --env-file <file with an HF_TOKEN line> [--state-dir <folder>]

Nothing here names a task, a repository or a path: they are arguments, and what the README says about a dataset is its
card file (``configs/publish/<name>.yaml``). A new baseline or generator needs a card and a command line, no code.

Steps, in this order:

1. Local checks, before anything is sent: the file holds demonstrations whose camera frames are ``resolution`` x
   ``resolution``; the README rendered from the card holds none of the card's ``forbidden_words``; neither does the
   sidecar when it is to be uploaded.
2. The repository is created as a PUBLIC dataset repository when it does not exist. An existing one is used as it is
   (its visibility is reported, never changed).
3. ``<task>.hdf5`` is uploaded to the repository root (one file per task, the layout of the published datasets that
   ``generation.hub.filename: ${task.name}.hdf5`` downloads). One upload, no retry.
4. Size and sha256 of the file are read back from the Hub (no download) and compared with the local file. When they
   differ the run stops with exit code 1 and the README is left alone.
5. ``<task>.DATASET.json`` is uploaded according to ``--sidecars`` (``auto``: when the repository already keeps
   sidecars, or holds no data file yet).
6. ``README.md`` is written from the card, with one row per published file between the ``FILES_START`` and
   ``FILES_END`` lines. The rows of the other tasks are kept from the existing README. A README that this tool did not
   write is replaced only with ``--replace-readme``.

The token is the ``HF_TOKEN`` line of ``--env-file``. It is handed to ``huggingface_hub`` and never printed or stored.
``--state-dir`` receives ``<task>.upload_<resolution>.json`` with the local and remote size and sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import h5py
import yaml

from tmg.core.layout import DATASET_SIDECAR
from tmg.data.images import camera_obs_key

TOKEN_KEY = "HF_TOKEN"
REPO_TYPE = "dataset"
README = "README.md"
DATA_SUFFIX = ".hdf5"
FILES_START, FILES_END = "<!-- files:start -->", "<!-- files:end -->"
FILE_COLUMNS = ("Task", "File", "Demonstrations", "Image size", "Bytes", "SHA-256")
SIDECAR_POLICIES = ("auto", "always", "never")


class PublishError(RuntimeError):
    """The file must not or could not be published as asked."""


class Hub(Protocol):
    """The part of ``huggingface_hub.HfApi`` this module uses (tests pass a stand-in)."""

    def repo_exists(self, repo_id: str, *, repo_type: str) -> bool: ...
    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool): ...
    def repo_info(self, repo_id: str, *, repo_type: str): ...
    def list_repo_tree(self, repo_id: str, *, repo_type: str) -> Iterable: ...
    def get_paths_info(self, repo_id: str, paths: list[str], *, repo_type: str) -> list: ...
    def upload_file(self, *, path_or_fileobj, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str): ...
    def hf_hub_download(self, repo_id: str, filename: str, *, repo_type: str, local_dir: str) -> str: ...


# local facts ----------------------------------------------------------------------------------------------------------
def read_token(env_file: Path, key: str = TOKEN_KEY) -> str:
    """The value of the ``KEY=value`` (or ``export KEY=value``) line of an env file. The value is returned, never printed.

    Raises:
        PublishError: the file has no such line (the message names the file and the key only).
    """
    for line in Path(env_file).read_text().splitlines():
        name, _, value = line.strip().partition("=")
        if name.removeprefix("export ").strip() == key and value.strip():
            return value.strip().strip('"').strip("'")
    raise PublishError(f"no {key} line in {env_file}")


def file_sha256(path: Path, block_bytes: int = 1 << 24) -> str:
    """sha256 hex digest of a file's bytes (what the Hub stores for an LFS file)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(block_bytes):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class LocalFile:
    """What is published about one dataset file (one row of the README's file table)."""

    task: str
    name: str                      # file name in the repository
    demos: int
    image_size: tuple[int, int]    # (height, width) of every camera frame
    bytes: int
    sha256: str

    def row(self) -> tuple[str, ...]:
        return (self.task, self.name, str(self.demos), f"{self.image_size[0]}x{self.image_size[1]}", str(self.bytes), self.sha256)


def describe_file(path: Path, task: str, resolution: int) -> LocalFile:
    """Read the demonstration count and the camera frame size of a dataset file and hash it.

    Raises:
        PublishError: no demonstrations, no cameras, or a camera whose frames are not ``resolution`` x ``resolution``.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise PublishError(f"{path} has no 'data' group: not a dataset file")
        data = f["data"]
        demos = [k for k in data if k.startswith("demo_")]
        attr = data.attrs.get("cameras", "[]")
        cameras = json.loads(attr.decode() if isinstance(attr, bytes) else str(attr))
        if not demos or not cameras:
            raise PublishError(f"{path}: {len(demos)} demonstrations, cameras {cameras}; an image dataset needs both")
        sizes = {tuple(int(v) for v in data[k]["obs"][camera_obs_key(data[k]["obs"], cam)].shape[1:3]) for k in demos for cam in cameras}
    if sizes != {(int(resolution), int(resolution))}:
        raise PublishError(f"{path} holds camera frames of {sorted(sizes)}, the command says resolution {resolution}")
    return LocalFile(task=str(task), name=f"{task}{DATA_SUFFIX}", demos=len(demos), image_size=(int(resolution), int(resolution)),
                     bytes=path.stat().st_size, sha256=file_sha256(path))


# the card and the README ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Card:
    """A card file: what the README of a repository says (``configs/publish/*.yaml``)."""

    title: str
    summary: str
    method: str                              # the method the dataset was made with
    source: str                              # the data it was made from
    images: dict[int, str]                   # resolution -> what the camera images of that repository are
    frontmatter: dict                        # the YAML block at the top of the README (license, tags, ...)
    forbidden_words: tuple[str, ...]         # words the README (and an uploaded sidecar) must not hold, in any case

    @classmethod
    def load(cls, path: Path) -> Card:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        missing = [k for k in ("title", "summary", "method", "source", "images", "forbidden_words") if not raw.get(k)]
        if missing:
            raise PublishError(f"card {path} lacks {missing}")
        return cls(title=str(raw["title"]).strip(), summary=str(raw["summary"]).strip(), method=str(raw["method"]).strip(),
                   source=str(raw["source"]).strip(), images={int(k): str(v).strip() for k, v in raw["images"].items()},
                   frontmatter=dict(raw.get("frontmatter") or {}), forbidden_words=tuple(str(w) for w in raw["forbidden_words"]))


def forbidden_in(text: str, words: Sequence[str]) -> list[str]:
    """The ``words`` that occur in ``text``, ignoring case."""
    lowered = text.lower()
    return [w for w in words if w.lower() in lowered]


def parse_rows(readme: str) -> dict[str, tuple[str, ...]] | None:
    """The file table of a README this tool wrote, as ``{task: row}``; None when the text has no file table markers."""
    if FILES_START not in readme or FILES_END not in readme:
        return None
    body = readme.split(FILES_START, 1)[1].split(FILES_END, 1)[0]
    rows = {}
    for line in body.splitlines():
        cells = tuple(c.strip().strip("`") for c in line.strip().strip("|").split("|"))
        if len(cells) == len(FILE_COLUMNS) and cells != FILE_COLUMNS and not re.fullmatch(r"[-: ]*", "".join(cells)):
            rows[cells[0]] = cells
    return rows


def render_readme(card: Card, resolution: int, rows: dict[str, tuple[str, ...]]) -> str:
    """The README of a repository: the card's text for ``resolution`` and one table row per published file.

    Raises:
        PublishError: the card has no text for ``resolution``, or the README would hold a forbidden word.
    """
    if int(resolution) not in card.images:
        raise PublishError(f"the card has no `images` text for resolution {resolution} (it has {sorted(card.images)})")
    table = ["| " + " | ".join(FILE_COLUMNS) + " |", "|" + "|".join(" --- " for _ in FILE_COLUMNS) + "|"]
    table += ["| " + " | ".join(f"`{c}`" if i in (1, 5) else c for i, c in enumerate(rows[task])) + " |" for task in sorted(rows)]
    front = ["---", yaml.safe_dump(card.frontmatter, sort_keys=False).rstrip(), "---", ""] if card.frontmatter else []
    text = "\n".join([*front, f"# {card.title}", "", card.summary, "", "## Method", "", card.method, "", "## Source data", "",
                      card.source, "", "## Images", "", card.images[int(resolution)], "", "## Files", "",
                      "One file per task. The sha256 is that of the file as stored here.", "", FILES_START, *table, FILES_END, ""])
    found = forbidden_in(text, card.forbidden_words)
    if found:
        raise PublishError(f"the README would hold the forbidden words {found}; change the card")
    return text


# the Hub --------------------------------------------------------------------------------------------------------------
def remote_file(hub: Hub, repo_id: str, name: str) -> tuple[int | None, str | None]:
    """``(size, sha256)`` of a file as the Hub stores it, without downloading it; ``(None, None)`` when it is not there.
    The sha256 is known for LFS files only (every hdf5)."""
    info = hub.get_paths_info(repo_id, [name], repo_type=REPO_TYPE)
    if not info:
        return None, None
    lfs = getattr(info[0], "lfs", None)
    sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    return getattr(info[0], "size", None), sha


def ensure_repo(hub: Hub, repo_id: str) -> dict:
    """Create ``repo_id`` as a public dataset repository when it does not exist. Returns ``{"created", "private"}``; an
    existing repository keeps its visibility."""
    if hub.repo_exists(repo_id, repo_type=REPO_TYPE):
        return {"created": False, "private": bool(getattr(hub.repo_info(repo_id, repo_type=REPO_TYPE), "private", False))}
    hub.create_repo(repo_id, repo_type=REPO_TYPE, private=False, exist_ok=False)
    return {"created": True, "private": False}


def wants_sidecar(policy: str, names: Sequence[str]) -> bool:
    """Whether the sidecar goes up: ``always``, ``never``, or ``auto`` = the repository keeps sidecars already or holds no
    data file yet (the first upload sets the layout)."""
    if policy not in SIDECAR_POLICIES:
        raise PublishError(f"--sidecars {policy!r}; known: {SIDECAR_POLICIES}")
    if policy != "auto":
        return policy == "always"
    return any(n.endswith("." + DATASET_SIDECAR) for n in names) or not any(n.endswith(DATA_SUFFIX) for n in names)


def existing_rows(hub: Hub, repo_id: str, names: Sequence[str], replace: bool) -> dict[str, tuple[str, ...]]:
    """The file rows of the repository's README (empty without a README).

    Raises:
        PublishError: the README was not written by this tool and ``replace`` is off.
    """
    if README not in names:
        return {}
    with tempfile.TemporaryDirectory() as folder:
        text = Path(hub.hf_hub_download(repo_id, README, repo_type=REPO_TYPE, local_dir=folder)).read_text()
    rows = parse_rows(text)
    if rows is None and text.strip() and not replace:
        raise PublishError(f"{repo_id} has a README without the file table of this tool; pass --replace-readme to replace it")
    return rows or {}


def publish(hub: Hub, *, repo_id: str, resolution: int, task: str, file: Path, sidecar: Path | None, card: Card,
            sidecars: str = "auto", replace_readme: bool = False, commit_message: str = "{task}: {resolution}x{resolution} dataset",
            state_dir: Path | None = None, log=print) -> dict:
    """Publish one file (module docstring). Returns the state record; ``record["ok"]`` says whether the Hub holds the
    local file's bytes.

    Raises:
        PublishError: a local check failed (nothing was sent), or the README must not be replaced.
    """
    file = Path(file)
    local = describe_file(file, task, resolution)
    render_readme(card, resolution, {task: local.row()})          # the card's text is checked before anything is sent
    repo = ensure_repo(hub, repo_id)
    log(f"[publish] {repo_id}: {'created as a public dataset repository' if repo['created'] else 'exists'}"
        + ("; it is PRIVATE and stays so" if repo["private"] else ""))
    names = [str(getattr(x, "path", x)) for x in hub.list_repo_tree(repo_id, repo_type=REPO_TYPE)]
    rows = existing_rows(hub, repo_id, names, replace_readme)
    with_sidecar = sidecar is not None and wants_sidecar(sidecars, names)
    if with_sidecar:
        if not Path(sidecar).exists():
            raise PublishError(f"sidecar {sidecar} does not exist")
        found = forbidden_in(Path(sidecar).read_text(), card.forbidden_words)
        if found:
            raise PublishError(f"sidecar {sidecar} holds the forbidden words {found}; pass --sidecars never to publish the "
                               f"file without it")
    message = commit_message.format(task=task, resolution=resolution)
    before = remote_file(hub, repo_id, local.name)

    def upload(source, name: str) -> None:
        started = time.time()
        info = hub.upload_file(path_or_fileobj=source, path_in_repo=name, repo_id=repo_id, repo_type=REPO_TYPE, commit_message=message)
        log(f"[publish] uploaded {repo_id}/{name} replaced={name in names} commit={getattr(info, 'oid', None)} "
            f"{time.time() - started:.0f}s")

    upload(str(file), local.name)
    size, sha = remote_file(hub, repo_id, local.name)
    ok = size == local.bytes and sha == local.sha256
    record = {**asdict(local), "repo": repo_id, "repo_created": repo["created"], "repo_private": repo["private"],
              "resolution": int(resolution), "local": str(file), "remote_bytes": size, "remote_sha256": sha,
              "replaced_bytes": before[0], "replaced_sha256": before[1], "sidecar_uploaded": False, "readme_updated": False,
              "ok": ok, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    log(f"[publish] {repo_id}/{local.name}: remote size and sha256 {'equal the local file' if ok else 'DIFFER from the local file'}")
    if ok:
        if with_sidecar:
            upload(str(sidecar), f"{task}.{DATASET_SIDECAR}")
            record["sidecar_uploaded"] = True
        text = render_readme(card, resolution, {**rows, task: local.row()})
        hub.upload_file(path_or_fileobj=text.encode(), path_in_repo=README, repo_id=repo_id, repo_type=REPO_TYPE,
                        commit_message=f"README: {task}")
        record["readme_updated"] = True
        log(f"[publish] README of {repo_id}: {len({**rows, task: 0})} files listed")
    if state_dir is not None:
        Path(state_dir).mkdir(parents=True, exist_ok=True)
        Path(state_dir, f"{task}.upload_{int(resolution)}.json").write_text(json.dumps(record, indent=1))
    return record


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tmg.data.publish", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", required=True, help="<owner>/<name> of the dataset repository")
    p.add_argument("--resolution", required=True, type=int, help="camera frame size of the file (84 or 224); checked against it")
    p.add_argument("--task", required=True, help="task name: the file is published as <task>.hdf5")
    p.add_argument("--file", required=True, type=Path, help="the local dataset file")
    p.add_argument("--sidecar", type=Path, default=None, help="its DATASET.json")
    p.add_argument("--card", required=True, type=Path, help="card file of the repository (configs/publish/*.yaml)")
    p.add_argument("--env-file", required=True, type=Path, help=f"file with the {TOKEN_KEY}=... line")
    p.add_argument("--sidecars", choices=SIDECAR_POLICIES, default="auto", help="auto: as the repository keeps them (a repository without data files gets them)")
    p.add_argument("--replace-readme", action="store_true", help="replace a README this tool did not write")
    p.add_argument("--state-dir", type=Path, default=None, help="folder of <task>.upload_<resolution>.json")
    return p


def main(argv=None, hub_factory=None) -> int:
    """Command line of the module. ``hub_factory(token)`` builds the Hub client (default ``huggingface_hub.HfApi``).
    Exit code 0 only when the Hub holds the local file's bytes and the README was written."""
    args = parser().parse_args(argv)
    try:
        card = Card.load(args.card)
        token = read_token(args.env_file)
        if hub_factory is None:
            from huggingface_hub import HfApi

            def hub_factory(value):
                return HfApi(token=value)
        record = publish(hub_factory(token), repo_id=args.repo_id, resolution=args.resolution, task=args.task, file=args.file,
                         sidecar=args.sidecar, card=card, sidecars=args.sidecars, replace_readme=args.replace_readme,
                         state_dir=args.state_dir)
    except PublishError as error:
        print(f"[publish] refused: {error}", file=sys.stderr)
        return 2
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
