"""Source rankings by episode success: how often a generation attempt succeeds when ONE source demonstration is replayed
for all its subtasks, and the ranking files the ``ranked_subset`` source rule reads
(``tmg.generation.method.source_select``).

A ranking is measured on pools whose source is drawn uniformly at random once per attempt, so every source plays whole
episodes on scenes drawn the same way and the rates compare the sources, not the scenes they were sent to:

- the generator's own selection when it is uniform per attempt (MimicGen: every subtask ``selection_strategy: random``
  and ``select_src_per_subtask: false``, the official setting of Coffee, Threading, Hammer Cleanup, Mug Cleanup and
  Three Piece Assembly), with no mixing (method ``none``); or
- the ``ranked_subset`` rule over all sources (``top_k: null``, method ``source_uniform``), which makes the same draw for
  any task, also where the official selection is a nearest-neighbour one (Square, Stack Three).

``pool_selection`` says which of the two a pool is, from the spec and the generator config of its chunks, and refuses
any other pool (a nearest-neighbour selection sends each source to the scenes near its own, a per-subtask selection
replays several sources in one attempt, a mixing method changes the replayed segments).

A ranking file, ``configs/experiment/generator/<generator>/source_ranking/<task>.yaml``, holds per source the attempts,
the successes, the rate and its 95 % Wilson interval, and ``order``: the sources by rate, highest first, a tie going to
the lower source index. The order uses the measured rates as they are (decision 2026-12-16), so two sources whose
intervals overlap keep the order of their point estimates; the intervals are in the file to show where that happens.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from tmg.core.chunks import CHUNK_SPEC, CHUNKS_DIR, chunk_is_done
from tmg.core.layout import ATTEMPTS_JSONL, RECORDS_DIR
from tmg.core.records import read_attempts
from tmg.generation.simulators.scenes import generator_config_dir

RANKING_DIR = "source_ranking"          # configs/experiment/generator/<generator>/<RANKING_DIR>/<task>.yaml
Z95 = 1.959963984540054                 # two-sided 95 % normal quantile of the Wilson interval
UNIFORM_SUBSET_RULE = "ranked_subset"   # mixing.rule of the source_select rule that draws among the top-k sources


class RankingError(ValueError):
    """A pool or a ranking file that cannot rank sources by episode success."""


def ranking_path(name: str, root: Path | None = None) -> Path:
    """``configs/experiment/generator/<generator>/source_ranking/<task>.yaml`` of the name ``<generator>/<task>``, or
    ``name`` itself when it is a path ending in .yaml."""
    if str(name).endswith(".yaml"):
        return Path(name)
    parts = str(name).split("/")
    if len(parts) != 2 or not all(parts):
        raise RankingError(f"ranking name must be <generator>/<task>, got {name!r}")
    return generator_config_dir(parts[0], root) / RANKING_DIR / f"{parts[1]}.yaml"


def wilson_interval(successes: int, attempts: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval of a binomial rate (``(0, 1)`` without attempts)."""
    if attempts <= 0:
        return 0.0, 1.0
    p, n = successes / attempts, attempts
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# pools ----------------------------------------------------------------------------------------------------------------
def _chunk_generator_config(chunk: Path, spec: Mapping) -> dict:
    """The official generator config a chunk ran with: ``spec.generator_config``, read relative to the chunk folder when it
    lies inside it (the spec stores the path as the generating machine or container saw it)."""
    path, folder = Path(str(spec["generator_config"])), Path(str(spec["folder"]))
    try:
        path = chunk / path.relative_to(folder)
    except ValueError:
        pass
    return json.loads(path.read_text())


def pool_selection(chunk: Path) -> str:
    """How the finished chunk ``chunk`` chose its source: ``generator_uniform`` (method none, the generator's selection
    uniform once per attempt) or ``ranked_subset_all`` (the ranked_subset rule over every source). Anything else raises
    ``RankingError`` (module docstring)."""
    spec = json.loads((chunk / CHUNK_SPEC).read_text())
    mixing = (spec.get("method") or {}).get("mixing") or {}
    if mixing.get("enabled"):
        if (mixing.get("type") == "source_select" and mixing.get("rule") == UNIFORM_SUBSET_RULE
                and mixing.get("top_k") is None):
            return "ranked_subset_all"
        raise RankingError(f"{chunk}: method {spec['method'].get('name')!r} changes the replayed source or segments; only "
                           f"method none or {UNIFORM_SUBSET_RULE} over every source (top_k null) ranks sources")
    if spec.get("generator") != "mimicgen":
        raise RankingError(f"{chunk}: generator {spec.get('generator')!r}: the selection of its unmixed pools is not read here")
    config = _chunk_generator_config(chunk, spec)
    per_subtask = bool(config["experiment"]["generation"].get("select_src_per_subtask"))
    strategies = {k: v.get("selection_strategy") for k, v in config["task"]["task_spec"].items() if k.startswith("subtask_")}
    if per_subtask or set(strategies.values()) != {"random"}:
        raise RankingError(f"{chunk}: the generator selects with {strategies} (select_src_per_subtask={per_subtask}); "
                           f"ranking needs a uniform draw once per attempt (selection_strategy random, "
                           f"select_src_per_subtask false)")
    return "generator_uniform"


@dataclass
class EpisodeCounts:
    """Attempts and successes per source of the attempts that replayed one source for all their subtasks."""
    attempts: list[int]
    successes: list[int]
    chunks: int
    pools: list[dict]

    @property
    def num_sources(self) -> int:
        return len(self.attempts)


def count_pools(pools: Sequence[Path], num_sources: int) -> EpisodeCounts:
    """Episode counts of the finished chunks of ``pools`` (a chunk name already read from an earlier pool is a copy and is
    skipped). Every chunk must pass ``pool_selection``; an attempt whose subtasks came from different sources cannot
    happen under it and raises."""
    attempts, successes = [0] * num_sources, [0] * num_sources
    seen: set[str] = set()
    described = []
    for pool in map(Path, pools):
        kinds, n_pool, n_chunks = set(), 0, 0
        for chunk in sorted((pool / CHUNKS_DIR).glob("seed*")):
            if chunk.name in seen or not chunk_is_done(chunk) or not (chunk / RECORDS_DIR / ATTEMPTS_JSONL).exists():
                continue
            kinds.add(pool_selection(chunk))
            seen.add(chunk.name)
            n_chunks += 1
            for record in read_attempts(chunk / RECORDS_DIR):
                sources = {int(s) for s in record["src_demo_inds"]}
                if len(sources) != 1:
                    raise RankingError(f"{chunk}: attempt {record.get('attempt')} replayed sources {sorted(sources)}")
                (j,) = sources
                if not 0 <= j < num_sources:
                    raise RankingError(f"{chunk}: source {j} outside the {num_sources} sources of the task")
                attempts[j] += 1
                successes[j] += bool(record["success"])
                n_pool += 1
        if not n_chunks:
            raise RankingError(f"{pool}: no finished chunk with attempt records")
        described.append({"pool": str(pool), "selection": sorted(kinds), "chunks": n_chunks, "attempts": n_pool})
    return EpisodeCounts(attempts, successes, len(seen), described)


def build_ranking(generator: str, task: str, counts: EpisodeCounts, *, basis: str = "") -> dict:
    """The ranking file content of ``counts`` (module docstring). Every source needs at least one attempt."""
    missing = [j for j, n in enumerate(counts.attempts) if n == 0]
    if missing:
        raise RankingError(f"{generator}/{task}: no attempt replayed source(s) {missing}; cannot rank them")
    rates = [s / n for s, n in zip(counts.successes, counts.attempts)]
    order = sorted(range(counts.num_sources), key=lambda j: (-rates[j], j))
    sources = {}
    for j in range(counts.num_sources):
        low, high = wilson_interval(counts.successes[j], counts.attempts[j])
        sources[j] = {"attempts": counts.attempts[j], "successes": counts.successes[j], "rate": round(rates[j], 4),
                      "ci95": [round(low, 4), round(high, 4)]}
    total_n, total_s = sum(counts.attempts), sum(counts.successes)
    return {"generator": generator, "task": task, "measure": "episode_success", "num_sources": counts.num_sources,
            "basis": basis, "pools": counts.pools, "attempts": total_n, "successes": total_s,
            "rate": round(total_s / total_n, 4), "order": order, "sources": sources}


def render_ranking(content: Mapping) -> str:
    """The YAML text of a ranking file, with a header that says what it is."""
    head = (f"# Source ranking of {content['generator']} {content['task']} by episode success (tmg.generation.source_ranking):\n"
            "# per source, the generation attempts that replayed it for every subtask and how many succeeded; `order` lists\n"
            "# the sources by rate, highest first (ties: lower index). Written by scripts/rank_sources.py; do not edit.\n")
    return head + yaml.safe_dump(dict(content), sort_keys=False, width=120)


@dataclass(frozen=True)
class Ranking:
    """A ranking file as the ``ranked_subset`` rule reads it."""
    name: str
    path: str
    sha256: str
    num_sources: int
    order: tuple[int, ...]

    def top(self, k: int) -> list[int]:
        if not 1 <= int(k) <= self.num_sources:
            raise RankingError(f"top_k must be in [1, {self.num_sources}] for {self.path}, got {k!r}")
        return list(self.order[: int(k)])


def load_ranking(name: str, root: Path | None = None) -> Ranking:
    """Read a ranking file by its name ``<generator>/<task>`` (``ranking_path``) or path."""
    path = ranking_path(name, root)
    if not path.exists():
        raise FileNotFoundError(f"source ranking file {path} not found. Write it with `python3 scripts/rank_sources.py "
                                f"--generator <gen> --task <task> --pool <pool> ...` from pools that draw the source "
                                f"uniformly once per attempt (tmg.generation.source_ranking)")
    text = path.read_bytes()
    content = yaml.safe_load(text) or {}
    order = tuple(int(j) for j in content.get("order") or ())
    n = int(content.get("num_sources", 0))
    if sorted(order) != list(range(n)) or n == 0:
        raise RankingError(f"{path}: order {list(order)} is not a permutation of the {n} sources")
    return Ranking(name=str(name), path=str(path), sha256=hashlib.sha256(text).hexdigest(), num_sources=n, order=order)
