"""Where generation attempts fail: the subtask at which each attempt of a pool stopped, per arm.

Every generation attempt leaves one line in ``chunks/<chunk>/records/attempts.jsonl`` (``tmg.core.records``) with the
task success and ``term_first``, the first step each subtask termination signal turned on (-1 when never). With the
task's signals in subtask order (``task.subtask_term_signals``, None for the last subtask, which ends with task
success), an attempt

- reached subtask ``k`` when the signals of subtasks ``0 .. k-1`` all fired,
- completed subtask ``k`` when its own signal fired (the last subtask: the attempt succeeded),
- failed at the first subtask it reached but did not complete (``stage``; ``len(signals)`` for a success).

A successful attempt counts as having completed every subtask even if an intermediate signal never fired in the record.

``summarize`` prints and writes, per arm (a pool folder): attempts, task success with a Wilson 95% interval, the share
of attempts that failed at each subtask, and the success of each subtask given that it was reached; with two arms also
their differences (normal-approximation 95% intervals)::

    python -m tmg.analysis.attempt_stages summarize --task three_piece_assembly \
        --arm official=POOL_A --arm skillmix=POOL_B --out stages.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ATTEMPTS_GLOB = "chunks/*/records/attempts.jsonl"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Proportion ``k / n`` with its Wilson score interval; NaNs when ``n`` is 0."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """``k1/n1 - k2/n2`` with a normal-approximation interval; NaNs when either count is 0."""
    if n1 <= 0 or n2 <= 0:
        return float("nan"), float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    h = z * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return d, d - h, d + h


def stage_of(term_first: dict, signals: list, success: bool) -> int:
    """Index of the subtask the attempt failed at; ``len(signals)`` when it succeeded (module docstring)."""
    if success:
        return len(signals)
    for k, signal in enumerate(signals):
        if signal is None or int(term_first.get(str(signal), -1)) < 0:
            return k
    return len(signals)                 # every signal fired but the task check did not: counted as the last subtask
                                        # only when that subtask has a signal of its own (never for MimicGen tasks)


def read_attempts(pool: Path) -> list[dict]:
    """Every attempt line of a pool (``chunks/*/records/attempts.jsonl``), each with its ``chunk``."""
    rows = []
    for path in sorted(Path(pool).glob(ATTEMPTS_GLOB)):
        chunk = path.parent.parent.name
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(dict(json.loads(line), chunk=chunk))
    return rows


def breakdown(rows: list[dict], signals: list, names: list[str] | None = None) -> dict:
    """Counts and rates of one arm (module docstring)."""
    stages = [stage_of(r.get("term_first") or {}, signals, bool(r.get("success"))) for r in rows]
    n, n_sub = len(stages), len(signals)
    out = {"attempts": n, "successes": sum(s == n_sub for s in stages), "subtasks": []}
    out["success"] = wilson(out["successes"], n)
    for k in range(n_sub):
        reached = sum(s >= k for s in stages)
        completed = sum(s > k for s in stages)
        failed = sum(s == k for s in stages)
        out["subtasks"].append({"index": k, "name": (names or [None] * n_sub)[k], "signal": signals[k],
                                "reached": reached, "completed": completed, "failed": failed,
                                "fail_share": wilson(failed, n), "success_given_reached": wilson(completed, reached)})
    return out


def compare(a: dict, b: dict) -> dict:
    """Differences ``a - b`` of task success, fail shares and success given reached."""
    out = {"success": diff_ci(a["successes"], a["attempts"], b["successes"], b["attempts"]), "subtasks": []}
    for sa, sb in zip(a["subtasks"], b["subtasks"]):
        out["subtasks"].append({"index": sa["index"], "name": sa["name"],
                                "fail_share": diff_ci(sa["failed"], a["attempts"], sb["failed"], b["attempts"]),
                                "success_given_reached": diff_ci(sa["completed"], sa["reached"], sb["completed"], sb["reached"])})
    return out


def _pct(t) -> str:
    return "n/a" if t[0] != t[0] else f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f}, {100 * t[2]:5.1f}]"


def task_signals(task: str, generator: str = "mimicgen") -> tuple[list, list[str]]:
    """``task.subtask_term_signals`` and ``task.subtasks`` of the task config."""
    from tmg.config import compose, resolved

    plain = resolved(compose("resets", [f"generator={generator}", f"task={task}"]))
    return list(plain["task"]["subtask_term_signals"]), [str(s) for s in plain["task"].get("subtasks") or []]


def summarize(ns: argparse.Namespace) -> None:
    signals, names = task_signals(ns.task, ns.generator)
    arms = {}
    for spec in ns.arm:
        label, _, pool = spec.partition("=")
        rows = read_attempts(Path(pool))
        if ns.max_attempts:
            rows = sorted(rows, key=lambda r: (r["chunk"], int(r.get("attempt", 0))))[: ns.max_attempts]
        arms[label] = breakdown(rows, signals, names)
        arms[label]["pool"] = pool
    print(f"[stages] {ns.task}: signals {signals}")
    for label, b in arms.items():
        print(f"{label:>18}: {b['attempts']} attempts, task success {_pct(b['success'])} %  ({b['pool']})")
        for s in b["subtasks"]:
            print(f"{'':>20}{s['index']} {s['name']!s:<32} failed here {_pct(s['fail_share'])} % of attempts | "
                  f"success given reached {_pct(s['success_given_reached'])} % ({s['completed']}/{s['reached']})")
    diffs = {}
    labels = list(arms)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            d = compare(arms[a], arms[b])
            diffs[f"{a}-{b}"] = d
            print(f"  {a} - {b}: task success {100 * d['success'][0]:+.1f} pp [{100 * d['success'][1]:+.1f}, {100 * d['success'][2]:+.1f}]")
            for s in d["subtasks"]:
                f, g = s["fail_share"], s["success_given_reached"]
                print(f"      {s['index']} {s['name']!s:<32} failed-here share {100 * f[0]:+.1f} pp [{100 * f[1]:+.1f}, {100 * f[2]:+.1f}] | "
                      f"success given reached {100 * g[0]:+.1f} pp [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}]")
    if ns.out:
        Path(ns.out).write_text(json.dumps({"task": ns.task, "signals": signals, "arms": arms, "differences": diffs}, indent=2) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m tmg.analysis.attempt_stages", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize", help="failure stage breakdown of one or more pools")
    s.add_argument("--task", required=True)
    s.add_argument("--generator", default="mimicgen")
    s.add_argument("--arm", action="append", required=True, help="label=pool folder (repeat)")
    s.add_argument("--max-attempts", type=int, default=0, help="only the first N attempts in (chunk, attempt) order")
    s.add_argument("--out", default=None)
    s.set_defaults(func=summarize)
    ns = p.parse_args(argv)
    ns.func(ns)


if __name__ == "__main__":
    main()
