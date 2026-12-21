"""Execution-error robustness of generated demonstrations: open-loop replay with a shifted commanded target.

Question: are the successful demonstrations of one generator more robust to execution errors than those of another?
Every selected demonstration is replayed in the generation environment (rebuilt from the dataset's ``env_args``, low-dim,
nothing rendered) from its own first state, once as recorded (the reference) and then once per (error size, direction)
with the commanded end-effector target shifted during one subtask segment (the insertion).

The recorded actions are OSC deltas: the controller's goal is ``ee_pos + scale(action)``. The reference replay records
that goal ``g_t`` after every step. A perturbed replay plays the recorded actions unchanged before the segment; from the
segment start on, the position part of every action is recomputed from the current end-effector position so that the
goal becomes ``g_t + e`` inside the segment and ``g_t`` after it (the error is removed when the segment ends; rotation
and gripper stay as recorded). This is how MimicGen itself turns target poses into delta actions, so ``e`` is a shift of
the commanded target, not a per-step drift. Each rollout records how far the controller goal actually was from
``g_t + e`` (``goal_err_mm``, nonzero only when the action had to be clipped) and how far the end effector was from the
reference after ``probe_steps`` segment steps (``ee_disp_mm``).

The segment of subtask ``k`` comes from the dataset's ``subtask_of_step`` (``--segment-rule stored``) or, for files
without it, from the reference replay's subtask termination signals (``--segment-rule signal``: from the step after the
signal of subtask ``k-1`` first turned on to the step after that of subtask ``k``, or the end).

Success is MimicGen's: the task success check was on at any step of the replay (``success_any``); the state after the
last recorded action is kept as ``success_final``.

Usage (simulator image; one process per worker, single-threaded)::

    python -m tmg.analysis.perturb_replay run --dataset D.hdf5 --label official --task threading --segment 1 \
        --demos 200 --magnitudes-mm 0 1 2 3 4 5 --directions 20 --workers 32 --out OUT
    python -m tmg.analysis.perturb_replay summarize OUT_A/rollouts.csv OUT_B/rollouts.csv --out table.json

``run`` writes ``references.csv`` (one row per demonstration: reference success, the zero-error reconversion check,
segment bounds by both rules) and ``rollouts.csv`` (one row per perturbed rollout) into ``--out`` and resumes: demonstrations
already in ``references.csv`` are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REFERENCE_FIELDS = ["label", "task", "demo", "segment", "rule", "steps", "seg_start", "seg_end", "stored_start", "stored_end",
                    "signal_start", "signal_end", "ref_success_any", "ref_success_final", "zero_success_any",
                    "zero_max_ee_dev_mm", "error"]
ROLLOUT_FIELDS = ["label", "task", "demo", "segment", "seg_start", "seg_end", "magnitude_mm", "direction", "dx", "dy", "dz",
                  "success_any", "success_final", "clip_frac", "goal_err_mm", "ee_disp_mm", "error"]


# ----------------------------------------------------------------------------------------------- simulator-free parts
def unit_directions(n: int, seed: int) -> np.ndarray:
    """``n`` directions uniform on the unit sphere (normalised Gaussian draws of ``seed``), shape (n, 3)."""
    v = np.random.default_rng(seed).normal(size=(int(n), 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def select_demos(keys, n: int, seed: int) -> list[str]:
    """``n`` demo keys drawn uniformly without replacement with ``seed`` (all when there are fewer), in draw order.
    The keys are sorted first, so the draw does not depend on the file's key order."""
    keys = sorted(keys, key=lambda k: (len(k), k))
    if n >= len(keys):
        return keys
    idx = np.random.default_rng(seed).choice(len(keys), size=int(n), replace=False)
    return [keys[i] for i in idx]


def stored_segment(subtask_of_step, subtask: int) -> tuple[int, int] | None:
    """``[start, end)`` of the steps labelled ``subtask``; None when there are none.

    Raises:
        ValueError: the labelled steps are not contiguous.
    """
    steps = np.flatnonzero(np.asarray(subtask_of_step) == int(subtask))
    if steps.size == 0:
        return None
    if steps[-1] - steps[0] + 1 != steps.size:
        raise ValueError(f"subtask {subtask} is not one contiguous run of steps")
    return int(steps[0]), int(steps[-1]) + 1


def signal_segment(first_on: dict, signals: list, subtask: int, steps: int) -> tuple[int, int] | None:
    """``[start, end)`` of subtask ``subtask`` from the first step each termination signal turned on (``first_on``,
    -1 when never; ``signals`` the task's signal per subtask, None for the last): from the step after the previous
    subtask's signal to the step after this one's (the end when it has none). None when a needed signal never fired."""
    k = int(subtask)
    if k == 0:
        start = 0
    else:
        prev = first_on.get(str(signals[k - 1]), -1)
        if prev < 0:
            return None
        start = prev + 1
    own = signals[k] if k < len(signals) else None
    if own is None:
        end = int(steps)
    else:
        on = first_on.get(str(own), -1)
        if on < 0:
            return None
        end = on + 1
    return (start, end) if end > start else None


@dataclass(frozen=True)
class PositionScale:
    """The position part of a robosuite controller's action scaling: ``delta = (clip(a) - a_in) * scale + d_out``."""

    in_min: np.ndarray
    in_max: np.ndarray
    out_min: np.ndarray
    out_max: np.ndarray

    @classmethod
    def of_controller(cls, controller) -> PositionScale:
        def first3(v):      # robosuite stores a scalar or one value per action dimension (position first)
            return np.resize(np.atleast_1d(np.asarray(v, dtype=float)), 3)

        return cls(first3(controller.input_min), first3(controller.input_max), first3(controller.output_min), first3(controller.output_max))

    @property
    def scale(self) -> np.ndarray:
        return np.abs(self.out_max - self.out_min) / np.abs(self.in_max - self.in_min)

    def to_action(self, delta) -> tuple[np.ndarray, bool]:
        """The position action that commands ``delta`` (m), clipped to the input range; also whether it was clipped."""
        a = (np.asarray(delta, float) - (self.out_max + self.out_min) / 2.0) / self.scale + (self.in_max + self.in_min) / 2.0
        clipped = bool(np.any(a < self.in_min) or np.any(a > self.in_max))
        return np.clip(a, self.in_min, self.in_max), clipped

    def to_delta(self, action) -> np.ndarray:
        a = np.clip(np.asarray(action, float)[:3], self.in_min, self.in_max)
        return (a - (self.in_max + self.in_min) / 2.0) * self.scale + (self.out_max + self.out_min) / 2.0


def offset_at(t: int, segment: tuple[int, int], offset: np.ndarray) -> np.ndarray | None:
    """The target shift at step ``t``: None before the segment (play the recorded action), ``offset`` inside it,
    zero after it (track the reference goal)."""
    start, end = segment
    if t < start:
        return None
    return np.asarray(offset, float) if t < end else np.zeros(3)


def ci95(values) -> tuple[float, float, float]:
    """Mean and normal-approximation 95% interval (clipped to [0, 1]) of per-demonstration success fractions."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    h = 1.96 * float(v.std(ddof=1)) / np.sqrt(v.size) if v.size > 1 else 0.0
    return m, max(0.0, m - h), min(1.0, m + h)


def summarize_rows(rows: list[dict]) -> list[dict]:
    """Success per (label, task, segment, magnitude): mean over demonstrations of the per-demonstration success fraction
    over directions, with its 95% interval; rows with an error are left out and counted."""
    groups: dict[tuple, dict[str, list[int]]] = {}
    errors: dict[tuple, int] = {}
    for r in rows:
        key = (r["label"], r["task"], int(r["segment"]), float(r["magnitude_mm"]))
        if r.get("error"):
            errors[key] = errors.get(key, 0) + 1
            continue
        groups.setdefault(key, {}).setdefault(r["demo"], []).append(int(r["success_any"]))
    out = []
    for key in sorted(groups):
        per_demo = [float(np.mean(v)) for v in groups[key].values()]
        m, lo, hi = ci95(per_demo)
        out.append({"label": key[0], "task": key[1], "segment": key[2], "magnitude_mm": key[3], "demos": len(per_demo),
                    "rollouts": int(sum(len(v) for v in groups[key].values())), "errors": errors.get(key, 0),
                    "success": m, "ci_low": lo, "ci_high": hi})
    return out


# ------------------------------------------------------------------------------------------------------ simulator part
class Replayer:
    """The generation environment of one dataset (low-dim) and the replays of its demonstrations."""

    def __init__(self, dataset: Path, task: str, scene: str, generator: str = "mimicgen"):
        from tmg.config import compose, resolved
        from tmg.evaluation.rollout import scene_env
        from tmg.generation.simulators.robosuite import env_interface, interface_name

        plain = resolved(compose("resets", [f"generator={generator}", f"task={task}", f"scene={scene}", f"dataset={dataset}"]))
        self.task = plain["task"]
        observation = {"cameras": [], "image_size": [84, 84], "robot_state": list(self.task.get("robot_state") or []),
                       "object_state": list(self.task.get("object_state") or [])}
        self.env = scene_env(plain, self.task, plain["scene"], observation)
        self.robot = self.env.env.robots[0]
        self.scale = PositionScale.of_controller(self.robot.controller)
        self.signals = list(self.task.get("subtask_term_signals") or [])
        self.interface = env_interface(interface_name(self.task), self.env.env) if any(s is not None for s in self.signals) else None

    def _restore(self, states, model) -> None:
        from tmg.evaluation.rollout import sync_controllers

        self.env.reset_to({"states": np.asarray(states[0]), "model": model})
        sync_controllers(self.env)

    def _ee(self) -> np.ndarray:
        sim = self.env.env.sim
        sim.forward()
        return np.array(sim.data.site_xpos[sim.model.site_name2id(self.robot.controller.eef_name)])

    def _goal(self) -> np.ndarray:
        return np.array(self.robot.controller.goal_pos, dtype=float)

    def reference(self, states, actions, model) -> dict:
        """Replay the recorded actions; per step the end effector before the action and the controller goal after it,
        the first step each termination signal was on, and success."""
        self._restore(states, model)
        ee, goals, any_ok, signal_log = [], [], False, {}
        for t, a in enumerate(actions):
            ee.append(self._ee())
            self.env.step(np.asarray(a, dtype=float))
            goals.append(self._goal())
            if self.interface is not None:
                for name, on in self.interface.get_subtask_term_signals().items():
                    if on and str(name) not in signal_log:
                        signal_log[str(name)] = t
            any_ok = any_ok or bool(self.env.is_success()["task"])
        final_ok = bool(self.env.is_success()["task"])
        first_on = {str(s): signal_log.get(str(s), -1) for s in self.signals if s is not None}
        return {"ee": np.asarray(ee), "goal": np.asarray(goals), "success_any": any_ok, "success_final": final_ok,
                "first_on": first_on}

    def perturbed(self, states, actions, model, ref: dict, segment: tuple[int, int], offset, probe_steps: int = 10) -> dict:
        """Replay with the commanded target shifted by ``offset`` (m) inside ``segment`` (module docstring)."""
        self._restore(states, model)
        offset = np.asarray(offset, float)
        any_ok, clipped, seg_steps, goal_err, ee_disp, max_dev = False, 0, 0, 0.0, float("nan"), 0.0
        probe_t = min(segment[0] + int(probe_steps), segment[1] - 1)
        for t, a in enumerate(actions):
            ee_now = self._ee()
            max_dev = max(max_dev, float(np.linalg.norm(ee_now - ref["ee"][t])))
            if t == probe_t:
                ee_disp = float(np.linalg.norm(ee_now - ref["ee"][t]))
            shift = offset_at(t, segment, offset)
            act = np.array(a, dtype=float)
            if shift is not None:
                target = ref["goal"][t] + shift
                act[:3], was_clipped = self.scale.to_action(target - ee_now)
                if t < segment[1]:
                    seg_steps += 1
                    clipped += int(was_clipped)
            self.env.step(act)
            if shift is not None and t < segment[1]:
                goal_err = max(goal_err, float(np.linalg.norm(self._goal() - target)))
            any_ok = any_ok or bool(self.env.is_success()["task"])
        return {"success_any": any_ok, "success_final": bool(self.env.is_success()["task"]),
                "clip_frac": clipped / max(seg_steps, 1), "goal_err_mm": 1000 * goal_err, "ee_disp_mm": 1000 * ee_disp,
                "max_ee_dev_mm": 1000 * max_dev}


def _read_demo(f, key: str) -> tuple[np.ndarray, np.ndarray, str | None, np.ndarray | None]:
    g = f["data"][key]
    actions = g["actions_executed"][()] if "actions_executed" in g else g["actions"][()]
    model = g.attrs.get("model_file")
    if isinstance(model, bytes):
        model = model.decode()
    sub = g["subtask_of_step"][()] if "subtask_of_step" in g else None
    return g["states"][()], actions, model, sub


_WORKER: dict = {}


def _init_worker(args: dict) -> None:
    import h5py

    _WORKER["args"] = args
    _WORKER["replayer"] = Replayer(Path(args["dataset"]), args["task"], args["scene"], args["generator"])
    _WORKER["file"] = h5py.File(args["dataset"], "r")


def _one_demo(key: str) -> tuple[dict, list[dict]]:
    a, rp, f = _WORKER["args"], _WORKER["replayer"], _WORKER["file"]
    base = {"label": a["label"], "task": a["task"], "demo": key, "segment": a["segment"]}
    ref_row = dict(base, rule=a["rule"], error="")
    rows = []
    try:
        states, actions, model, sub = _read_demo(f, key)
        ref = rp.reference(states, actions, model)
        stored = stored_segment(sub, a["segment"]) if sub is not None else None
        signal = signal_segment(ref["first_on"], rp.signals, a["segment"], len(actions))
        segment = stored if a["rule"] == "stored" else signal
        ref_row.update(steps=len(actions), stored_start=stored[0] if stored else "", stored_end=stored[1] if stored else "",
                       signal_start=signal[0] if signal else "", signal_end=signal[1] if signal else "",
                       seg_start=segment[0] if segment else "", seg_end=segment[1] if segment else "",
                       ref_success_any=int(ref["success_any"]), ref_success_final=int(ref["success_final"]))
        if segment is None:
            ref_row["error"] = f"no segment {a['segment']} by rule {a['rule']}"
            return ref_row, rows
        zero = rp.perturbed(states, actions, model, ref, segment, np.zeros(3))
        ref_row.update(zero_success_any=int(zero["success_any"]), zero_max_ee_dev_mm=round(zero["max_ee_dev_mm"], 6))
        if not ref["success_any"] and not a["all_demos"]:
            return ref_row, rows
        for mm in a["magnitudes_mm"]:
            dirs = [(0, np.zeros(3))] if mm == 0 else list(enumerate(a["directions"]))
            for d, u in dirs:
                row = dict(base, seg_start=segment[0], seg_end=segment[1], magnitude_mm=mm, direction=d,
                           dx=round(float(u[0]), 6), dy=round(float(u[1]), 6), dz=round(float(u[2]), 6), error="")
                try:
                    res = zero if mm == 0 else rp.perturbed(states, actions, model, ref, segment, u * mm / 1000.0, a["probe_steps"])
                    row.update(success_any=int(res["success_any"]), success_final=int(res["success_final"]),
                               clip_frac=round(res["clip_frac"], 4), goal_err_mm=round(res["goal_err_mm"], 4),
                               ee_disp_mm=round(res["ee_disp_mm"], 4))
                except Exception:  # noqa: BLE001  a simulator failure is recorded, not a crash of the whole run
                    row["error"] = traceback.format_exc(limit=2).replace("\n", " | ")
                rows.append(row)
    except Exception:  # noqa: BLE001
        ref_row["error"] = traceback.format_exc(limit=3).replace("\n", " | ")
    return ref_row, rows


def _append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
        fh.flush()


def _read_csv(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def run(ns: argparse.Namespace) -> None:
    import multiprocessing

    import h5py

    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(ns.dataset, "r") as f:
        keys = list(f["data"].keys())
    demos = select_demos(keys, ns.demos, ns.demo_seed)
    done = {r["demo"] for r in _read_csv(out / "references.csv")}
    todo = [k for k in demos if k not in done]
    args = {"dataset": str(ns.dataset), "label": ns.label, "task": ns.task, "scene": ns.scene, "generator": ns.generator,
            "segment": int(ns.segment), "rule": ns.segment_rule, "magnitudes_mm": [float(m) for m in ns.magnitudes_mm],
            "directions": unit_directions(ns.directions, ns.direction_seed), "probe_steps": int(ns.probe_steps),
            "all_demos": bool(ns.all_demos)}
    spec = {k: v for k, v in vars(ns).items() if k != "func"}
    spec.update(selected=demos, directions_xyz=args["directions"].tolist(), python=sys.executable)
    (out / "spec.json").write_text(json.dumps(spec, indent=2, default=str) + "\n")
    print(f"[perturb] {ns.label}: {len(demos)} demos selected, {len(todo)} to do, {ns.workers} workers -> {out}", flush=True)
    if not todo:
        return
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(int(ns.workers), initializer=_init_worker, initargs=(args,)) as pool:
        for i, (ref_row, rows) in enumerate(pool.imap_unordered(_one_demo, todo), 1):
            _append_csv(out / "rollouts.csv", ROLLOUT_FIELDS, rows)
            _append_csv(out / "references.csv", REFERENCE_FIELDS, [ref_row])     # last: a demo counts as done once its rollouts are in
            if i % 10 == 0 or i == len(todo):
                print(f"[perturb] {ns.label}: {i}/{len(todo)} demos", flush=True)


def summarize(ns: argparse.Namespace) -> None:
    rows = [r for p in ns.csv for r in _read_csv(Path(p))]
    table = summarize_rows(rows)
    for r in table:
        print(f"{r['label']:>24} {r['task']:>22} seg{r['segment']} {r['magnitude_mm']:>4.1f} mm  "
              f"{100 * r['success']:6.1f} % [{100 * r['ci_low']:5.1f}, {100 * r['ci_high']:5.1f}]  demos {r['demos']}  errors {r['errors']}")
    if ns.out:
        Path(ns.out).write_text(json.dumps(table, indent=2) + "\n")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m tmg.analysis.perturb_replay", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="replay demonstrations with shifted insertion targets")
    r.add_argument("--dataset", required=True, type=Path)
    r.add_argument("--label", required=True, help="name of the arm in the output rows (e.g. official, skillmix)")
    r.add_argument("--task", required=True)
    r.add_argument("--scene", default="ours")
    r.add_argument("--generator", default="mimicgen")
    r.add_argument("--segment", type=int, required=True, help="subtask index whose segment gets the target error")
    r.add_argument("--segment-rule", choices=("stored", "signal"), default="stored")
    r.add_argument("--demos", type=int, default=200)
    r.add_argument("--demo-seed", type=int, default=0)
    r.add_argument("--magnitudes-mm", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5])
    r.add_argument("--directions", type=int, default=20)
    r.add_argument("--direction-seed", type=int, default=0)
    r.add_argument("--probe-steps", type=int, default=10, help="segment step at which ee_disp_mm is read")
    r.add_argument("--all-demos", action="store_true", help="also perturb demonstrations whose reference replay failed")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", required=True, type=Path)
    r.set_defaults(func=run)
    s = sub.add_parser("summarize", help="success vs error size per arm from rollouts.csv files")
    s.add_argument("csv", nargs="+")
    s.add_argument("--out", default=None)
    s.set_defaults(func=summarize)
    ns = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    ns.func(ns)


if __name__ == "__main__":
    main()
