"""``SyntheticDataGenerator`` for CP-Gen (``demo_aug.generate.main`` of kevin-thankyou-lin/cpgen).

A chunk is one call of CP-Gen's ``main(Config(...))`` with ``n_demos = attempts`` and ``require_n_demos =
False`` (a fixed attempt count, like every other generator here), ``seed = chunk seed``, the task's source file
and constraint annotation, the official source selection (``task.source_indices``, by default the first
demonstration) and our scene's environment class as ``env_name``. The chunk process (``entrypoint.py``)
registers that class and installs the grafts before calling ``main``. Outputs of a chunk::

    <chunk>/generated/successes/*.hdf5, failures/*.hdf5   CP-Gen's per-attempt files (and failure videos)
    <chunk>/generated.hdf5, generated_failures.hdf5       merged successes / failures (states and actions)
    <chunk>/generated_obs.hdf5                            successes with observations rendered from the states
                                                          (robomimic dataset_states_to_obs: both cameras 84x84,
                                                          robot and object state), what ``tmg dataset`` reads
    <chunk>/records/attempts.jsonl, attempt_%06d.npz      our records (every attempt)

The k-th demonstration of ``generated_obs.hdf5`` is the k-th successful attempt (CP-Gen merges the success
files in attempt order). CP-Gen's own hdf5 actions are the noise-free labels; the executed actions are in the
records.

File-name constants: ``GENERATED`` here is CP-Gen's merged success file ``generated.hdf5`` (states and actions, not
what the dataset reads), while the Isaac Lab adapters' ``GENERATED`` of the same value is their recorder's episode file
that the dataset does read; ``GENERATED_OBS`` is the rendered file this adapter's ``demo_layout`` points at.
"""
from __future__ import annotations

import json
from pathlib import Path

from tmg.core.chunks import Chunk
from tmg.core.records import ATTEMPTS_JSONL, RECORDS_DIR
from tmg.generation.base import ChunkSpec
from tmg.generation.generators._shared import count_hdf5_demos, records_summary
from tmg.generation.generators.robosuite_base import RobosuiteGenerator
from tmg.generation.method.fit_layout import FitLayout
from tmg.generation.method.interfaces import Arms

ENTRYPOINT = "tmg.generation.generators.cpgen.entrypoint"
GENERATED_OBS = "generated_obs.hdf5"
GENERATED = "generated.hdf5"
CPGEN_CONFIG = "cpgen_config.json"


class CPGenGenerator(RobosuiteGenerator):
    """The ``SyntheticDataGenerator`` for CP-Gen (see the module docstring)."""

    name = "cpgen"
    entrypoint_module = ENTRYPOINT

    def fetch_sources(self) -> dict:
        from tmg.generation.generators.cpgen.sources import fetch

        return fetch(self.task, self.generator_cfg)

    def all_sources(self) -> bool:
        """selection.all_sources: generate from every source demonstration (one chosen per attempt, or per subtask, see
        ``per_subtask_sources``) instead of demo 0 only."""
        return bool((self.cfg.get("selection") or {}).get("all_sources"))

    def per_subtask_sources(self) -> bool:
        """selection.select_src_per_subtask with every source loaded (selection=ours): the runtime draws a new source
        demonstration at every subtask instead of one per attempt (same rule as MimicGen's selection=ours)."""
        return self.all_sources() and bool((self.cfg.get("selection") or {}).get("select_src_per_subtask"))

    def check_sources(self) -> list[str]:
        """Both the source file and its annotation must exist; with every source in use, the per-demonstration windows too."""
        source, annotation = self.source_path(), Path(str(self.task["annotation"])).expanduser()
        missing = [str(p) for p in (source, annotation) if not p.exists()]
        if not missing and self.all_sources():
            from tmg.generation.generators.cpgen.windows import has_constraint_data

            if not has_constraint_data(str(source)):
                missing.append(f"{source}: no per-demonstration constraint_data (run `tmg sources` for this task)")
        return missing

    def cpgen_config(self, chunk: Chunk, folder: Path) -> dict:
        """Fields of ``demo_aug.generate.Config`` for the chunk (serialized into the chunk spec)."""
        task = self.task
        start, end = (int(v) for v in task.get("source_indices", [0, 1]))
        constraints_path = str(task["annotation"])
        if self.all_sources():
            # selection=ours: every source demonstration is loaded and the runtime picks one per subtask (per attempt without
            # select_src_per_subtask). The demonstrations'
            # own constraint windows (constraint_data groups written by `tmg sources`, windows.py) are read by CP-Gen's
            # load_demos, so the released file (demo 0's windows) is not passed.
            start, end = 0, int(task.get("num_sources") or 0) or None
            constraints_path = None
        cfg = {"seed": int(chunk.seed), "demo_path": str(self.source_path()), "load_demos_start_idx": start,
               "load_demos_end_idx": end, "custom_constraints_path": constraints_path, "n_demos": int(chunk.attempts),
               "require_n_demos": False, "env_name": self.env_name(), "save_dir": str(folder / "generated"),
               "merge_demo_save_path": str(folder / GENERATED), "use_wandb": False}
        cfg.update(dict(task.get("cpgen_config") or {}))
        cfg.update(dict(self.generator_cfg.get("config") or {}))
        return cfg

    def prepare_chunk(self, chunk: Chunk, folder: Path) -> ChunkSpec:
        self.require_generation_config()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.protocol.get("camera_names") not in (None, [], list(self.task.get("cameras", []))):
            raise ValueError("CP-Gen renders its own observations (both task cameras, 84x84) after generation; "
                             "generation.protocol.camera_names must be [] or the task's cameras")
        config = self.cpgen_config(chunk, folder)
        (folder / CPGEN_CONFIG).write_text(json.dumps(config, indent=1))
        return self._spec(
            chunk, folder, scene=self.scene_chain(), generator_config="",
            expected_outputs=[str(folder / RECORDS_DIR / ATTEMPTS_JSONL)],
            extra={"cpgen_config": config, "source_root": str(self.generator_cfg["source_root"]),
                   "graft_hashes": self.graft_hashes(), "all_sources": self.all_sources(),
                   "per_subtask_sources": self.per_subtask_sources(),
                   "resolve_after_bridge": bool(self.generator_cfg["resolve_after_bridge"])})

    def chunk_result(self, spec: ChunkSpec) -> dict | None:
        """Validate the records and count the rendered successes; None when the chunk did not finish."""
        folder = Path(spec.folder)
        summary = records_summary(folder / RECORDS_DIR, int(spec.chunk["attempts"]), check_ok=False)
        if summary is None:
            return None
        successes = summary["successes"]
        rendered = folder / GENERATED_OBS
        exported = count_hdf5_demos(rendered) if rendered.exists() else 0
        if successes and exported != successes:
            return None                      # the post-generation rendering has not finished (or failed)
        return {"attempts": len(summary["lines"]), "successes": successes, "exported_episodes": exported,
                "generated_hdf5": str(rendered) if rendered.exists() else None}

    def prepare_selection(self, chosen, *, pool, output, observation):
        """The authors' noisy-state replay and re-rendering of the chosen successes (``noisy_replay``), when the
        generator config enables it (``noisy_state_replay.enabled``)."""
        cfg = dict(self.generator_cfg.get("noisy_state_replay") or {})
        if not cfg.get("enabled"):
            return chosen, None
        from tmg.generation.generators.cpgen.noisy_replay import replay_selection

        return replay_selection(chosen, pool=Path(pool), output=Path(output), cfg=cfg, observation=observation)

    def fit_layout(self) -> FitLayout:
        """One arm; CP-Gen stops an attempt at its first failed constraint, so an attempt reached a subtask when it went on
        to it; the selected source's poses are in the records."""
        return FitLayout(arms=Arms(), reached="stops_at_failure", source_poses="records")

    def demo_layout(self) -> dict:
        return {"demo_glob": GENERATED_OBS, "image_key": "{cam}_image", "actions_key": "actions", "states_key": "states",
                "labels_from_records": False, "success_only_file": True, "replay_attrs": ["model_file"]}
