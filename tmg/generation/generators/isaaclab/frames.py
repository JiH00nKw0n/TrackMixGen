"""Camera frames captured by the Isaac Lab runtimes per step, for the records (``records/images*_%06d.npz``).

Isaac Lab's recorder stores the ``policy`` observation group only. Frames that are not in it are read by the runtime from
``env.obs_buf`` right before each step (the observation the step's action answers) and written for successful attempts:

- the task's cameras at the task's image size when the environment keeps them outside the policy group (AutoData's
  stack: Arena's head camera, our Pick Place cameras): ``images_%06d.npz``;
- the task's cameras at every further image size of ``generation.protocol.extra_image_sizes`` (both stacks):
  ``images_<h>x<w>_%06d.npz``, so that one generation yields the datasets of two image sizes from the same
  demonstrations and no stored state has to be drawn again.

A ``FrameStream`` is one such file: its image size and whether the camera's term of that size is read where the
environment has one (``simulators.isaaclab.add_sized_cameras`` adds such a term for a camera that renders the task's size
directly; a camera stored resized has none, and its own frame is resized, as ``apply_camera_size`` says for evaluation).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmg.core.records import IMAGES_FORMAT, record_file, sized_images_format
from tmg.data.images import resize_frames, to_uint8_frame
from tmg.generation.simulators.isaaclab import sized_camera_term, to_numpy


@dataclass(frozen=True)
class FrameStream:
    """One records file of camera frames per attempt (module docstring)."""

    file_format: str                       # ``record_file`` pattern of the attempt's file
    size: tuple[int, int] | None           # (height, width) the frames are stored at; None: as the term delivers them
    sized_terms: bool = False              # read the camera's term of ``size`` where the environment has one

    @classmethod
    def stored(cls, image_size) -> FrameStream:
        """The task's cameras at the task's image size (``images_%06d.npz``)."""
        return cls(IMAGES_FORMAT, tuple(int(v) for v in image_size) if image_size else None)

    @classmethod
    def sized(cls, image_size) -> FrameStream:
        """The task's cameras at a further image size (``images_<h>x<w>_%06d.npz``)."""
        size = tuple(int(v) for v in image_size)
        return cls(sized_images_format(size), size, sized_terms=True)

    def term(self, cam: str, groups: dict) -> str:
        """The observation term this stream reads for ``cam``: its term of ``size`` when a group has one, else its own."""
        if self.sized_terms:
            sized = sized_camera_term(cam, self.size)
            if any(isinstance(g, dict) and sized in g for g in groups.values()):
                return sized
        return cam


def term_frame(groups: dict, term: str, env_id: int) -> np.ndarray:
    """The ``(H, W, 3)`` uint8 frame of observation term ``term`` (any group) of one environment.

    Raises:
        KeyError: no observation group has the term.
    """
    group = next((g for g in groups.values() if isinstance(g, dict) and term in g), None)
    if group is None:
        raise KeyError(f"camera {term!r} is in no observation group ({list(groups)}); was the environment built with cameras?")
    return to_uint8_frame(np.asarray(to_numpy(group[term][env_id])))


class FrameCapture:
    """Frames of ``cameras`` per step of one attempt, one list per stream and camera; written when the attempt succeeded."""

    def __init__(self, cameras: Sequence[str], streams: Sequence[FrameStream]):
        self.cameras = [str(c) for c in cameras]
        self.streams = list(streams) if self.cameras else []
        self._frames: list[dict[str, list[np.ndarray]]] = []
        self.begin()

    def __bool__(self) -> bool:
        return bool(self.streams)

    def begin(self) -> None:
        """Start an attempt: forget the frames of the one before."""
        self._frames = [{cam: [] for cam in self.cameras} for _ in self.streams]

    def capture(self, env, env_id: int) -> None:
        """Read every stream's cameras from ``env.obs_buf`` for the current step."""
        if not self.streams:
            return
        groups = getattr(env, "obs_buf", None) or {}
        for stream, frames in zip(self.streams, self._frames):
            for cam in self.cameras:
                frame = term_frame(groups, stream.term(cam, groups), env_id)
                frames[cam].append(resize_frames(frame, stream.size) if stream.size else frame)

    def steps(self) -> int:
        """Frames captured per camera in this attempt (0 without streams)."""
        return min((len(f) for frames in self._frames for f in frames.values()), default=0)

    def save(self, records_dir: Path, attempt: int) -> list[Path]:
        """Write each stream's file of the attempt (one ``(T, H, W, 3)`` uint8 array per camera); nothing when no frame
        was captured. Returns the files written."""
        if not self.steps():
            return []
        written = []
        for stream, frames in zip(self.streams, self._frames):
            path = record_file(Path(records_dir), stream.file_format, attempt)
            np.savez_compressed(path, **{cam: np.stack(f) for cam, f in frames.items()})
            written.append(path)
        return written
