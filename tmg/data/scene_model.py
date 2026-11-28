"""The scene XML of a demonstration that stores none (no ``model_file``), rebuilt from its own stored states.

A robosuite reset can place fixtures through the XML only (Square: the pegs of the arena). A dataset whose demonstrations
store no ``model_file`` keeps those placements nowhere but in what the states show: a demonstration restored in a freshly
reset environment draws the fixture at the environment's default spot. When the task says where a fixture ends up
relative to a movable object at some step (the Square nut rests on peg1 at success), the fixture can be put back there:

    task.scene_model.place_bodies:
      - {body: peg1, at_body: SquareNut_main, step: -1, axes: [x, y]}

``body`` (an XML body) is moved so that its world coordinates ``axes`` equal those of ``at_body`` in the demonstration's
stored state ``step`` (index into the states, negative from the end); its other coordinates and everything else in the
XML are kept. The new position is written in the frame of the body's parent, so a fixture below a moved or rotated
parent is placed right too. Placements apply in order, each on the XML the previous ones produced.

The base XML is the one the environment builds at a reset, so whatever that reset randomizes through the XML must be
covered by ``place_bodies``; anything else would differ between demonstrations and processes (Square: only the pegs).

Reading a body pose needs a simulator: ``BodyProbe`` loads an XML, restores one state and returns world poses. ``tmg
rerender`` uses its evaluation environment (``tmg.data.rerender.EnvStateRenderer``); the verification against the stored
frames then decides whether the rebuilt scene reproduces the dataset.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}


class SceneModelError(ValueError):
    """The scene XML cannot be rebuilt as configured (unknown body or axis, a step outside the states)."""


@dataclass(frozen=True)
class BodyPlacement:
    """One ``place_bodies`` entry (module docstring)."""

    body: str                       # XML body that is moved
    at_body: str                    # simulator body whose world position gives the new coordinates
    step: int = -1                  # stored state the position is read from (negative counts from the end)
    axes: tuple[str, ...] = ("x", "y")

    @classmethod
    def from_mapping(cls, m: Mapping) -> BodyPlacement:
        m = dict(m)
        unknown, missing = set(m) - {"body", "at_body", "step", "axes"}, {"body", "at_body"} - set(m)
        if unknown or missing:
            raise SceneModelError(f"place_bodies entry {m}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
        axes = m.get("axes", ("x", "y"))
        if isinstance(axes, str):
            raise SceneModelError(f"place_bodies {m['body']}: axes must be a list such as [x, y], got {axes!r}")
        return cls(body=str(m["body"]), at_body=str(m["at_body"]), step=int(m.get("step", -1)), axes=tuple(str(a) for a in axes))

    def __post_init__(self):
        unknown = [a for a in self.axes if a not in AXES]
        if unknown or not self.axes:
            raise SceneModelError(f"place_bodies {self.body}: axes must be a non-empty subset of {list(AXES)}, got {list(self.axes)}")


@dataclass(frozen=True)
class SceneModelSpec:
    """``task.scene_model``: how the scene XML of a demonstration without ``model_file`` is rebuilt (empty: it is not)."""

    place_bodies: tuple[BodyPlacement, ...] = ()

    @classmethod
    def from_mapping(cls, m: Mapping | None) -> SceneModelSpec:
        m = dict(m or {})
        unknown = set(m) - {"place_bodies"}
        if unknown:
            raise SceneModelError(f"scene_model: unknown keys {sorted(unknown)}")
        return cls(place_bodies=tuple(BodyPlacement.from_mapping(p) for p in m.get("place_bodies") or ()))

    def __bool__(self) -> bool:
        return bool(self.place_bodies)

    def as_dict(self) -> dict:
        """Plain form for plans and provenance records."""
        return {"place_bodies": [{**asdict(p), "axes": list(p.axes)} for p in self.place_bodies]}


class BodyProbe(Protocol):
    """World poses of bodies with one XML loaded and one stored state restored."""

    def __call__(self, model: str, state: np.ndarray, bodies: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{body: (position (3,), rotation matrix (3, 3))}`` in world coordinates."""


def _find_body(root: ET.Element, name: str) -> tuple[ET.Element, ET.Element]:
    """``(body, parent)`` of the one ``<body name=name>`` of the XML."""
    found = [(child, parent) for parent in root.iter() for child in parent if child.tag == "body" and child.get("name") == name]
    if len(found) != 1:
        raise SceneModelError(f"the scene XML has {len(found)} bodies named {name!r} (need exactly one)")
    return found[0]


def body_parent(model: str, body: str) -> str | None:
    """Name of the body's parent body, or None when it hangs from ``worldbody``."""
    _, parent = _find_body(ET.fromstring(model), body)
    return parent.get("name") if parent.tag == "body" else None


def set_body_pos(model: str, body: str, pos) -> str:
    """The XML with ``<body name=body>``'s ``pos`` attribute replaced by ``pos`` (3 values, the parent's frame)."""
    root = ET.fromstring(model)
    element, _ = _find_body(root, body)
    element.set("pos", " ".join(f"{float(v):.6g}" for v in np.asarray(pos, float).reshape(3)))
    return ET.tostring(root, encoding="unicode")


def placed_position(world: np.ndarray, anchor: np.ndarray, axes, parent_pos: np.ndarray, parent_rot: np.ndarray) -> np.ndarray:
    """The body's position in its parent's frame after its world coordinates ``axes`` are set to the anchor's."""
    target = np.array(world, float)
    for a in axes:
        target[AXES[a]] = anchor[AXES[a]]
    return np.asarray(parent_rot, float).T @ (target - np.asarray(parent_pos, float))


def rebuild_model(base: str, states: np.ndarray, spec: SceneModelSpec, probe: BodyProbe) -> str:
    """``base`` with every placement of ``spec`` applied for the demonstration whose stored states are ``states``.

    Raises:
        SceneModelError: a placement's step lies outside the states, or a body is missing from the XML.
    """
    model = base
    for p in spec.place_bodies:
        if not -len(states) <= p.step < len(states):
            raise SceneModelError(f"place_bodies {p.body}: step {p.step} outside the {len(states)} stored states")
        parent = body_parent(model, p.body)
        poses = probe(model, np.asarray(states[p.step]), [p.body, p.at_body] + ([parent] if parent else []))
        parent_pos, parent_rot = poses[parent] if parent else (np.zeros(3), np.eye(3))
        model = set_body_pos(model, p.body, placed_position(poses[p.body][0], poses[p.at_body][0], p.axes, parent_pos, parent_rot))
    return model
