"""Datasets for policy training, independent of the generator that made the demonstrations.

- ``dataset.py``: ``tmg dataset``, which selects successful attempts of a generation pool and writes one
  common hdf5 (images, robot state, action labels, executed and pre-noise actions, states, subtask ids).
- ``rerender.py``: ``tmg rerender``, which renders the camera images of an image dataset again from its stored
  simulator states at another image size (224x224 for π0.5) after checking that the stored frames are reproduced.
- ``scene_model.py``: the scene XML of a demonstration that stores none, rebuilt from its stored states by the task's
  ``scene_model`` block (Square: peg1 under the nut's final position), for ``tmg rerender``.
- ``loader.py``: the in-memory frame dataset the training loop uses for every policy backend; it builds
  LeRobot-style batches (``observation.images.<camera>``, ``observation.state``, ``action``,
  ``action_is_pad``) with temporal stacking by delta indices and computes normalization statistics.
- ``h5read.py``: reads many hdf5 datasets into preallocated arrays with the gzip chunks decompressed on several
  threads (the loader's image read).
- ``images.py``: the resize shared by the dataset writer and the evaluators, the uint8 frame conversion, and the
  rule that finds a camera's key in an ``obs`` group.

π0 trains from the same common hdf5 through ``loader.py`` (task strings in the items); there is no separate LeRobot
export step.
"""
