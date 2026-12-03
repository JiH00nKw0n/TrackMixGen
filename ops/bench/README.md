# `ops/bench/`

`load/run.sh` times the dataset loading of `tmg train` (no policy, no GPU) for two checkouts, `OLD` and `NEW`, on one image
dataset `DS`: `bench_load.py` per run (load, statistics, items, 20 batches; JSON with times, peak memory and a checksum of the
items), `compare.py` the summary (items and statistics equal?), `headroom.py` the memory left (a full run starts only with
enough). `TMG_ENV_SH` optionally names the environment script to source. Used on 2026-11-29 for the threaded loader.
