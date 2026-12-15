#!/usr/bin/env python3
"""Write a task's source ranking by episode success (tmg/generation/source_ranking.py) from the attempt records of pools
that draw the source uniformly once per attempt:

  scripts/rank_sources.py --generator mimicgen --task coffee --num-sources 10 \\
      --pool <data>/pools/mimicgen/coffee/ours/official/none/pool_robosuite_image \\
      --pool <data>/pools/mimicgen/coffee/ours/official/none/pool_topup \\
      --basis "official selection (uniform once per attempt), method none, scene ours"

The file goes to configs/experiment/generator/<generator>/source_ranking/<task>.yaml (or --out). A pool whose chunks
select otherwise (nearest neighbour, per subtask, any mixing method other than ranked_subset over every source) is
refused. Needs PyYAML (run it inside the generation image, or where the repository's package is installed).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tmg.generation.source_ranking import (
    build_ranking,
    count_pools,
    ranking_path,
    render_ranking,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--num-sources", type=int, required=True, help="the task's num_sources (task config)")
    ap.add_argument("--pool", action="append", required=True, help="pool folder; repeat for several (a chunk name read "
                    "from an earlier pool is skipped)")
    ap.add_argument("--basis", default="", help="one line on what the pools are, written into the file")
    ap.add_argument("--out", type=Path, default=None, help="output file (default: the ranking file of the task)")
    args = ap.parse_args(argv)
    counts = count_pools([Path(p) for p in args.pool], args.num_sources)
    content = build_ranking(args.generator, args.task, counts, basis=args.basis)
    out = args.out or ranking_path(f"{args.generator}/{args.task}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_ranking(content))
    print(f"[rank_sources] {out}: {content['attempts']} attempts, rate {content['rate']}, order {content['order']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
