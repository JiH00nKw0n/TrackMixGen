#!/bin/bash
# OLD, NEW: two TrackMixGen checkouts (before and after the loader change); DS: an image dataset (.hdf5); B: this folder
: "${OLD:?checkout before}" "${NEW:?checkout after}" "${DS:?dataset hdf5}"; B=${B:-$(cd "$(dirname "$0")" && pwd)}
cd "$B"
echo 1000 > /proc/$$/oom_score_adj 2>/dev/null     # if memory runs out, this benchmark is the one to go
[ -n "${TMG_ENV_SH:-}" ] && source "$TMG_ENV_SH" train     # the environment with numpy, h5py and the train packages
export CUDA_VISIBLE_DEVICES=""
echo "== info $(date '+%F %T') host $(hostname) nproc $(nproc) load $(cat /proc/loadavg)"
free -g | head -2
for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.high /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.swap.max /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory/memory.usage_in_bytes; do [ -r $f ] && echo "$f $(cat $f)"; done
grep -E "^(anon|file|active_file|inactive_file) " /sys/fs/cgroup/memory.stat 2>/dev/null
python -c "import sys, numpy, h5py; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'h5py', h5py.__version__, 'hdf5', h5py.version.hdf5_version)"
echo "headroom_gb $(python headroom.py)"
echo "== pytest (new tree) $(date '+%T')"
(cd "$NEW" && python -m pytest -q -p no:cacheprovider tests/unit/test_data.py tests/unit/test_trainer.py tests/unit/test_policy.py tests/unit/test_isaaclab_eval.py 2>&1 | tail -15)
echo "== warm the page cache $(date '+%T')"
( time cat "$DS" > /dev/null ) 2>&1 | grep real
bench() {  # name tree args...
  local name=$1 tree=$2; shift 2
  echo "== $name $(date '+%T') headroom_gb $(python headroom.py)"
  PYTHONPATH="$tree" timeout 3000 python bench_load.py "$DS" "$name.json" "$@" > "$name.log" 2>&1
  echo "   exit $? $(grep -c . "$name.log") log lines; $(grep '\[bench\] done' "$name.log" | cut -c1-12)"
}
bench sub_old "$OLD" --demos 100
bench sub_new_w8 "$NEW" --demos 100 --workers 8
bench sub_new_w1 "$NEW" --demos 100 --workers 1
bench sub_new_w16 "$NEW" --demos 100 --workers 16
room=$(python headroom.py)
if [ "$room" -ge 80 ]; then bench full_new_w8 "$NEW" --workers 8; else echo "== full_new skipped: headroom $room GiB < 80"; fi
room=$(python headroom.py)
if [ "$room" -ge 150 ]; then bench full_old "$OLD"; else echo "== full_old skipped: headroom $room GiB < 150 (the old loader peaks near 125 GiB)"; fi
echo "== summary $(date '+%T')"
python compare.py 2>&1
echo "== DONE $(date '+%F %T')"
