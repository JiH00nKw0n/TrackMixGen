"""GiB this process can still take: the smaller of the host's MemAvailable and the cgroup's limit minus its non-file use."""
def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None
avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
room = avail
for mx, cur, stat in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat"),
                      ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.stat")):
    limit, used = rd(mx), rd(cur)
    if limit is None or used is None or limit == "max":
        continue
    files = sum(int(l.split()[1]) for l in (rd(stat) or "").splitlines() if l.split()[0] in ("active_file", "inactive_file", "total_active_file", "total_inactive_file")[:2])
    room = min(room, (int(limit) - int(used) + files) / 2**30)
    break
print(int(room))
