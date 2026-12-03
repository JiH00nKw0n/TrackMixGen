import json, sys, numpy as np
def load(p):
    try:
        return json.load(open(p))
    except OSError:
        return None
for tag in ("sub", "full"):
    runs = {n: load(f"{tag}_{n}.json") for n in ("old", "new_w8", "new_w1", "new_w16")}
    for n, r in runs.items():
        if r:
            st = r["stages"]
            print(tag, n, "demos", r.get("demos"), "frames", r.get("frames"), "total_s", r["total_s"], "peak_rss_gb", r["peak_rss_gb"],
                  {k: (v["wall_s"], v["cpu_s"], v["peak_rss_gb_so_far"]) for k, v in st.items()}, "complete", "items_sha1" in r and "20_batches" in st)
    o, n = runs["old"], runs["new_w8"]
    if o and n and "items_sha1" in o and "items_sha1" in n:
        print(tag, "items equal:", o["items_sha1"] == n["items_sha1"], o["items"] == n["items"])
        for k in o["stats"]:
            d = {s: float(np.abs(np.array(o["stats"][k][s]) - np.array(n["stats"][k][s])).max()) for s in o["stats"][k]}
            print(tag, "stats max abs diff", k, d)
            if "images" in k:
                print(tag, "  old mean/std", o["stats"][k]["mean"], o["stats"][k]["std"], "new mean/std", n["stats"][k]["mean"], n["stats"][k]["std"])
