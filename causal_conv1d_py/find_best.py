"""
Parse sweep_results.json and print the best config per benchmark shape.

Usage:
    python find_best.py [sweep_results.json]
"""

import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "sweep_results.json"

with open(path) as f:
    results = json.load(f)

# Group passing results by shape
by_shape: dict[str, list] = defaultdict(list)
for r in results:
    if r.get("status") != "ok":
        continue
    key = f"B={r['shape']['B']},D={r['shape']['D']},S={r['shape']['S']},W={r['shape']['W']}"
    by_shape[key].append(r)

# Print best per shape
for shape_str, entries in sorted(by_shape.items()):
    best = min(entries, key=lambda r: r["timing"]["median_ms"])
    s = best["shape"]
    c = best["config"]
    t = best["timing"]

    print(f"\n{'='*60}")
    print(f"Shape: ({s['B']}, {s['D']}, {s['S']}, {s['W']})")
    print(f"  median: {t['median_ms']:.4f} ms  |  best: {t['best_ms']:.4f} ms  |  mean: {t['mean_ms']:.4f} ms")
    print(f"  Config for submission.py:")

    # Build the helion.Config(...) string
    parts = [f"block_sizes=[{c['block_sizes'][0]}, {c['block_sizes'][1]}]"]
    parts.append(f"num_warps={c['num_warps']}")
    parts.append(f"num_stages={c['num_stages']}")
    for key in ("static_ranges", "indexing", "l2_groupings", "pid_type"):
        if c.get(key) is not None:
            parts.append(f"{key}={c[key]!r}")

    shape_tuple = f"({s['B']}, {s['D']}, {s['S']}, {s['W']})"
    print(f"    {shape_tuple}: helion.Config({', '.join(parts)}),")

    # Show top 5
    top5 = sorted(entries, key=lambda r: r["timing"]["median_ms"])[:5]
    if len(top5) > 1:
        print(f"  Top 5:")
        for i, r in enumerate(top5):
            rc = r["config"]
            print(f"    {i+1}. {r['timing']['median_ms']:.4f} ms  bs=[{rc['block_sizes'][0]},{rc['block_sizes'][1]}] warps={rc['num_warps']} stages={rc['num_stages']}")

print(f"\n{'='*60}")
print(f"Total passing: {sum(len(v) for v in by_shape.values())} / {len(results)}")
