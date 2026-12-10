#!/usr/bin/env python3
"""Merge method entries from raw Tempora result files into one raw results file.

Usage: merge_raw.py OUT SRC.json:key[:newkey] [SRC.json:key[:newkey] ...]
"""
import json
import sys

out_path = sys.argv[1]
merged = {}
for spec in sys.argv[2:]:
    parts = spec.split(":")
    src, key = parts[0], parts[1]
    newkey = parts[2] if len(parts) > 2 else key
    with open(src) as f:
        data = json.load(f)
    if key not in data:
        raise SystemExit(f"{src} has no method '{key}'")
    merged[newkey] = data[key]
with open(out_path, "w") as f:
    json.dump(merged, f, indent=2)
print(f"wrote {out_path}: {sorted(merged)}")
