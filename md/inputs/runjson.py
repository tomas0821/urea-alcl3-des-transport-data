#!/usr/bin/env python3
"""Create or update run.json: runjson.py FILE [--init] key=value ... (numbers stored as numbers).
--init refuses to overwrite a run.json that already exists."""
import json, os, sys
path, args = sys.argv[1], sys.argv[2:]
init = "--init" in args
args = [a for a in args if a != "--init"]
if init and os.path.exists(path):
    sys.exit(f"ABORT: {path} exists")
d = {} if init else json.load(open(path))
for kv in args:
    k, v = kv.split("=", 1)
    for cast in (int, float):
        try:
            v = cast(v); break
        except ValueError:
            pass
    d[k] = v
tmp = path + ".tmp"
json.dump(d, open(tmp, "w"), indent=1)
os.replace(tmp, path)
