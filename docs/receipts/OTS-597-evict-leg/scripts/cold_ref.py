#!/usr/bin/env python3
"""cold_ref.py BASE MODEL OUT - run 0's conversation A of evict_oversubscribe.py (the first draw of Random(597),
the same on every fresh boot) on a cache-off boot: the cold reference token_sha256 for exactness."""
import json, sys
sys.path.insert(0, sys.argv[4] if len(sys.argv) > 4 else ".")
import evict_oversubscribe as e
from random import Random
conv = e.filler(9000, Random(597))
r = e.stream(sys.argv[1], sys.argv[2], conv, 16)
json.dump(r, open(sys.argv[3], "w"), indent=2)
print(json.dumps(r))
