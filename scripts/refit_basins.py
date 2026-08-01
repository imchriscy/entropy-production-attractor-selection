"""Recompute the fits in results/basins.json from the volumes already stored there.

The lattice solves are the expensive part and their output is in the file already,
so changing anything about the fitting does not require repeating them.  This
rewrites only the `fits` block, using the same `fit_in_V` the measurement uses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from toggle_basin import fit_in_V  # noqa: E402

path = ROOT / "results" / "basins.json"
data = json.loads(path.read_text())

for name, d in data.items():
    Vs = [r["V"] for r in d["rows"]]
    for key in ("d_point", "d_basin"):
        vals = [r[key] for r in d["rows"]]
        d["fits"][key] = {"three": fit_in_V(Vs, vals, 3),
                          "four": fit_in_V(Vs, vals, 4)}
    print(f"{name}: refitted {len(Vs)} volumes")

path.write_text(json.dumps(data, indent=2))
print(f"rewrote {path}")
