"""The circulation family's amplitude difference, from the rates alone.

The lattice side of this comparison is measured by measure_gauge_occupation.py.
This is the other side: the same quantity obtained by integrating the transport
equation along the two instantons, with no stationary distribution anywhere in
the calculation.  Both are merged into results/gauge_occupation.json so that the
figure can be drawn from stored numbers rather than from literals.

The instantons are traced outwards from the saddle under the instanton field,
which is the stable direction of that trace, and phi accumulates along the way.
On this family the local Gaussian term of the decomposition vanishes between the
wells, so the amplitude difference is the whole predicted occupation ratio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_jump import TiltedQuartic  # noqa: E402
from vanvleck import trace_instanton  # noqa: E402

RESULTS = ROOT / "results"


def main() -> None:
    path = RESULTS / "gauge_occupation.json"
    data = json.loads(path.read_text())

    pot = TiltedQuartic(t=0.0)
    lo, hi, saddle = pot.wells_and_saddle()

    print("predicted from the rates alone, no lattice")
    print(f"  {'lambda':>7} {'phi_S-phi_lo':>13} {'phi_S-phi_hi':>13}"
          f" {'predicted':>11} {'lattice V=480':>14} {'difference':>11}")
    for key in sorted(data["families"]):
        lam = float(key)
        d_lo, r_lo, _, s_lo = trace_instanton(pot, lam, saddle, lo)
        d_hi, r_hi, _, s_hi = trace_instanton(pot, lam, saddle, hi)
        if s_lo != 1 or s_hi != 1:
            raise SystemExit(f"lambda={lam}: instanton did not reach a well "
                             f"(residuals {r_lo:.1e}/{r_hi:.1e})")
        pred = d_lo - d_hi
        rows = data["families"][key]["rows"]
        largest = max(rows, key=lambda r: r["V"])
        data["families"][key]["predicted_peak_ratio"] = pred
        data["families"][key]["instanton_residuals"] = [r_lo, r_hi]
        print(f"  {lam:7.2f} {d_lo:13.6f} {d_hi:13.6f} {pred:11.6f}"
              f" {largest['d_point']:14.6f} {pred - largest['d_point']:11.2e}")

    path.write_text(json.dumps(data, indent=2))
    print(f"\nmerged into: {path}")


if __name__ == "__main__":
    main()
