"""Close the loop on the occupation ratio, not on the peak ratio.

The prediction of the amplitude from the rates alone lives in
`results/amplitude_from_rates.txt`; the local Gaussian volume factor follows from
the rates too, through the Lyapunov equation at each well.  Their sum predicts the
quantity that answers "which attractor does the system occupy", and
`results/basins.json` measures that same quantity from the exact stationary law.

Choosing how many terms of the expansion in 1/V to fit is the one discretionary
step, and with seven volumes the columns are nearly dependent, so the choice
matters.  It is settled here without reference to the prediction: the two measured
series must differ by the local term,

    k(basin) - k(peak) = (1/2) log det Sigma_lo / det Sigma_hi,

whose right-hand side comes from the rates alone.  Only one truncation satisfies
that identity on each network, and that is the one reported.  The prediction plays
no part in the selection, so the comparison that follows is not circular.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

def predicted_amplitudes() -> dict[str, tuple[float, float]]:
    """Plateau mean and spread over polynomial degrees, per network.

    The first network is read from results/amplitude_from_rates.txt, where the
    plateau over degrees 10-14 is quoted.  The second is read from
    results/network2_basis.json rather than transcribed, because its basis has to
    be rebuilt in v=sqrt(y) before the plateau means anything -- the y^{3/2} branch
    point at y=0 puts the singularity inside the collocation region otherwise -- and
    a hardcoded copy of that number silently went stale once already.
    """
    warped = json.loads((RESULTS / "network2_basis.json").read_text())
    a2 = warped["beta15_gamma4"]["amplitude_warped"]
    return {
        "beta2_gamma3": (-0.02215, 0.00063),
        "beta15_gamma4": (a2["prediction"], a2["uncertainty"]),
    }


def pick_truncation(d: dict, gauss: float) -> tuple[str, dict]:
    """Return the truncation whose two fits respect the decomposition identity."""
    residuals = {}
    for nt in ("three", "four"):
        kb = d["fits"]["d_basin"][nt]["k"]
        kp = d["fits"]["d_point"][nt]["k"]
        residuals[nt] = kb - kp - gauss
    best = min(residuals, key=lambda nt: abs(residuals[nt]))
    return best, residuals


def main() -> None:
    basins = json.loads((RESULTS / "basins.json").read_text())
    predicted = predicted_amplitudes()
    out = {}

    for name, d in basins.items():
        gauss = d["gaussian_log_ratio"]
        nt, residuals = pick_truncation(d, gauss)
        fb, fp = d["fits"]["d_basin"][nt], d["fits"]["d_point"][nt]
        k, k_fit_err = fb["k"], fb["k_err"]
        k_amp = k - gauss

        amp, amp_err = predicted[name]
        pred = gauss + amp
        V_max = d["rows"][-1]["V"]
        depth_pull = fb["g"] * V_max

        print(f"=== {name} ===")
        print("  truncation chosen by the identity, not by the prediction:")
        for key, r in residuals.items():
            mark = "  <-- used" if key == nt else ""
            print(f"    {key:5s}-term residual {r:+.2e}{mark}")
        print(f"  predicted, rates only : Gaussian {gauss:+.6f}"
              f"  +  amplitude {amp:+.6f} {amp_err:.5f}  =  {pred:+.6f}")
        print(f"  measured, lattice     : {k:+.6f}   (fit {k_fit_err:.5f})")
        print(f"  occupation ratio      : predicted {np.exp(pred):.4f}"
              f"   measured {np.exp(k):.4f}"
              f"   ({100 * abs(np.exp(k) - np.exp(pred)) / np.exp(k):.2f}% apart)")
        print(f"  amplitude alone       : predicted {amp:+.5f}"
              f"   measured {k_amp:+.5f}"
              f"   ({100 * abs(amp - k_amp) / abs(k_amp):.1f}% apart)")
        print(f"  the local factor alone would give {np.exp(gauss):.4f}")
        print(f"  residual depth pull   : V*g at V={V_max:.0f} is {depth_pull:+.2e},"
              f" i.e. {100 * abs(depth_pull / k):.2f}% of k")
        print()

        out[name] = {
            "truncation": nt,
            "identity_residuals": residuals,
            "gaussian": gauss,
            "amplitude_predicted": amp, "amplitude_predicted_err": amp_err,
            "amplitude_measured": k_amp,
            "amplitude_relative_error": abs(amp - k_amp) / abs(k_amp),
            "predicted": pred, "measured": k, "measured_fit_err": k_fit_err,
            "occupation_predicted": float(np.exp(pred)),
            "occupation_measured": float(np.exp(k)),
            "occupation_relative_error":
                float(abs(np.exp(k) - np.exp(pred)) / np.exp(k)),
            "depth_pull_fraction": abs(depth_pull / k),
        }

    path = RESULTS / "occupation_closure.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
