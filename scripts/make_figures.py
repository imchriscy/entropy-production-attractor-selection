"""Build the two Letter figures from the stored measurements.

Everything plotted is read from results/, never recomputed here, so the figures
cannot drift away from the numbers quoted in the text.  The file names match the
order the figures appear in: fig_gauge first, fig_measure second.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "mathtext.fontset": "cm",
    "font.family": "serif",
})

BLUE, RED, GREY = "#1f4e9c", "#b3312c", "#666666"
NET = "beta2_gamma3"


def parse_plateau_table(path: Path, tag: str):
    """Pull the (degree, radius, prediction) grid for one network out of the log."""
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(f"=== {tag}"))
    radii = [float(x) for x in lines[start + 1].split()[1:8]]
    rows = {}
    for line in lines[start + 2:]:
        parts = line.split()
        if not parts or not parts[0].isdigit():
            break
        rows[int(parts[0])] = [float(x) for x in parts[1:8]]
    return radii, rows


def figure_gauge():
    """The two gauges: what can be moved, and what cannot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4))

    # (a) circulation gauge: one exact quasipotential, tunable circulation.
    # The lattice columns are the largest volume solved; the predicted column
    # never sees a distribution.  See scripts/measure_gauge_occupation.py and
    # scripts/predict_gauge_amplitude.py.
    g = json.loads((RESULTS / "gauge_occupation.json").read_text())["families"]
    keys = sorted(g, key=float)
    lam = np.array([float(k) for k in keys])
    biggest = [max(g[k]["rows"], key=lambda r: r["V"]) for k in keys]
    lattice = np.array([r["d_basin"] for r in biggest])
    amplitude = np.array([r["d_point"] for r in biggest])
    predicted = np.array([g[k]["predicted_peak_ratio"] for k in keys])

    ax1.axhline(0, color=GREY, lw=0.8, ls="--")
    ax1.plot(lam, lattice, "o", color=BLUE, ms=6.5,
             label=r"lattice $\log(N_{\rm hi}/N_{\rm lo})$")
    ax1.plot(lam, amplitude, "s", color=RED, ms=4.6, mfc="none", mew=1.0,
             label=r"lattice $\varphi_{\rm hi}-\varphi_{\rm lo}$")
    ax1.plot(lam, predicted, "x", color="black", ms=6.5, mew=1.2,
             label="predicted from rates alone")
    ax1.set_xlabel(r"circulation $\lambda$")
    ax1.set_ylabel(r"$\log$ occupation asymmetry")
    ax1.set_xlim(-0.045, 0.465)
    ax1.set_ylim(-0.47, 0.10)
    ax1.legend(loc="lower left", frameon=False, handletextpad=0.4,
               borderpad=0.1, labelspacing=0.35)
    ax1.set_title(r"(a) the two wells are locally identical", loc="left")
    ax1.text(0.97, 0.93, r"$I$ shared exactly ($3\times10^{-16}$); the wells"
             "\n" r"agree to $3\times10^{-10}$ in every"
             "\n" r"local invariant through second order",
             transform=ax1.transAxes, fontsize=7, ha="right", va="top",
             linespacing=1.5,
             bbox=dict(fc="white", ec=GREY, lw=0.5, pad=3))

    # (b) thermodynamic gauge: the process is fixed, sigma is not.
    d = json.loads((RESULTS / "thermo_gauge.json").read_text())
    lo, hi = d["ratio_interval"]
    ax2.axhspan(lo, hi, color=BLUE, alpha=0.16, zorder=0)
    ax2.axhline(1.0, color="black", lw=0.9, ls="--", zorder=2)
    for row in d["rows"]:
        ax2.plot([0.55], [row["ratio"]], "o", color=RED, ms=6.5, zorder=3)
        ax2.annotate(rf"$\sigma_{{\rm lo}}/\sigma_{{\rm hi}}={row['ratio']:.1f}$"
                     rf"  (MEPP picks {'lo' if row['ratio'] > 1 else 'hi'})"
                     if row["ratio"] != 1.0 else
                     rf"$\sigma_{{\rm lo}}/\sigma_{{\rm hi}}=1.0$  (MEPP is silent)",
                     xy=(0.55, row["ratio"]), xytext=(0.70, row["ratio"]),
                     fontsize=7, va="center", color=RED)
    ax2.set_yscale("log")
    ax2.set_ylim(0.17, 9.5)
    ax2.set_xlim(0.25, 2.35)
    ax2.set_xticks([])
    ax2.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
    ax2.set_yticklabels(["0.25", "0.5", "1", "2", "4", "6"])
    ax2.minorticks_off()
    ax2.set_ylabel(r"$\sigma_{\rm lo}/\sigma_{\rm hi}$")
    ax2.text(0.33, 8.6, "reachable range, generator unchanged",
             fontsize=7, color=BLUE, va="top")
    ax2.text(0.33, 0.185, r"rates fixed to $4.4\times10^{-16}$ on every row",
             fontsize=7, color=GREY)
    ax2.text(2.28, 0.30, "the selected well is the same on all three rows",
             fontsize=7, ha="right", va="center", style="italic")
    ax2.set_title(r"(b) same process, any entropy production", loc="left")

    fig.tight_layout(pad=0.4, w_pad=1.8)
    fig.savefig(OUT / "fig_gauge.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_gauge.pdf")


def figure_measure():
    """The occupation ratio, its split into local and nonlocal parts, and the
    prediction of the nonlocal part from the rates."""
    bas = json.loads((RESULTS / "basins.json").read_text())[NET]
    gauss = bas["gaussian_log_ratio"]
    V = np.array([r["V"] for r in bas["rows"]])
    d_point = np.array([r["d_point"] for r in bas["rows"]])
    d_basin = np.array([r["d_basin"] for r in bas["rows"]])

    f_pt = bas["fits"]["d_point"]["three"]
    f_bs = bas["fits"]["d_basin"]["three"]
    # The measurement of the amplitude that the prediction is compared against,
    # and its honest uncertainty.  The basin fit is far better conditioned, so
    # the amplitude is taken as k(basin) minus the exact local term.  The band is
    # the spread of that number over the fit perturbations of
    # scripts/fit_robustness.py -- dropping each volume in turn and reweighting
    # -- which is a fairer account of what a seven-point extrapolation knows
    # than either the fit's own standard error or a single truncation shift.
    k_amp = f_bs["k"] - gauss
    k_amp_err = json.loads(
        (RESULTS / "fit_robustness.json").read_text())[NET]["amplitude_halfwidth"]

    fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(7.0, 2.35))

    x = 1.0 / V

    # (a) the two ratios.  Both are flat in V: the depth term does not act.  They
    # are plotted only over the range of the data, because the fitted constant k is
    # not the V -> infinity limit unless g vanishes, and drawing it as an intercept
    # at 1/V = 0 would assume exactly what is being bounded.
    ax1.axhline(0.0, color=GREY, lw=0.7, ls=":")
    ax1.plot(x, d_basin, "s-", color=RED, ms=4.0, lw=0.8,
             label=r"basins, $\log(P_{\rm lo}/P_{\rm hi})$")
    ax1.plot(x, d_point, "o-", color=BLUE, ms=4.0, lw=0.8,
             label=r"peaks, $\varphi_{\rm lo}-\varphi_{\rm hi}$")
    ax1.set_xlabel(r"$1/V$")
    ax1.set_ylabel("log ratio between the wells")
    ax1.set_ylim(-0.05, 0.21)
    ax1.legend(loc="center left", frameon=False, handlelength=1.5,
               borderpad=0.1, labelspacing=0.3)
    ax1.set_title(r"(a) equal depths, unequal occupation", loc="left")
    ax1.text(0.96, 0.05, r"$Vg<1\%$ of the gap" "\n" "at every $V$",
             transform=ax1.transAxes, fontsize=7, ha="right", va="bottom",
             linespacing=1.4)

    # (b) their difference against the local term, which the rates give on their own.
    ax3.axhline(gauss, color="black", lw=1.1, ls="--", zorder=1,
                label="from the rates alone")
    ax3.plot(x, d_basin - d_point, "D-", color=RED, ms=3.6, lw=0.9, zorder=3,
             label="measured")
    ax3.set_xlabel(r"$1/V$")
    ax3.set_ylabel(r"$\log(P_{\rm lo}/P_{\rm hi})-(\varphi_{\rm lo}-\varphi_{\rm hi})$")
    ax3.set_ylim(gauss - 0.0042, gauss + 0.0011)
    ax3.legend(loc="lower left", frameon=False, handlelength=1.6,
               borderpad=0.1, labelspacing=0.3)
    ax3.set_title(r"(b) the local term, predicted and measured", loc="left")
    ax3.text(0.955, 0.62, rf"${gauss:.6f}$" "\n" r"extrapolated gap closes"
             "\n" r"to $2\times10^{-6}$",
             transform=ax3.transAxes, fontsize=7, ha="right", va="top",
             linespacing=1.4)

    # (c) prediction of the nonlocal part from rates alone.
    radii, rows = parse_plateau_table(RESULTS / "amplitude_from_rates.txt", NET)
    r = np.array(radii)
    for deg, vals in sorted(rows.items()):
        ax2.plot(r, vals, "o-", ms=2.6, lw=0.9, alpha=0.85, label=f"$n={deg}$")
    ax2.axhspan(k_amp - k_amp_err, k_amp + k_amp_err, color=BLUE, alpha=0.18, zorder=0)
    ax2.axhline(k_amp, color=BLUE, lw=1.2, zorder=1)
    ax2.axvspan(0.08, 0.14, color=GREY, alpha=0.13, zorder=0)
    ax2.text(0.11, -0.0299, "plateau", fontsize=7, color=GREY, ha="center")
    ax2.text(0.045, k_amp - 0.0037, "measured, with its spread\nover fit perturbations",
             fontsize=7, color=BLUE, ha="left", va="top", linespacing=1.4)
    ax2.invert_xaxis()
    ax2.set_xlabel(r"saddle matching radius $\rho$")
    ax2.set_ylabel(r"$\varphi_{\rm lo}-\varphi_{\rm hi}$ from rates only")
    ax2.set_ylim(-0.0310, -0.0168)
    ax2.legend(loc="upper left", frameon=False, ncol=3, columnspacing=0.7,
               handlelength=1.1, handletextpad=0.35)
    ax2.set_title(r"(c) the nonlocal part, no distribution used", loc="left")

    fig.tight_layout(pad=0.4, w_pad=1.3)
    fig.savefig(OUT / "fig_measure.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_measure.pdf")
    print(f"  amplitude band: {k_amp:+.6f} +- {k_amp_err:.6f}")


def figure_schlogl():
    """Endres's own model, at the point where the exponential says nothing."""
    d = json.loads((RESULTS / "schlogl_gauge.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.15))

    # (a) the whole one-parameter family of equal-depth points.
    rows = d["maxwell_points"]
    sep = np.array([r["roots"][2] / r["roots"][0] for r in rows])
    occ = np.array([r["occupation_ratio_exact"] for r in rows])
    sig = np.array([r["sigma_ratio"] for r in rows])

    ax1.axhline(1.0, color="black", lw=0.9, ls="--", zorder=3)
    ax1.fill_between([1.5, 130], 1.0, 3e3, color=BLUE, alpha=0.07, zorder=0)
    ax1.fill_between([1.5, 130], 3e-4, 1.0, color=RED, alpha=0.07, zorder=0)
    ax1.plot(sep, occ, "o-", color=BLUE, ms=5.5, zorder=4,
             label=r"$P_{\rm lo}/P_{\rm hi}$, exact")
    ax1.plot(sep, sig, "s-", color=RED, ms=4.6, mfc="none", mew=1.0, zorder=4,
             label=r"$\sigma_{\rm lo}/\sigma_{\rm hi}$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1.6, 120)
    ax1.set_ylim(4e-4, 1.5e3)
    ax1.set_xlabel(r"separation of the wells $c_{\rm hi}/c_{\rm lo}$")
    ax1.set_ylabel("ratio, low well over high")
    ax1.legend(loc="upper left", frameon=False, handletextpad=0.4,
               borderpad=0.15, labelspacing=0.3)
    ax1.text(0.97, 0.54, "the low well is the occupied one",
             transform=ax1.transAxes, fontsize=7, color=BLUE, ha="right")
    ax1.text(0.035, 0.055, "entropy production names the other one",
             transform=ax1.transAxes, fontsize=7, color=RED, ha="left")
    ax1.set_title(r"(a) every equal-depth point of the family", loc="left")

    # (b) one member: level barriers, lopsided mass.
    pr = d["profile"]
    r1, r2, r3 = pr["roots"]
    c = np.array(pr["c"])
    quasi = np.array(pr["quasipotential"])
    ax2.plot(c, quasi, color=GREY, lw=1.1, zorder=2)
    ax2.axhline(0.0, color=GREY, lw=0.5, ls=":", zorder=1)
    ax2.plot([r1, r3], [0.0, 0.0], "o", color="black", ms=4.5, zorder=5)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"concentration $c$")
    ax2.set_ylabel(r"quasipotential $I(c)$", color=GREY)
    ax2.set_ylim(-0.15, 1.05 * quasi.max())

    axb = ax2.twinx()
    # Density with respect to log c, so that area on this log axis is
    # probability: the high well is broader and its per-site weight lower,
    # which is exactly the volume factor the exponential misses.
    pc, pi = np.array(pr["pi_c"]), np.array(pr["pi"])
    dens = pi * pr["V"] * pc
    axb.fill_between(pc, 0.0, dens / dens.max(), color=BLUE, alpha=0.30, lw=0)
    axb.set_ylabel(r"stationary density at $V=%d$" % int(pr["V"]), color=BLUE)
    axb.set_ylim(0, 3.4)
    axb.set_yticks([0, 1])
    axb.tick_params(axis="y", colors=BLUE)

    ax2.text(0.5, 0.40, r"both minima at $I=0$, to $10^{-15}$",
             transform=ax2.transAxes, fontsize=7, ha="center", color="black")
    ax2.text(0.035, 0.93,
             r"$\sigma_{\rm lo}=%.0f$,   $\sigma_{\rm hi}=%.0f$"
             % (pr["sigma_lo"], pr["sigma_hi"]),
             transform=ax2.transAxes, fontsize=7.5, color=RED,
             ha="left", va="top")
    ax2.text(0.97, 0.93,
             r"$P_{\rm lo}/P_{\rm hi}=%.1f$" % pr["occupation_ratio"],
             transform=ax2.transAxes, fontsize=7.5, ha="right", va="top",
             bbox=dict(fc="white", ec=GREY, lw=0.5, pad=2.5))
    ax2.set_title(r"(b) equally deep, unequally occupied", loc="left")

    fig.tight_layout(pad=0.4, w_pad=2.6)
    fig.savefig(OUT / "fig_schlogl.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_schlogl.pdf")
    print(f"  sigma ratio {sig.min():.5f} to {sig.max():.5f};"
          f" occupation ratio {occ.min():.3f} to {occ.max():.3f}")


def figure_path_entropy():
    """The path criterion: what the gauge moves, and what the Langevin form drops.

    Three panels, all read from results/path_entropy.json.  (a) is the point of the
    section: on one member of the equal-depth family the coefficient of the
    logarithmic divergence sweeps a factor of thirteen as the reactions are
    redivided among fuels, while the barrier and the Langevin form of the path
    entropy production do not move at all.  The horizontal axis is the cycle
    affinity that the redivision costs, |logit(f)| for share f, which is the
    affinity relative to the symmetric split.  (b) shows that in two dimensions the
    same freedom reverses the verdict, and that it does so for the steady-state and
    the path version alike.  (c) shows the Langevin form failing where it matters:
    its error against the exact value grows monotonically with barrier height.
    """
    d = json.loads((RESULTS / "path_entropy.json").read_text())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.1, 2.25))

    # (a) the gauge sweep in one dimension.
    g = d["gauge"]
    styles = {"f_F0": ("-", "o"), "f_B0": ("--", "s"),
              "f_F2": ("-.", "^"), "f_B2": (":", "v")}
    labels = {"f_F0": r"$A+X\rightleftharpoons 2X$ fwd",
              "f_B0": r"$A+X\rightleftharpoons 2X$ bwd",
              "f_F2": r"$B\rightleftharpoons X$ fwd",
              "f_B2": r"$B\rightleftharpoons X$ bwd"}
    ax1.axhline(g["barrier"], color=RED, lw=1.1,
                label=r"barrier $\Delta I$, and the Langevin form")
    for share, (ls, mk) in styles.items():
        rows = [r for r in g["rows"] if r["share"] == share]
        f = np.array([r["value"] for r in rows])
        aff = np.abs(np.log(f / (1.0 - f)))
        div = np.array([r["divergence"] for r in rows])
        order = np.argsort(aff)
        ax1.plot(aff[order], div[order], ls, marker=mk, ms=2.6, color=BLUE,
                 alpha=0.85, label=labels[share])
    ax1.set_yscale("log")
    ax1.set_ylim(0.55, 40)
    ax1.set_xlabel(r"cycle affinity of the split $(k_BT)$")
    ax1.set_ylabel(r"$\sigma(c^\ast)/|b'(c^\ast)|$")
    ax1.set_title(r"(a) one process, thirteenfold divergence", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=5.5,
               handlelength=1.9, labelspacing=0.22, borderpad=0.1)

    # (b) the two-dimensional verdict, both versions of the criterion.
    rows = d["two_dimensional"]["rows"]
    names = ["unsplit", "loaded on $x$", "loaded on $y$"]
    x = np.arange(len(rows))
    sig = np.array([r["sigma_lo"] / r["sigma_hi"] for r in rows])
    div = np.array([r["div_ratio"] for r in rows])
    ax2.plot(x, sig, "-o", ms=3.4, color=BLUE,
             label=r"steady state, $\sigma_{\rm lo}/\sigma_{\rm hi}$")
    ax2.plot(x, div, "--s", ms=3.4, color=RED, label="path, divergence ratio")
    ax2.axhline(1.0, color="k", lw=0.8)
    ax2.text(-0.22, 0.93, "equality", fontsize=6.0, ha="left", va="top")
    ax2.set_yscale("log")
    ax2.set_ylim(0.30, 26)
    ax2.set_xlim(-0.28, 2.28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=6.4)
    ax2.set_ylabel("ratio at the two wells")
    ax2.set_title(r"(b) both verdicts reverse", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.8,
               labelspacing=0.22, borderpad=0.1)

    # (c) the Langevin form against the exact identity, over the family.
    fr = d["fracs"]
    bar, err = [], []
    for key in sorted(fr, key=float):
        for leg in ("lo", "hi"):
            m = fr[key][leg]
            bar.append(m["barrier"])
            err.append(abs((m["langevin"] - m["tautology"]) / m["tautology"]))
    bar, err = np.array(bar), np.array(err)
    ax3.loglog(bar, err, "o", ms=3.4, color=BLUE, mfc="none")
    ax3.set_xlabel(r"barrier $\Delta I$")
    ax3.set_ylabel("relative error of the Langevin form")
    ax3.set_title(r"(c) the discarded part is the whole", loc="left")
    ax3.text(0.04, 0.94, "exact: path entropy production\n"
             r"$=-\Delta I$ identically, to $10^{-12}$",
             transform=ax3.transAxes, fontsize=6.2, va="top")

    fig.tight_layout(pad=0.4, w_pad=1.9)
    fig.savefig(OUT / "fig_path.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig_path.pdf")
    print(f"  (a) divergence {g['divergence_interval'][0]:.3f} to "
          f"{g['divergence_interval'][1]:.3f}, a factor of "
          f"{g['divergence_factor']:.1f}, at up to "
          f"{np.abs(np.log(1e-06 / (1 - 1e-06))):.1f} kT")
    print(f"  (b) sigma ratio {sig.min():.4f} to {sig.max():.4f}; divergence ratio "
          f"{div.min():.4f} to {div.max():.4f}; both straddle unity")
    print(f"  (c) Langevin error {err.min():.2e} to {err.max():.2e} over barriers "
          f"{bar.min():.2e} to {bar.max():.3f}")


if __name__ == "__main__":
    figure_schlogl()
    figure_gauge()
    figure_measure()
    figure_path_entropy()
