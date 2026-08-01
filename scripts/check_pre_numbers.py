"""Check that every number in the PRE manuscript matches the stored results.

Prose gets rewritten many times and a number that was right in one draft quietly
becomes wrong in the next; that is how a stale truncation once survived three
drafts for the second network.  This walks the claims that carry the argument,
cell by cell through all seven tables and phrase by phrase through the prose, and
fails if the manuscript and `results/` disagree.

Three kinds of check.  `cell` compares one entry of a labelled table with a stored
value.  `phrase` matches a regular expression against the prose and compares the
number it captures.  `bound` asserts an inequality that the prose states in words.
A pattern matching nothing is a failure, so deleting a sentence does not silently
delete its check.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# The manuscript sits beside the code in the repository and one level above it
# when this tree is unpacked as arXiv ancillary files, so look in both rather
# than making the reproducibility claim depend on the layout it is read from.
_CANDIDATES = (ROOT / "paper" / "pre_selection.tex",
               ROOT.parent / "pre_selection.tex",
               ROOT / "pre_selection.tex")
TEX = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])

TEXT = TEX.read_text()
failures: list[str] = []
counts = {"cells": 0, "phrases": 0, "bounds": 0}


# ---- reading numbers out of TeX ---------------------------------------------

_NUM = re.compile(
    r"""^[-+]?\d*\.?\d+
        (?:\\times\s*10\^\{[-+]?\d+\})?$
    """, re.VERBOSE)


def tex_number(cell: str) -> float | None:
    """Turn one TeX fragment into a float, or None if it is not purely a number.

    Handles ``$1.5\\times10^{-11}$``, ``$51\\,256$``, ``$-0.02215(63)$``,
    ``$8.8288401318^{\\ast}$``, ``$2800\\times$`` and ``$0.9\\%$``.  It must
    return None for things like ``$r_2$`` and ``amplitude, predicted``, or a
    header row would be mistaken for data.
    """
    s = cell.strip()
    for junk in ("$", "\\,", "\\ ", "\\!", "\\;", " ", ",", "\\%", "^{\\ast}",
                 "^{*}", "\\times$", "\\sigma"):
        s = s.replace(junk, "")
    s = re.sub(r"\((\d+)\)$", "", s)          # parenthesised uncertainty
    s = re.sub(r"\\times$", "", s)            # a trailing "2800\times"
    m = _NUM.match(s)
    if m is None:
        return None
    exp = re.search(r"\\times10\^\{([-+]?\d+)\}", s)
    mant = float(re.match(r"[-+]?\d*\.?\d+", s).group())
    return mant * 10.0 ** int(exp.group(1)) if exp else mant


def table(label: str) -> list[list[str]]:
    """Data rows of the table carrying `label`, as lists of raw cells."""
    i = TEXT.find(f"\\label{{tab:{label}}}")
    if i < 0:
        failures.append(f"table '{label}' not found")
        return []
    body = TEXT[TEXT.index("\\begin{tabular}", i):TEXT.index("\\end{tabular}", i)]
    body = body.split("\n", 1)[1]                # drop the column spec
    rows = []
    for line in body.split(r"\\"):
        line = line.strip()
        if not line or line.startswith(("\\colrule", "\\hline", "%")):
            line = re.sub(r"^\\(colrule|hline)\s*", "", line)
        if not line or line.startswith("\\multicolumn"):
            continue
        cells = [c.strip() for c in line.split("&")]
        # A data row has a number in it somewhere and is not the header; the
        # header is rejected because tex_number refuses things like "$r_2$".
        if len(cells) > 1 and any(tex_number(c) is not None for c in cells[1:]):
            rows.append(cells)
    return rows


def cell(name: str, rows: list[list[str]], row: int, col: int, value: float,
         rtol: float = 1e-3) -> None:
    counts["cells"] += 1
    try:
        got = tex_number(rows[row][col])
    except IndexError:
        failures.append(f"{name}: row {row} column {col} does not exist")
        return
    if got is None:
        failures.append(f"{name}: row {row} column {col} holds no number")
        return
    if abs(got - value) > rtol * max(abs(value), 1e-300):
        failures.append(f"{name}: manuscript {got:g}, results {value:g}")


def phrase(name: str, value: float, pattern: str, rtol: float = 1e-3) -> None:
    """Every match of `pattern` must capture a number close to `value`."""
    hits = re.findall(pattern, TEXT)
    if not hits:
        failures.append(f"{name}: pattern not found in the manuscript")
        return
    for hit in hits:
        got = tex_number(hit if isinstance(hit, str) else hit[0])
        if got is None or abs(got - value) > rtol * max(abs(value), 1e-300):
            failures.append(f"{name}: manuscript {hit!r}, results {value:g}")
        counts["phrases"] += 1


def bound(name: str, ok: bool, detail: str = "") -> None:
    counts["bounds"] += 1
    if not ok:
        failures.append(f"{name}: stated bound fails"
                        f"{'; ' + detail if detail else ''}")


def equation(label: str) -> str:
    """The body of the displayed equation carrying `label`.

    Several sections now state an interval as ``\\in\\;[a,\\,b]``, so a pattern
    written to catch one of them catches all of them and the check silently
    compares the wrong numbers.  Scoping the match to one labelled equation is the
    fix; a missing label is a failure so that renaming one does not go unnoticed.
    """
    i = TEXT.find(f"\\label{{{label}}}")
    if i < 0:
        failures.append(f"equation '{label}' not found")
        return ""
    j = TEXT.rfind("\\begin{equation}", 0, i)
    if j < 0:
        failures.append(f"equation '{label}' has no \\begin{{equation}}")
        return ""
    return TEXT[j:i]


def phrase_in(name: str, scope: str, value: float, pattern: str,
              rtol: float = 1e-3) -> None:
    """As `phrase`, but matching inside `scope` rather than the whole manuscript."""
    if not scope:
        failures.append(f"{name}: empty scope")
        return
    hits = re.findall(pattern, scope)
    if not hits:
        failures.append(f"{name}: pattern not found in its scope")
        return
    for hit in hits:
        got = tex_number(hit if isinstance(hit, str) else hit[0])
        if got is None or abs(got - value) > rtol * max(abs(value), 1e-300):
            failures.append(f"{name}: manuscript {hit!r}, results {value:g}")
        counts["phrases"] += 1


# ---- the checks --------------------------------------------------------------

def main() -> None:  # noqa: C901
    sg = json.loads((RESULTS / "schlogl_gauge.json").read_text())
    ts = json.loads((RESULTS / "transition_shift.json").read_text())
    deg = json.loads((RESULTS / "two_species_degeneracy.json").read_text())
    occ2 = json.loads((RESULTS / "two_species_occupation.json").read_text())
    gau2 = json.loads((RESULTS / "two_species_gauge.json").read_text())
    clo = json.loads((RESULTS / "occupation_closure.json").read_text())
    cau = json.loads((RESULTS / "caustics.json").read_text())
    gocc = json.loads((RESULTS / "gauge_occupation.json").read_text())
    c1, c2 = clo["beta2_gamma3"], clo["beta15_gamma4"]

    # ---- Table I: the Schlogl equal-depth family ---------------------------
    rows = sorted(sg["maxwell_points"], key=lambda r: r["frac"])
    tab = table("schlogl")
    bound("Table I has one row per family member", len(tab) == len(rows),
          f"{len(tab)} rows for {len(rows)} members")
    for i, r in enumerate(rows):
        r1, r2, r3 = r["roots"]
        cell(f"Table I phi row {i}", tab, i, 0, r["frac"], 1e-9)
        cell(f"Table I r2 row {i}", tab, i, 1, r2, 1e-3)
        cell(f"Table I r3 row {i}", tab, i, 2, r3, 1e-3)
        cell(f"Table I separation row {i}", tab, i, 3, r3 / r1, 3e-3)
        cell(f"Table I sigma ratio row {i}", tab, i, 4, r["sigma_ratio"], 2e-3)
        cell(f"Table I occupation row {i}", tab, i, 5,
             r["occupation_ratio_exact"], 2e-4)

    sig = [r["sigma_ratio"] for r in rows]
    occ = [r["occupation_ratio_exact"] for r in rows]
    seps = [r["roots"][2] / r["roots"][0] for r in rows]
    # The interval is stated as a display in Sec. IV rather than in the abstract,
    # which quotes only the verdict; scope the match to that equation.
    schlogl_iv = equation("eq:schlogl-sigma")
    phrase_in("sigma range, high end", schlogl_iv, max(sig),
              r",\\,([\d.]+)\\big\]", 2e-3)
    phrase_in("sigma range, low end", schlogl_iv, min(sig),
              r"\\big\[(7\.0\\times10\^\{-4\})", 2e-2)
    phrase("occupation range, low end", min(occ),
           r"rises from \$([\d.]+)\$ to \$[\d.]+\$,\s*\n?always above", 3e-3)
    phrase("occupation range, high end", max(occ),
           r"rises from \$[\d.]+\$ to \$([\d.]+)\$,\s*\n?always above", 3e-3)
    phrase("well separation, low end", min(seps),
           r"the wells covers\s*\n?\$([\d.]+)\$ to \$[\d.]+\$", 3e-3)
    phrase("well separation, high end", max(seps),
           r"the wells covers\s*\n?\$[\d.]+\$ to \$([\d.]+)\$", 3e-3)
    phrase("largest occupation factor", max(occ),
           r"by up to a factor of\s*\n?\$(\d+)\$", 0.02)

    bound("every member has sigma ratio below unity", max(sig) < 1.0)
    bound("every member has occupation ratio above unity", min(occ) > 1.0)

    # ---- Sec. IV F: the other propensity convention -------------------------
    # These numbers exist because a referee found the manuscript calling the
    # finite-V chain something it was not.  They are pinned tightly: the whole
    # point of the subsection is that the correction is exactly computable.
    ma = json.loads((RESULTS / "mass_action_shift.json").read_text())
    ma_occ = [m["occupation_mass_action"] for m in ma["members"]]
    phrase("mass-action occupation range, low end", min(ma_occ),
           r"is\s*\n?\$([\d.]+)\$ to \$[\d.]+\$ if the network's falling-factorial",
           3e-3)
    phrase("mass-action occupation range, high end", max(ma_occ),
           r"is\s*\n?\$[\d.]+\$ to \$([\d.]+)\$ if the network's falling-factorial",
           3e-3)
    def tuple_check(name: str, pattern: str, values: list[float],
                    rtol: float) -> None:
        """Check a run of numbers quoted as one sentence, in order."""
        m = re.search(pattern, TEXT)
        if m is None:
            failures.append(f"{name}: pattern not found in the manuscript")
            return
        for i, want in enumerate(values):
            got = tex_number(m.group(i + 1))
            counts["phrases"] += 1
            if got is None or abs(got - want) > rtol * abs(want):
                failures.append(f"{name} #{i}: manuscript {m.group(i + 1)!r}, "
                                f"results {want:g}")

    tuple_check("Sec. IV F mass-action occupations",
                r"become \$([\d.]+)\$, \$([\d.]+)\$, \$([\d.]+)\$, \$([\d.]+)\$ "
                r"and\s*\n?\$([\d.]+)\$",
                ma_occ, 3e-3)
    tuple_check("Sec. IV F displacement coefficients",
                r"coefficients of Table~\\ref\{tab:shift\} become \$([\d.]+)\$,\s*\n?"
                r"\$([\d.]+)\$ and \$([\d.]+)\$",
                [c["coefficient_mass_action"] for c in ma["shift_coefficients"]],
                1e-3)
    bound("the mass-action correction moves every member away from unity",
          all(m["occupation_mass_action"] > m["occupation_density_dependent"] > 1.0
              for m in ma["members"]))
    bound("the closed form for the correction is exact, not asymptotic",
          max(m["shift_relative_gap"] for m in ma["members"]) < 1e-12)
    bound("the criterion is wrong on all five members",
          sg["wrong_count"] == len(rows), f"wrong_count={sg['wrong_count']}")
    bound("the one-dimensional gauge does not reach unity",
          not sg["gauge"]["contains_unity"])
    bound("Schlogl LDB is at machine precision",
          sg["gauge"]["ldb_violation"] < 1e-14)
    lo1d, hi1d = sg["gauge"]["ratio_interval"]
    phrase("1D gauge interval, low end", lo1d,
           r"\$\[(1\.4\\times10\^\{-3\})", 0.05)
    phrase("1D gauge interval, high end", hi1d,
           r"(7\.3\\times10\^\{-2\})\]\$", 0.05)
    worst_closed = max(v["relative_difference"]
                       for v in sg["closed_form_check"].values())
    phrase("closed-form check, worst member", 100 * worst_closed,
           r"\$0\.24\\%\$ and \$([\d.]+)\\%\$ on the five members", 0.02)
    bound("the closed form and the chain agree on the verdict at every member",
          all(v["closed_form"] > 1.0 and v["extrapolated"] > 1.0
              for v in sg["closed_form_check"].values()))

    # ---- Table II: the displaced transition --------------------------------
    tab = table("shift")
    members = sorted(ts["members"], key=lambda m: m["frac"])
    for i, m in enumerate(members):
        cell(f"Table II phi row {i}", tab, i, 0, m["frac"], 1e-9)
        cell(f"Table II g' row {i}", tab, i, 1, m["g_prime"], 1e-5)
        cell(f"Table II R row {i}", tab, i, 2, m["R_closed"], 1e-5)
        cell(f"Table II coefficient row {i}", tab, i, 3,
             m["predicted_coefficient"], 1e-5)
        cell(f"Table II relative error row {i}", tab, i, 4,
             m["relative_error"], 0.1)
        bound(f"phi={m['frac']} is a Maxwell point",
              abs(m["maxwell_depth_residual"]) < 1e-12)
        bound(f"phi={m['frac']} prediction matches the chain",
              m["relative_error"] < 1e-5, f"{m['relative_error']:.2e}")
    mid = [m for m in members if abs(m["frac"] - 0.35) < 1e-9][0]
    for row in mid["rows"]:
        phrase(f"V*eps_c at V={row['V']:.0f}", row["V_eps_c"],
               rf"V={row['V']:.0f}\$: \$([\d.]+)\$", 1e-6)
    worst_depth = max(
        abs(row["depth_at_transition"] * row["V"] / math.log(m["R_closed"]) - 1.0)
        for m in members for row in m["rows"] if row["V"] == 400.0)
    bound("depth at the transition is log R / V to one percent at V=400",
          worst_depth < 1e-2, f"{worst_depth:.2e}")

    # ---- Sec. VI C and Appendix B: the two-species network -----------------
    phrase("two-species depth difference", abs(deg["g_star"]),
           r"g=(2\.8\\times10\^\{-11\})", 0.05)
    bound("two-species wells are degenerate", abs(deg["g_star"]) < 1e-9)
    phrase("two-species occupation ratio", gau2["occupation_ratio"],
           r"\\Phii\}=([\d.]+),\s*\n\\label\{eq:2s-occupation\}", 2e-4)
    phrase("two-species occupation, prose", gau2["occupation_ratio"],
           r"occupation ratio fixed at\s*\n?\$([\d.]+)\$", 2e-4)
    sigma_iv = equation("eq:2s-interval")
    phrase_in("two-species interval, low end", sigma_iv, gau2["interval"][0],
              r"\[([\d.]+),\\,[\d.]+\]", 2e-3)
    phrase_in("two-species interval, high end", sigma_iv, gau2["interval"][1],
              r"\[[\d.]+,\\,([\d.]+)\]", 2e-3)
    phrase("cost at the extremes", max(gau2["cost_at_extremes_kT"]),
           r"affinity of\s*\n?\$([\d.]+)\\,k_BT\$ at the\s*\n?extremes", 5e-3)
    phrase("cost at unity", gau2["unity"]["cost_kT"],
           r"crossing unity at\s*\n?\$([\d.]+)\\,k_BT\$", 2e-3)
    phrase("worst rate gap across the family", gau2["worst_rate_gap"],
           r"agree with the unsplit\s*\n?network to \$(1\.1\\times10\^\{-13\})\$", 0.05)
    bound("the interval straddles unity", gau2["straddles_unity"])
    bound("rates are unchanged across the gauge family",
          gau2["worst_rate_gap"] < 1e-12, f"{gau2['worst_rate_gap']:.1e}")
    bound("LDB holds across the gauge family",
          gau2["worst_ldb"] < 1e-14, f"{gau2['worst_ldb']:.1e}")

    wells = deg["wells"]
    tab = table("appB-constants")
    from_src = _rate_constants(deg)
    bound("Appendix B lists six reactions", len(tab) == 6, f"{len(tab)} rows")
    for i, (kf, kb, mu) in enumerate(from_src):
        cell(f"Appendix B k+ row {i}", tab, i, 1, kf, 1e-9)
        cell(f"Appendix B k- row {i}", tab, i, 2, kb, 1e-9)
        cell(f"Appendix B mu row {i}", tab, i, 3, mu, 1e-5)
    for name, coords in (("low well", wells[0]), ("saddle", wells[1]),
                         ("high well", wells[2])):
        for x in coords:
            phrase(f"Appendix B {name} coordinate {x:.4f}", x,
                   rf"({x:.7f})", 1e-7)

    tab = table("appC-occupation")
    for i, row in enumerate(deg["rows"]):
        cell(f"Appendix C V row {i}", tab, i, 0, row["V"], 1e-9)
        cell(f"Appendix C states row {i}", tab, i, 1, row["n_states"], 1e-9)
        cell(f"Appendix C basin ratio row {i}", tab, i, 2,
             row["log_basin_ratio"], 1e-5)
        cell(f"Appendix C peak ratio row {i}", tab, i, 3,
             row["log_peak_ratio"], 1e-5)
        cell(f"Appendix C edge mass row {i}", tab, i, 4,
             row["boundary_mass"], 0.05)
    spread = max(r["log_basin_ratio"] for r in deg["rows"]) \
        - min(r["log_basin_ratio"] for r in deg["rows"])
    phrase("occupation spread over volumes", spread,
           r"basin ratio is constant to\s*\n?\$(1\.3\\times10\^\{-2\})\$", 0.05)
    peaks = [r["log_peak_ratio"] for r in deg["rows"]]
    bound("the peak ratio drifts more than the basin ratio",
          max(peaks) - min(peaks) > 3 * spread)
    bound("boundary mass is at most 9.9e-6",
          max(r["boundary_mass"] for r in deg["rows"]) < 1.0e-5)

    tab = table("appC-invariance")
    for i, key in enumerate(sorted(occ2["invariance"], key=float)):
        inv = occ2["invariance"][key]
        cell(f"Appendix C invariance V row {i}", tab, i, 0, float(key), 1e-9)
        cell(f"Appendix C generator gap row {i}", tab, i, 1,
             inv["generator_gap"], 0.05)
        cell(f"Appendix C solve residual row {i}", tab, i, 2,
             inv["solve_residual"], 0.05)
    worst_gap = max(occ2["invariance"][k]["generator_gap"] for k in occ2["invariance"])
    bound("the generator gap is one part in 1e12 or better",
          worst_gap / 6e3 < 1e-12, f"{worst_gap:.1e} on entries of order 6e3")

    # ---- Sec. VI D: the circulation gauge ---------------------------------
    lams = sorted(gocc["families"], key=float)
    asym = 1.0 / gocc["families"][lams[-1]]["rows"][-1]["N_hi_over_N_lo"] - 1.0
    phrase("circulation asymmetry", 100 * asym, r"to \$(48)\\%\$", 0.05)
    phrase("circulation asymmetry, repeated", 100 * asym,
           r"unequally by \$(48)\\%\$", 0.05)
    phrase("circulation asymmetry, Landauer section", 100 * asym,
           r"occupation by \$(48)\\%\$", 0.05)
    for b in gocc["barriers"]:
        phrase("circulation barriers", b, r"deep---barriers \$([\d.]+)\$", 1e-3)
    phrase("largest circulation", float(lams[-1]),
           r"\$\\lambda\$ runs from\s*\n?\$0\$ to \$([\d.]+)\$", 1e-9)
    worst_gauss = max(abs(gocc["gaussian"][k]["gaussian_log_ratio"])
                      for k in gocc["gaussian"])
    bound("the local Gaussian term vanishes on the circulation family",
          worst_gauss < 1e-10, f"{worst_gauss:.1e}")
    phrase("Gaussian term residual", worst_gauss,
           r"identically---\s*\n?\$(3\.8\\times10\^\{-11\})\$", 0.1)

    # ---- Table III: measurement against prediction ------------------------
    tab = table("predict")
    by_label = {row[0]: i for i, row in enumerate(tab)}
    # The amplitude rows now carry the jackknife mean over dropped volumes and its
    # spread, which is the honest width of a truncated 1/V fit, so they are checked
    # against network2_basis.json; the occupation rows close the loop on the
    # full-set fit and are checked against occupation_closure.json.
    n2b = json.loads((RESULTS / "network2_basis.json").read_text())
    cmp2 = n2b["comparison"]
    spread = n2b["measurement_spread"]
    rows_wanted = [
        ("amplitude, predicted", "amplitude_predicted", 1.0, 1e-4),
        ("Gaussian term", "gaussian", 1.0, 1e-5),
        ("$\\Plo/\\Phii$, predicted", "occupation_predicted", 1.0, 1e-4),
        ("$\\Plo/\\Phii$, measured", "occupation_measured", 1.0, 1e-4),
        # 0.016% and 0.86% are two-significant-figure roundings of the stored
        # 0.01644% and 0.8632%, so the tolerance has to allow for the rounding.
        ("relative error", "occupation_relative_error", 100.0, 0.05),
    ]
    for label, key, scale, rtol in rows_wanted:
        i = by_label.get(label)
        if i is None:
            failures.append(f"Table III row {label!r} not found")
            continue
        for col, c in ((1, c1), (2, c2)):
            cell(f"Table III {key} column {col}", tab, i, col,
                 scale * c[key], rtol)

    # The two measured amplitudes and the two discrepancies, in sigma.  Network 1
    # uses three terms and network 2 four, so "identity order" is a different
    # truncation in each column and the lookup has to be per network.
    order_of = {"beta2_gamma3": {"identity": "3_terms", "other": "4_terms"},
                "beta15_gamma4": {"identity": "4_terms", "other": "3_terms"}}
    for which in ("identity", "other"):
        i = by_label.get(f"measured, {which} order")
        if i is None:
            failures.append(f"Table III row 'measured, {which} order' not found")
            continue
        for col, net in ((1, "beta2_gamma3"), (2, "beta15_gamma4")):
            nt = order_of[net][which]
            cell(f"Table III measured amplitude, {which} order, column {col}",
                 tab, i, col, spread[net][nt]["jackknife_mean"], 3e-3)

    # The gaps are quoted as plain relative differences rather than in units of a
    # standard deviation: the lattice solves are deterministic, so the spreads are
    # systematic sensitivities and carry no sampling interpretation.
    gaps = [i for i, row in enumerate(tab) if row[0] == "\\quad relative gap"]
    bound("Table III has two relative-gap rows", len(gaps) == 2,
          f"found {len(gaps)}")
    if len(gaps) == 2:
        for row, which in ((gaps[0], "identity"), (gaps[1], "other")):
            for col, net, c in ((1, "beta2_gamma3", c1),
                               (2, "beta15_gamma4", c2)):
                m = spread[net][order_of[net][which]]["jackknife_mean"]
                pct = 100.0 * abs(c["amplitude_predicted"] - m) / abs(m)
                cell(f"Table III relative gap, {which} order, column {col}",
                     tab, row, col, pct, 0.06)
    bound("the identity-selected fit for network 2 is the worse conditioned one",
          spread["beta15_gamma4"]["4_terms"]["median_cond"]
          > spread["beta15_gamma4"]["3_terms"]["median_cond"])

    phrase("network 1 occupation, rates only", c1["occupation_predicted"],
           r"=([\d.]+)\\ \\text\{\(rates only\)\}", 1e-4)
    phrase("network 1 occupation, lattice", c1["occupation_measured"],
           r"qquad ([\d.]+)\\ \\text\{\(lattice\)\}", 1e-4)
    phrase("network 1 occupation agreement", c1["occupation_relative_error"],
           r"relative agreement of\s*\n?\$(1\.6\\times10\^\{-4\})\$", 0.05)
    # Network 2's headline comparison is against the identity-selected jackknife
    # central value, and the claim the text makes is that the gap is smaller than
    # that fit's own width.  Both numbers are checked, and so is the inequality.
    j2 = spread["beta15_gamma4"]["4_terms"]
    gap2 = abs(c2["amplitude_predicted"] - j2["jackknife_mean"])
    phrase("network 2 central-value discrepancy",
           100 * gap2 / abs(j2["jackknife_mean"]),
           r"discrepancy of \$([\d.]+)\\%\$", 0.02)
    phrase("network 2 measurement width",
           100 * j2["jackknife_sd"] / abs(j2["jackknife_mean"]),
           r"own width of \$([\d.]+)\\%\$", 0.02)
    bound("network 2: the discrepancy is inside the measurement width",
          gap2 < j2["jackknife_sd"],
          f"gap {gap2:.5f} vs width {j2['jackknife_sd']:.5f}")
    phrase("network 2 occupation, propagated prediction",
           c2["occupation_predicted"],
           r"prediction is \$([\d.]+)\$ against a measured", 1e-4)
    phrase("network 2 occupation relative error",
           100 * c2["occupation_relative_error"],
           r"against a measured \$1\.58553\$, an error of \$([\d.]+)\\%\$", 0.02)
    phrase("network 1 headline amplitude", abs(c1["amplitude_measured"]),
           r"\\varphi_\{\\rm lo\}-\\varphi_\{\\rm hi\}=-([\d.]+)", 3e-4)
    phrase("network 1 headline occupation", c1["measured"],
           r"\\frac\{\\Plo\}\{\\Phii\}=([\d.]+),\s*\n\\label\{eq:headline\}", 1e-5)
    phrase("network 1 Gaussian term", c1["gaussian"],
           r"Gaussian term is \$([\d.]+)\$", 1e-5)
    for tag, c in (("network 1", c1), ("network 2", c2)):
        best = min(c["identity_residuals"],
                   key=lambda k: abs(c["identity_residuals"][k]))
        bound(f"{tag}: the identity selects the reported truncation",
              best == c["truncation"],
              f"selects {best}, reported {c['truncation']}")
        bound(f"{tag}: the depth term is under one percent of the asymmetry",
              c["depth_pull_fraction"] < 0.01,
              f"{100 * c['depth_pull_fraction']:.2f}%")
    phrase("network 1 identity margin",
           abs(c1["identity_residuals"]["four"] / c1["identity_residuals"]["three"]),
           r"discriminating margin of \$(\d+)\$", 0.05)
    phrase("network 2 identity margin",
           abs(c2["identity_residuals"]["three"] / c2["identity_residuals"]["four"]),
           r"a margin of only \$(\d+)\$", 0.05)

    # ---- Sec. VIII: the transport equation residual ------------------------
    # Both the median and its tail are quoted, so both are pinned: quoting the
    # median alone was a referee objection and the checker should keep it fixed.
    field = json.loads((RESULTS / "toggle_field.json").read_text())
    phrase("transport residual, median", field["relative_median"],
           r"median relative residual is \$(9\.3\\times10\^\{-5\})\$", 0.02)
    phrase("transport residual, ninetieth percentile", field["relative_p90"],
           r"ninetieth percentile of the relative residual is\s*\n?"
           r"\$(8\.8\\times10\^\{-2\})\$", 0.02)

    # ---- Sec. VII: the path criterion -------------------------------------
    pe = json.loads((RESULTS / "path_entropy.json").read_text())
    members = sorted(pe["fracs"], key=float)
    legs = [pe["fracs"][k][leg] for k in members for leg in ("lo", "hi")]

    bound("the path entropy production equals minus the barrier on every leg",
          all(abs(m["tautology"] + m["barrier"]) < 1e-12 for m in legs),
          f"worst {max(abs(m['tautology'] + m['barrier']) for m in legs):.1e}")
    bound("the action gap vanishes on every member",
          all(abs(pe["fracs"][k]["action_gap"]) < 1e-12 for k in members),
          f"worst {max(abs(pe['fracs'][k]['action_gap']) for k in members):.1e}")
    bound("the divergence coefficient matches sigma/|b'| on every leg",
          all(abs(m["divergence_fitted"] / m["divergence_predicted"] - 1) < 3e-3
              for m in legs),
          f"worst {max(abs(m['divergence_fitted'] / m['divergence_predicted'] - 1) for m in legs):.1e}")

    # The Langevin form degrades monotonically in barrier height; the text quotes
    # the lower-well leg and asserts the upper leg is smaller at every member.
    lo_err = [abs((pe["fracs"][k]["lo"]["langevin"]
                   - pe["fracs"][k]["lo"]["tautology"])
                  / pe["fracs"][k]["lo"]["tautology"]) for k in members]
    hi_err = [abs((pe["fracs"][k]["hi"]["langevin"]
                   - pe["fracs"][k]["hi"]["tautology"])
                  / pe["fracs"][k]["hi"]["tautology"]) for k in members]
    bound("the Langevin error falls monotonically with the barrier",
          all(a > b for a, b in zip(lo_err, lo_err[1:])), f"{lo_err}")
    bound("the upper leg is more accurate than the lower at every member",
          all(h < l for h, l in zip(hi_err, lo_err)))
    for want, got in zip(
            [2.8e-2, 5.7e-3, 8.6e-4, 6.5e-5, 8.7e-7], lo_err):
        bound(f"Langevin error {want:.1e} as quoted", abs(got / want - 1) < 0.03,
              f"stored {got:.2e}")

    div_iv = equation("eq:div-interval")
    phrase_in("1D divergence interval, low end", div_iv,
              pe["gauge"]["divergence_interval"][0], r"\[([\d.]+),\\,", 2e-3)
    phrase_in("1D divergence interval, high end", div_iv,
              pe["gauge"]["divergence_interval"][1], r",\\,([\d.]+)\]", 2e-3)
    phrase("1D divergence factor", pe["gauge"]["divergence_factor"],
           r"a factor of \$([\d.]+)\$, while the barrier", 5e-3)
    phrase("path entropy production at the 1e-3 cutoff, low end",
           pe["gauge"]["medium_interval_at_1e-3"][0],
           r"runs over \$\[([\d.]+),\\,", 2e-3)
    phrase("path entropy production at the 1e-3 cutoff, high end",
           pe["gauge"]["medium_interval_at_1e-3"][1],
           r"runs over \$\[[\d.]+,\\,([\d.]+)\]\$", 2e-3)
    bound("LDB holds across the path-entropy gauge scan",
          pe["gauge"]["worst_ldb"] < 1e-14, f"{pe['gauge']['worst_ldb']:.1e}")

    td = pe["two_dimensional"]
    ratio_iv = equation("eq:div-ratio-2d")
    phrase_in("2D divergence ratio, low end", ratio_iv,
              td["div_ratio_interval"][0], r"\[([\d.]+),\\,", 2e-3)
    phrase_in("2D divergence ratio, high end", ratio_iv,
              td["div_ratio_interval"][1], r",\\,([\d.]+)\]", 2e-3)
    bound("the 2D divergence ratio straddles unity", td["straddles_unity"])
    sig2 = [r["sigma_lo"] / r["sigma_hi"] for r in td["rows"]]
    phrase("2D sigma ratio, low end", min(sig2),
           r"sweeps \$\[([\d.]+),([\d.]+)\]\$", 2e-3)
    bound("the 2D sigma ratio also straddles unity",
          min(sig2) < 1.0 < max(sig2), f"{min(sig2):.3f} to {max(sig2):.3f}")
    bound("the 2D drift Jacobians agree across the gauge",
          max(r["jacobian_gap"] for r in td["rows"]) < 1e-8)
    bound("2D LDB holds across the gauge",
          max(r["ldb"] for r in td["rows"]) < 1e-14)
    unsplit = td["rows"][0]
    phrase("unsplit 2D sigma ratio identifies the fuller well",
           unsplit["sigma_lo"] / unsplit["sigma_hi"],
           r"\\shi=([\d.]+)\$, so the criterion names the low well", 2e-3)
    phrase("unsplit 2D divergence ratio", unsplit["div_ratio"],
           r"is\s*\n?\$([\d.]+)\$ on the unsplit network", 2e-3)

    # Sec. VII D: their own relation, with the action term identically zero.
    for k in members:
        phrase(f"occupation ratio at phi={k} in the path section",
               pe["fracs"][k]["occupation_ratio"],
               rf"\$({pe['fracs'][k]['occupation_ratio']:.3f})\$", 2e-3)

    # ---- Table IV / Appendix C: no caustics -------------------------------
    tab = table("appC-caustics")
    primary = {k: v for k, v in cau.items()
               if "primary" in k and not k.endswith("verdict")}
    for i, key in enumerate(sorted(primary, key=_side)):
        v = primary[key]
        cell(f"caustics points/side row {i}", tab, i, 0, _side(key), 1e-9)
        cell(f"caustics sites kept row {i}", tab, i, 1, v["n_points"], 1e-9)
        cell(f"caustics span row {i}", tab, i, 2, v["phi_span"], 1e-3)
        cell(f"caustics Hessian norm row {i}", tab, i, 3,
             v["hess_norm_max"], 1e-3)
    spans = [v["phi_span"] for v in primary.values()]
    bound("the span of phi does not grow under refinement",
          max(spans) - min(spans) < 0.05, f"spans {sorted(spans)}")
    bound("the Hessian norm is unchanged under refinement",
          len({round(v["hess_norm_max"], 3) for v in primary.values()}) == 1)

    if failures:
        print("MISMATCHES")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print(f"the manuscript agrees with results/ on {counts['cells']} table cells,"
          f" {counts['phrases']} numbers in the prose,"
          f" and {counts['bounds']} stated bounds")


def _side(key: str) -> int:
    return int(key.rsplit("|", 1)[1])


def _rate_constants(deg: dict) -> list[tuple[float, float, float]]:
    """The six (k+, k-, mu) triples of the tuned network, read from the module."""
    sys.path.insert(0, str(ROOT / "src"))
    from two_species_crn import TwoSpeciesCRN  # noqa: PLC0415

    out = []
    for i, r in enumerate(TwoSpeciesCRN().reactions):
        kf = deg["kf_star"] if i == deg["knob_index"] else r.kf
        out.append((kf, r.kb, math.log(kf / r.kb)))
    return out


if __name__ == "__main__":
    main()
