# Entropy production does not select attractors

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21752746.svg)](https://doi.org/10.5281/zenodo.21752746)

Code and data for the paper *Entropy production does not select attractors:
closed-form counter-examples, a thermodynamic gauge freedom, and the prefactor
that does decide* (Yang Chen). The manuscript itself is in
[`paper/pre_selection.pdf`](paper/pre_selection.pdf).

Every number quoted in the paper is produced by the scripts here and stored in
`results/` as JSON. A verification script re-derives each of them from those
files and fails on any discrepancy, so the manuscript and the computation cannot
drift apart silently.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# Check that every number in the manuscript matches results/.
.venv/bin/python scripts/check_pre_numbers.py

# Re-derive the claims independently of the scripts that produced them.
.venv/bin/python -m pytest -q
```

The checker reports how many table cells, prose numbers and stated bounds it
verified, and exits non-zero on the first mismatch. The test suite is deliberately
not a mirror of it: the tests re-derive the central identities by routes that do
not reuse the production code path. A checker that compares a manuscript against
the same file which generated it can only catch transcription slips, never a
wrong sign or a mislabelled provenance, so the two layers are kept independent on
purpose.

## Layout

| Path | What is in it |
|---|---|
| `src/` | The models and the machinery: reaction networks, lattice solves, Hamilton--Jacobi collocation, Riccati transport, the thermodynamic gauge |
| `scripts/` | One script per result; each writes a JSON file into `results/` |
| `tests/` | Independent re-derivations of the paper's claims |
| `results/` | Machine-readable output; the manuscript quotes nothing that is not here |
| `paper/` | LaTeX source and figures |

## Some entry points

| Script | Produces |
|---|---|
| `scripts/schlogl_gauge.py` | The equal-depth family and Table I: entropy production ranks the wells the wrong way |
| `scripts/mass_action_shift.py` | What changes under falling-factorial propensities (Sec. IV F) |
| `scripts/path_entropy.py` | The two failure modes of the path criterion (Sec. VII) |
| `scripts/predict_amplitude.py` | The escape prefactor predicted from rate functions alone |
| `scripts/occupation_closure.py` | The headline comparison, 1.1712 predicted against 1.1714 measured |
| `scripts/check_pre_numbers.py` | Manuscript against `results/` |

## A note on the mesoscopic convention

The finite-volume processes here are density-dependent jump processes, with
propensity `V w(n/V)` exactly. That is not the same as the falling-factorial
propensity of an elementary mass-action network, and the difference is `O(V^0)`
-- the order of the prefactor this paper is about. `src/bd_chain.py` demonstrates
the distinction on a chain where both are exactly solvable, and
`scripts/mass_action_shift.py` computes what it does to the counter-example. It
makes the counter-example stronger, not weaker.
