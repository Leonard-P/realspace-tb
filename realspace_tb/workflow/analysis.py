"""
Convergence analysis for sweeps over method.n_k and method.k_shift.

For every observable and every n_k, three numbers are computed from the quantity
Q = O(t) - O_equilibrium (the driven part; optionally restricted to a time window):

* spread(N)  = max over times/entries of [max_s Q(N, s) - min_s Q(N, s)]
               Since the error O_N(s) - O_inf has zero mean over the threaded flux s, this bounds
               the error of every single run with N k-points (for any shift / gauge origin),
               up to the sampling of s.
* change(N)  = max |Qbar(N) - Qbar(N_next)|, Qbar = average over the shifts
               (the shift average is the more accurate value: 4 equally spaced shifts at N are
               exactly a mesh of 4N points). Shows that the averages settle.
* signal(N)  = max |Qbar(N)|, the size of the effect at each N; spreads are given relative to the
               value at the largest N. The signal must settle at a finite value: since
               spread(N) <= 2 max|Q_N|, a spread that shrinks only because the quantity itself
               shrinks proves nothing. For a quantity whose true value is zero (e.g. forbidden by
               symmetry), only the absolute statement "zero within the spread" is meaningful.

Both spread(N) and change(N) should decrease with N; their slope on a log-log plot gives the
convergence order (about -1 or faster for gapless systems at T = 0, exponential with a gap / T > 0).

    from realspace_tb.workflow.analysis import convergence_report
    report = convergence_report(".../results/<name>", observables=["vorticity", "vort_flux"])
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .runner import load_results


def _driven(data: dict, name: str, subtract_equilibrium: bool) -> np.ndarray:
    q = np.asarray(data[name], dtype=float)
    eq = data.get(name + "_equilibrium")
    if subtract_equilibrium and eq is not None:
        q = q - np.asarray(eq, dtype=float)
    return q


def _group(results: list[dict]) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = defaultdict(list)
    for r in results:
        groups[int(r["config"]["method"]["n_k"])].append(r)
    return dict(sorted(groups.items()))


def convergence_report(sweep_dir: str | Path, observables: list[str] | None = None,
                       t_min: float = -np.inf, t_max: float = np.inf,
                       entries: np.ndarray | list[int] | None = None,
                       subtract_equilibrium: bool = True, verbose: bool = True) -> dict:
    """Spread over k_shift and change with n_k, per observable and n_k (see module docstring).

    t_min/t_max restrict the time window; `entries` selects sites/bonds/plaquettes (last axis).
    Returns {observable: {"n_k": [...], "shifts": [...], "spread": [...], "spread_rel": [...],
    "change": [...], "change_rel": [...], "signal": float, "slope_spread": float}}.
    """
    results = load_results(sweep_dir)
    if not results:
        raise FileNotFoundError(f"no finished runs in {sweep_dir}")
    groups = _group(results)
    all_names = [k for k in results[0]["data"]
                 if "__" not in k and not k.endswith("_equilibrium")]
    names = observables or all_names
    report = {}
    for name in names:
        if name not in results[0]["data"]:
            raise KeyError(f"{name!r} not in the results; available: {all_names}")
        times = np.asarray(results[0]["data"][name + "__times"], dtype=float)
        window = (times >= t_min) & (times <= t_max)
        n_ks, n_shift, spreads, means = [], [], [], []
        for n_k, runs in groups.items():
            Q = np.stack([_driven(r["data"], name, subtract_equilibrium) for r in runs])[:, window]
            if entries is not None:
                Q = Q[..., entries]
            n_ks.append(n_k)
            n_shift.append(len(runs))
            spreads.append(float((Q.max(axis=0) - Q.min(axis=0)).max()) if len(runs) > 1 else np.nan)
            means.append(Q.mean(axis=0))
        signals = [float(np.abs(m).max()) for m in means]       # size of the effect at every n_k
        signal = signals[-1] or np.nan
        changes = [float(np.abs(means[i] - means[i + 1]).max()) for i in range(len(means) - 1)] + [np.nan]
        spreads_a = np.array(spreads)
        ok = np.isfinite(spreads_a) & (spreads_a > 0)
        slope = (float(np.polyfit(np.log(np.array(n_ks)[ok]), np.log(spreads_a[ok]), 1)[0])
                 if ok.sum() >= 2 else np.nan)
        report[name] = {
            "n_k": n_ks, "shifts": n_shift, "spread": spreads, "spread_rel": [s / signal for s in spreads],
            "change": changes, "change_rel": [c / signal for c in changes], "signal": signal,
            "signal_per_n_k": signals,
            "slope_spread": slope,
        }
        if verbose:
            print(f"\n{name}   (signal = max |driven part| = {signal:.3e}; "
                  f"spread ~ n_k^{slope:.2f})")
            print(f"{'n_k':>7} {'shifts':>6} {'signal':>11} {'spread':>11} {'relative':>9} "
                  f"{'change to next':>15} {'relative':>9}")
            for i, n_k in enumerate(n_ks):
                print(f"{n_k:7d} {n_shift[i]:6d} {signals[i]:11.3e} {spreads[i]:11.3e} {spreads[i] / signal:9.1e} "
                      f"{changes[i]:15.3e} {changes[i] / signal:9.1e}")
            if signals[-1] < 0.5 * max(signals):
                print("  NOTE: the signal itself shrinks with n_k; a decreasing spread then does not show "
                      "convergence of a finite value (see the 'signal' column).")
    return report


def check_mesh_identity(sweep_dir: str | Path, name: str, subtract_equilibrium: bool = False) -> list[tuple]:
    """Consistency check of the data: the average over shifts {0, 1/m, ..., (m-1)/m} at N k-points
    equals the run with m*N k-points and shift 0. Returns (N, m, max abs difference) for every pair
    present in the sweep (differences should be at rounding level)."""
    groups = _group(load_results(sweep_dir))
    out = []
    for n_k, runs in groups.items():
        shifts = sorted(float(r["config"]["method"]["k_shift"]) for r in runs)
        m = len(shifts)
        if not np.allclose(shifts, np.arange(m) / m) or m * n_k not in groups:
            continue
        ref = [r for r in groups[m * n_k] if float(r["config"]["method"]["k_shift"]) == 0.0]
        if not ref:
            continue
        avg = np.mean([_driven(r["data"], name, subtract_equilibrium) for r in runs], axis=0)
        out.append((n_k, m, float(np.abs(avg - _driven(ref[0]["data"], name, subtract_equilibrium)).max())))
    return out


def plot_convergence(report: dict, path: str | Path | None = None):
    """Log-log plot of the relative spread (solid) and relative change (dashed) versus n_k."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, r in report.items():
        line, = ax.loglog(r["n_k"], r["spread_rel"], "o-", label=f"{name}: spread over k_shift")
        ax.loglog(r["n_k"][:-1], r["change_rel"][:-1], "s--", color=line.get_color(), alpha=0.7,
                  label=f"{name}: change to next n_k")
    ax.set_xlabel(r"$n_k$")
    ax.set_ylabel("relative to the driven signal")
    ax.legend(fontsize=7)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
