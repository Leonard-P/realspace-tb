"""
Parallel rendering of single frames (`orbitronics_2d.show_simulation_frame`) from stored workflow results.

A *render configuration* (TOML/JSON file or dict) says which stored results to plot, how to combine the
runs (mean over k_shift, helicity parts, ...), which frames, and every `PlotConfig` setting. A sweep over
any of these settings produces one figure file per (job, frame), e.g. one PDF per frame and B-field height.

    python -m realspace_tb.workflow render CONFIG --list                 # what would be rendered
    python -m realspace_tb.workflow render CONFIG --workers 8            # render everything locally
    python -m realspace_tb.workflow render-slurm CONFIG --account A --tasks 8 --cpus 16 --submit

or from Python / a notebook

    from realspace_tb.workflow import render
    render.run("frames.toml", workers=4)                     # render and save
    fig, ax = render.preview("frames.toml", job=0, frame=0)  # one figure, not saved
    lf, src, flow, cfg = render.frame_objects("frames.toml", job=0)
    orb.show_simulation_frame(lf, frame=10, vort_source_obs=src, vort_flow_obs=flow, config=cfg)

Configuration (see examples/render/frames_light_pulse.toml):

    name, output_dir             figures go to <output_dir>/<name>/ (relative paths: relative to the file)
    [datasets.<label>]           where the data come from and how runs are combined
        results                  a sweep folder written by `run` (<output_dir>/<name> of the simulation)
        terms                    [{select = {"<config path>" = value, ...}, weight = w}, ...]
                                 each term = mean over all runs that match `select` (e.g. all k_shifts),
                                 times `weight`; the terms are added. No terms: mean over all runs.
        scale                    {role = number or expression in a_nn, plaquette_area, pi}
        subtract_equilibrium     [roles]: subtract the stored "<name>_equilibrium" value
    [data]                       which dataset and which stored arrays feed the plot (the "roles"):
        dataset, densities, currents, current_vorts, vort_flow, vort_source
        (vort_flow / vort_source = "" means: not shown)
    [frames]                     index = [...] | times = [...] (a.u., nearest) | t_min, t_max, every
    [plot]                       any PlotConfig field ("auto" for None)
    [figure]                     formats, dpi, filename, title, efield_arrow, rcparams, tight_layout, ...
    [scales] shared              true: one normalisation (current_max, oam_vmax, ...) for all jobs
    [sweep.product] / [sweep.zip]  vary "data.*", "plot.*", "figure.*" or "frames.*" entries

All frames of a job are taken from one common time grid: the measurement times that all used arrays
share (e.g. lattice_frame every 5 steps and vort_flux every 10 steps -> every 10 steps). Unset
normalisations (current_max, oam_vmax, vorticity_flow_max, vorticity_source_max) are computed from the
whole common grid of the job's dataset, exactly as `show_simulation_frame` does with the full series,
so every frame of a job uses the same scale. The B-field colour limits are not: set
plot.bfield_vmin / bfield_vmax for a series of frames (the B field is too expensive to evaluate for all
frames just to find its maximum).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import difflib
import itertools
import json
import math
import multiprocessing as mp
import operator
import os
import re
import sys
import time
import types
import typing
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .config import ConfigError, _toml

AU_TO_FS = 0.02418884326585747
INF = float("inf")

ROLES = ("densities", "currents", "current_vorts", "vort_flow", "vort_source")
# stored arrays used when the default name is missing (runs without a lattice_frame observable)
FALLBACK_NAMES = {
    "lattice_frame__densities": "site_density",
    "lattice_frame__currents": "bond_current",
    "lattice_frame__current_vorts": "vorticity",
}
# PlotConfig fields that are per-frame lists: replaced by figure.title / figure.efield_arrow
PER_FRAME_FIELDS = {"frame_texts": "figure.title", "electric_field_vectors": "figure.efield_arrow"}
# PlotConfig normalisations that `scales.shared` fills in
SHARED_SCALE_FIELDS = {
    "current_max": "currents",
    "oam_vmax": "current_vorts",
    "vorticity_flow_max": "vort_flow",
    "vorticity_source_max": "vort_source",
}

RENDER_DEFAULTS: dict[str, Any] = {
    "name": "frames",
    "output_dir": "figures",
    "datasets": {},
    "data": {
        "dataset": None,                    # label in [datasets]; None: the only one
        "densities": "lattice_frame__densities",
        "currents": "lattice_frame__currents",
        "current_vorts": "lattice_frame__current_vorts",
        "vort_flow": "",                    # e.g. "vort_flux"; "" = no flow arrows
        "vort_source": "",                  # e.g. "vort_source"; "" = no source markers
    },
    "frames": {"index": None, "times": None, "t_min": -INF, "t_max": INF, "every": 1},
    "plot": {},
    "figure": {
        "formats": ["pdf"],                 # any matplotlib format: "pdf", "svg", "png", ...
        "dpi": 300,
        "filename": "{name}_{job}_f{frame:04d}",
        "title": None,                      # e.g. "t = {time_fs:.2f} fs"; None: no per-frame text
        "efield_arrow": False,              # draw E(t) of the run (from its config) at each frame
        "tight_layout": True,
        "bbox_inches": "tight",
        "transparent": False,
        "rcparams": {},                     # matplotlib rcParams, e.g. {"font.size" = 16}
        "editable_text": True,              # svg.fonttype = none, pdf.fonttype = 42 (text editable in Inkscape)
    },
    "scales": {"shared": False},
    "sweep": {"product": {}, "zip": {}},
}
DATASET_DEFAULTS: dict[str, Any] = {"results": None, "terms": [], "scale": {}, "subtract_equilibrium": []}
SWEEPABLE_SECTIONS = ("data", "plot", "figure", "frames")


# ============================================================================== configuration
def load_render_config(source: str | Path | dict) -> dict:
    """Read a render configuration and fill in the defaults (relative paths resolved against the file)."""
    if isinstance(source, dict):
        raw, base = copy.deepcopy(source), Path.cwd()
    else:
        path = Path(source)
        text = path.read_text()
        if path.suffix == ".json":
            raw = json.loads(text)
        else:
            if _toml is None:
                raise ConfigError("Reading TOML needs Python >= 3.11 or the 'tomli' package; use JSON otherwise.")
            raw = _toml.loads(text)
        base = path.resolve().parent
    unknown = set(raw) - set(RENDER_DEFAULTS)
    if unknown:
        raise ConfigError(f"unknown top-level key(s) {sorted(unknown)}; allowed: {sorted(RENDER_DEFAULTS)}")
    cfg = copy.deepcopy(RENDER_DEFAULTS)
    for key, value in raw.items():
        if key in ("data", "frames", "figure", "scales", "sweep"):
            if not isinstance(value, dict):
                raise ConfigError(f"[{key}] must be a table")
            bad = set(value) - set(RENDER_DEFAULTS[key])
            if bad:
                raise ConfigError(f"[{key}]: unknown key(s) {sorted(bad)}; allowed: {sorted(RENDER_DEFAULTS[key])}")
            cfg[key].update(value)
        else:
            cfg[key] = value
    cfg["output_dir"] = str(_resolve(cfg["output_dir"], base))
    if not cfg["datasets"]:
        raise ConfigError("no [datasets.<label>] section: say where the results are")
    for label, ds in cfg["datasets"].items():
        bad = set(ds) - set(DATASET_DEFAULTS)
        if bad:
            raise ConfigError(f"[datasets.{label}]: unknown key(s) {sorted(bad)}; allowed: {sorted(DATASET_DEFAULTS)}")
        full = {**copy.deepcopy(DATASET_DEFAULTS), **ds}
        if not full["results"]:
            raise ConfigError(f"[datasets.{label}] needs `results` (a sweep folder written by `run`)")
        full["results"] = str(_resolve(full["results"], base))
        for i, term in enumerate(full["terms"]):
            if not isinstance(term, dict) or set(term) - {"select", "weight"}:
                raise ConfigError(f"datasets.{label}.terms[{i}]: write {{select = {{...}}, weight = w}}")
            term.setdefault("select", {})
            term.setdefault("weight", 1.0)
        for role in list(full["scale"]) + list(full["subtract_equilibrium"]):
            if role not in ROLES:
                raise ConfigError(f"datasets.{label}: unknown role {role!r} in scale/subtract_equilibrium; "
                                  f"roles: {list(ROLES)}")
        cfg["datasets"][label] = full
    validate_plot_options(cfg["plot"], where="[plot]")
    return cfg


def _resolve(path: str, base: Path) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return p if p.is_absolute() else (base / p).resolve()


def _plot_fields() -> dict[str, dataclasses.Field]:
    from ..orbitronics_2d.plot_utils import PlotConfig
    return {f.name: f for f in dataclasses.fields(PlotConfig)}


def _allowed_types(annotation) -> tuple[set, bool]:
    """(base types, None allowed) of a PlotConfig annotation such as `float | None`."""
    if isinstance(annotation, str):          # postponed annotations
        annotation = eval(annotation, {"np": np, "list": list})  # noqa: S307 - trusted package source
    args = typing.get_args(annotation) if isinstance(annotation, types.UnionType) or typing.get_origin(
        annotation) is typing.Union else (annotation,)
    base = {typing.get_origin(a) or a for a in args if a is not type(None)}
    return base, type(None) in args


def validate_plot_options(plot: dict, where: str = "[plot]") -> None:
    """Every key must be a PlotConfig field, with a value of the right type ("auto" / "none" = None)."""
    fields = _plot_fields()
    for key, value in list(plot.items()):
        if key in PER_FRAME_FIELDS:
            raise ConfigError(f"{where}: {key} is set per frame by the renderer; use {PER_FRAME_FIELDS[key]}")
        if key not in fields:
            close = difflib.get_close_matches(key, fields, n=3)
            raise ConfigError(f"{where}: {key!r} is not a PlotConfig field"
                              + (f" (did you mean {', '.join(close)}?)" if close else ""))
        base, nullable = _allowed_types(fields[key].type)
        if value is None and nullable:
            continue
        if isinstance(value, str) and value.lower() in ("auto", "none") and nullable:
            plot[key] = None
            continue
        if bool in base:
            ok = isinstance(value, bool)
        elif float in base:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif int in base:
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif str in base:
            ok = isinstance(value, str)
        else:
            ok = True
        if not ok:
            hint = ' (TOML booleans are true/false without quotes)' if bool in base else ""
            raise ConfigError(f"{where}: {key} = {value!r} has the wrong type; expected "
                              f"{' or '.join(sorted(t.__name__ for t in base))}"
                              + (' or "auto"' if nullable else "") + hint)


# ---------------------------------------------------------------------------------- sweeps
def _set_path(job: dict, path: str, value: Any) -> None:
    section, _, key = path.partition(".")
    if section not in SWEEPABLE_SECTIONS or not key:
        raise ConfigError(f"sweep path {path!r}: must start with one of {list(SWEEPABLE_SECTIONS)}, "
                          f"e.g. 'plot.bfield_z_height'")
    if "." in key:
        raise ConfigError(f"sweep path {path!r}: only one level below [{section}] can be swept")
    if section != "plot" and key not in RENDER_DEFAULTS[section]:
        raise ConfigError(f"sweep path {path!r}: unknown key; allowed: {sorted(RENDER_DEFAULTS[section])}")
    job[section][key] = copy.deepcopy(value)


def expand_jobs(cfg: dict) -> list[dict]:
    """One job per combination of the sweep (product of `sweep.product`, with `sweep.zip` lists varied
    together); every job is validated. Frames are not part of the job: each job renders its frames."""
    product, zipped = cfg["sweep"]["product"], cfg["sweep"]["zip"]
    for name, table in (("product", product), ("zip", zipped)):
        for path, values in table.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"sweep.{name}: {path!r} needs a non-empty list")
    lengths = {len(v) for v in zipped.values()}
    if len(lengths) > 1:
        raise ConfigError(f"sweep.zip lists must have equal lengths, got {sorted(lengths)}")
    zip_rows = [dict(zip(zipped, row)) for row in zip(*zipped.values())] if zipped else [{}]
    prod_rows = [dict(zip(product, row)) for row in itertools.product(*product.values())] if product else [{}]
    jobs = []
    for prow in prod_rows:
        for zrow in zip_rows:
            swept = {**prow, **zrow}
            job = {s: copy.deepcopy(cfg[s]) for s in SWEEPABLE_SECTIONS}
            for path, value in swept.items():
                _set_path(job, path, value)
            validate_plot_options(job["plot"], where=f"job {len(jobs)} [plot]")
            ds = job["data"]["dataset"]
            if ds is None:
                if len(cfg["datasets"]) != 1:
                    raise ConfigError(f"several datasets {sorted(cfg['datasets'])}: set data.dataset "
                                      f"(or sweep over it)")
                ds = job["data"]["dataset"] = next(iter(cfg["datasets"]))
            if ds not in cfg["datasets"]:
                raise ConfigError(f"data.dataset = {ds!r} is not defined; datasets: {sorted(cfg['datasets'])}")
            job["_index"] = len(jobs)
            job["_swept"] = swept
            job["_label"] = _job_label(ds, swept)
            jobs.append(job)
    return jobs


def _fmt(v: Any) -> str:
    if v == "" or v is None:
        return "none"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "-".join(_fmt(x) for x in v)
    return str(v)


def _safe(text: str) -> str:
    """File-name safe: letters, digits, '.', '_', '-' only."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "x"


def _job_label(dataset: str, swept: dict) -> str:
    parts = [dataset] + [f"{p.split('.')[-1]}={_fmt(v)}" for p, v in swept.items() if p != "data.dataset"]
    return _safe("_".join(parts))


# ============================================================================== loading data
def _config_value(cfg: dict, path: str) -> Any:
    node: Any = cfg
    for key in path.split("."):
        if isinstance(node, list):
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            raise KeyError(path)
    return node


def _matches(value: Any, wanted: Any) -> bool:
    if isinstance(wanted, (int, float)) and not isinstance(wanted, bool) and isinstance(value, (int, float)):
        return math.isclose(float(value), float(wanted), rel_tol=1e-12, abs_tol=1e-12)
    return value == wanted


def _flat(cfg: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if not str(k).startswith("_"):
                out.update(_flat(v, f"{prefix}{k}."))
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            out.update(_flat(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = cfg
    return out


# keys that may differ between the runs that one term averages over
_AVERAGE_OVER = {"method.k_shift", "method.n_workers", "output_dir", "name"}


def _list_runs(results: str) -> list[dict]:
    folder = Path(results)
    if not folder.is_dir():
        raise ConfigError(f"results folder {folder} does not exist")
    runs = []
    for d in sorted(folder.iterdir()):
        if (d / "config.json").exists() and (d / "observables.npz").exists():
            runs.append({"dir": d, "config": json.loads((d / "config.json").read_text())})
    if not runs:
        raise ConfigError(f"no finished runs (config.json + observables.npz) in {folder}")
    return runs


def _term_runs(label: str, spec: dict) -> list[tuple[float, list[dict]]]:
    """[(weight, runs averaged by this term), ...]; checks that a term only averages over k_shift."""
    runs = _list_runs(spec["results"])
    terms = spec["terms"] or [{"select": {}, "weight": 1.0}]
    out = []
    for i, term in enumerate(terms):
        chosen = []
        for r in runs:
            try:
                if all(_matches(_config_value(r["config"], p), v) for p, v in term["select"].items()):
                    chosen.append(r)
            except KeyError as err:
                raise ConfigError(f"datasets.{label}.terms[{i}].select: {err.args[0]!r} is not in the run "
                                  f"configs (use dotted paths such as 'fields.0.ellipticity')") from None
        if not chosen:
            raise ConfigError(f"datasets.{label}.terms[{i}]: no run in {spec['results']} matches "
                              f"{term['select']}")
        flats = [_flat(r["config"]) for r in chosen]
        differing = sorted(k for k in set().union(*flats)
                           if k not in _AVERAGE_OVER and len({json.dumps(f.get(k)) for f in flats}) > 1)
        if differing:
            raise ConfigError(f"datasets.{label}.terms[{i}] averages over runs that differ in {differing}; "
                              f"add these to `select` (only method.k_shift may differ)")
        shifts = sorted(float(_config_value(r["config"], "method.k_shift")) for r in chosen
                        if "method" in r["config"])
        if len(shifts) > 1 and not np.allclose(shifts, np.arange(len(shifts)) / len(shifts)):
            warnings.warn(f"datasets.{label}.terms[{i}]: k_shifts {shifts} are not equally spaced "
                          f"(missing runs?); the mean is then not an exact finer mesh", stacklevel=2)
        out.append((float(term["weight"]), chosen))
    return out


def _equilibrium_key(name: str) -> str:
    prefix, sep, rest = name.partition("__")
    return f"{prefix}_equilibrium{sep}{rest}"


def _times_key(name: str) -> str:
    return name.partition("__")[0] + "__times"


def _resolve_name(name: str, available: set[str]) -> str:
    if name in available:
        return name
    alt = FALLBACK_NAMES.get(name)
    if alt and alt in available:
        return alt
    raise ConfigError(f"stored array {name!r} not found"
                      + (f" (nor {alt!r})" if alt else "") + f"; available: {sorted(available)}")


_SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_scale(expr: Any, names: dict[str, float]) -> float:
    """A number, or an arithmetic expression in a_nn, plaquette_area, pi (no other names or calls)."""
    if isinstance(expr, (int, float)) and not isinstance(expr, bool):
        return float(expr)
    if not isinstance(expr, str):
        raise ConfigError(f"scale {expr!r}: give a number or an expression string")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](ev(node.operand))
        raise ConfigError(f"scale {expr!r}: only numbers, + - * / ** and the names {sorted(names)}")

    return float(ev(ast.parse(expr, mode="eval")))


@dataclasses.dataclass
class Dataset:
    """Combined arrays of one [datasets.<label>] entry: role -> (times, values)."""
    label: str
    config: dict                                   # reference run config (geometry, fields)
    geometry: Any
    arrays: dict[str, tuple[np.ndarray, np.ndarray]]
    runs_used: list[tuple[float, list[str]]]      # (weight, run folders) per term

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes + v.nbytes for t, v in self.arrays.values())


def _role_names(job_data: dict) -> dict[str, str]:
    """role -> stored array name, for the roles the job uses."""
    return {r: job_data[r] for r in ROLES if job_data.get(r)}


def load_dataset(label: str, spec: dict, names: dict[str, str]) -> Dataset:
    """Load and combine the stored arrays `names` (role -> stored name) of one dataset."""
    from . import build
    term_runs = _term_runs(label, spec)
    ref_cfg = term_runs[0][1][0]["config"]
    geometry = build.build_geometry(ref_cfg)
    consts = {"a_nn": float(geometry.a_nn), "plaquette_area": float(geometry.plaquette_area), "pi": math.pi}
    n_plaq = int(np.asarray(geometry.plaquettes[1]).shape[0])
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for role, wanted in names.items():
        total, times = None, None
        for weight, runs in term_runs:
            acc = None
            for r in runs:
                with np.load(r["dir"] / "observables.npz") as z:
                    available = set(z.files)
                    name = _resolve_name(wanted, available)
                    tkey = _times_key(name)
                    if tkey not in available:
                        raise ConfigError(f"{r['dir']}: no times {tkey!r} for {name!r}")
                    t = np.asarray(z[tkey], dtype=float)
                    v = np.asarray(z[name], dtype=float)
                    if role in spec["subtract_equilibrium"]:
                        ekey = _equilibrium_key(name)
                        if ekey not in available:
                            raise ConfigError(f"{r['dir']}: no {ekey!r} to subtract (save_equilibrium off?)")
                        v = v - np.asarray(z[ekey], dtype=float)
                if times is None:
                    times = t
                elif t.shape != times.shape or not np.allclose(t, times):
                    raise ConfigError(f"dataset {label}: runs have different measurement times for {name!r}")
                acc = v if acc is None else acc + v
            contribution = weight * acc / len(runs)
            total = contribution if total is None else total + contribution
        if role == "vort_flow" and total.ndim == 2 and total.shape[1] == n_plaq * n_plaq:
            total = total.reshape(total.shape[0], n_plaq, n_plaq)
        if role in spec["scale"]:
            total = total * _eval_scale(spec["scale"][role], consts)
        arrays[role] = (times, total)
    used = [(w, [r["dir"].name for r in runs]) for w, runs in term_runs]
    return Dataset(label, ref_cfg, geometry, arrays, used)


def _dataset_times(spec: dict, names: dict[str, str]) -> dict[str, np.ndarray]:
    """Measurement times per role, read from the first run only (cheap: no data arrays loaded)."""
    first = _list_runs(spec["results"])[0]
    out = {}
    with np.load(first["dir"] / "observables.npz") as z:
        available = set(z.files)
        for role, wanted in names.items():
            out[role] = np.asarray(z[_times_key(_resolve_name(wanted, available))], dtype=float)
    return out


# ============================================================================== frames
def common_grid(times: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Times shared by all roles, and for each role the indices of these times in its own series."""
    def key(t):
        return np.round(np.asarray(t, dtype=float), 6)
    common = None
    for t in times.values():
        common = key(t) if common is None else np.intersect1d(common, key(t))
    if common is None or common.size == 0:
        raise ConfigError("the selected arrays have no measurement time in common; check the strides")
    index = {role: np.searchsorted(key(t), common) for role, t in times.items()}
    return common, index


def select_frames(spec: dict, grid: np.ndarray) -> list[int]:
    """Frame indices on the common grid from [frames]: index | times | t_min/t_max/every."""
    n = len(grid)
    spec = {k: ([v] if k in ("index", "times") and isinstance(v, (int, float)) and not isinstance(v, bool)
                else v) for k, v in spec.items()}           # a single number = a one-element list
    if spec.get("index") is not None:
        idx = [int(i) + n if int(i) < 0 else int(i) for i in spec["index"]]
        bad = [i for i in idx if not 0 <= i < n]
        if bad:
            raise ConfigError(f"frames.index {bad} outside 0..{n - 1} (the common grid has {n} frames)")
    elif spec.get("times") is not None:
        idx = [int(np.argmin(np.abs(grid - float(t)))) for t in spec["times"]]
    else:
        sel = np.nonzero((grid >= float(spec["t_min"])) & (grid <= float(spec["t_max"])))[0]
        idx = list(sel[:: max(1, int(spec["every"]))])
    return sorted(dict.fromkeys(idx))


# ============================================================================== the plan
@dataclasses.dataclass
class Item:
    job: int
    frame: int
    time: float
    files: list[str]


def plan(config: str | Path | dict) -> dict:
    """Jobs, rendered items (job, frame, files) and the common time grid of every job; no data loaded."""
    cfg = load_render_config(config)
    jobs = expand_jobs(cfg)
    out_dir = Path(cfg["output_dir"]) / _safe(cfg["name"])
    times_cache: dict[tuple, dict] = {}
    items: list[Item] = []
    grids = {}
    for job in jobs:
        names = _role_names(job["data"])
        ds = job["data"]["dataset"]
        key = (ds, tuple(sorted(names.items())))
        if key not in times_cache:
            times_cache[key] = _dataset_times(cfg["datasets"][ds], names)
        grid, _ = common_grid(times_cache[key])
        grids[job["_index"]] = grid
        fig = job["figure"]
        formats = [fig["formats"]] if isinstance(fig["formats"], str) else list(fig["formats"])
        for f in select_frames(job["frames"], grid):
            fields = {"name": cfg["name"], "job": job["_label"], "job_index": job["_index"], "dataset": ds,
                      "frame": f, "time": float(grid[f]), "time_fs": float(grid[f]) * AU_TO_FS,
                      **{p.split(".")[-1]: v for p, v in job["_swept"].items()}}
            try:
                stem = fig["filename"].format(**fields)
            except (KeyError, ValueError, IndexError) as err:
                raise ConfigError(f"figure.filename {fig['filename']!r}: {err!r}; available fields: "
                                  f"{sorted(fields)}") from None
            stem = _safe(stem)
            items.append(Item(job["_index"], f, float(grid[f]), [str(out_dir / f"{stem}.{fmt}") for fmt in formats]))
    files = [p for it in items for p in it.files]
    dup = sorted({p for p in files if files.count(p) > 1})
    if dup:
        raise ConfigError(f"several items write the same file, e.g. {dup[0]}; put the swept values into "
                          f"figure.filename (e.g. '{{job}}')")
    return {"config": cfg, "jobs": jobs, "items": items, "grids": grids, "out_dir": out_dir}


# ============================================================================== rendering
class _Series:
    """Stand-in for a finalized observable: `.values` and `.measurement_times`."""

    def __init__(self, values, times):
        self.values = values
        self.measurement_times = times


class _LatticeFrames(_Series):
    """Stand-in for a finalized LatticeFrameObservable (values dict + geometry)."""

    def __init__(self, geometry, values, times):
        super().__init__(values, times)
        self.geometry = geometry


_STATE: dict[str, Any] = {"plan": None, "datasets": {}, "aligned": {}, "shared": None}


def _dataset_for(job: dict) -> Dataset:
    names = _role_names(job["data"])
    label = job["data"]["dataset"]
    key = (label, tuple(sorted(names.items())))
    if key not in _STATE["datasets"]:
        _STATE["datasets"][key] = load_dataset(label, _STATE["plan"]["config"]["datasets"][label], names)
    return _STATE["datasets"][key]


def _aligned(job: dict) -> dict[str, np.ndarray]:
    """role -> values on the job's common grid."""
    ds = _dataset_for(job)
    key = (job["data"]["dataset"], tuple(sorted(_role_names(job["data"]).items())))
    if key not in _STATE["aligned"]:
        grid, index = common_grid({r: t for r, (t, _) in ds.arrays.items()})
        _STATE["aligned"][key] = {"_grid": grid, **{r: v[index[r]] for r, (_, v) in ds.arrays.items()}}
    return _STATE["aligned"][key]


def _shared_scales() -> dict[str, float]:
    """Maximum |value| of every normalised role over all jobs (scales.shared = true)."""
    if _STATE["shared"] is None:
        out: dict[str, float] = {}
        for job in _STATE["plan"]["jobs"]:
            arr = _aligned(job)
            for field, role in SHARED_SCALE_FIELDS.items():
                if role in arr and arr[role].size:
                    out[field] = max(out.get(field, 0.0), float(np.max(np.abs(arr[role]))))
        _STATE["shared"] = out
    return _STATE["shared"]


def _efield_vectors(cfg: dict, grid: np.ndarray) -> list[np.ndarray]:
    from . import build
    comps = build.build_fields(cfg)
    vecs = np.zeros((len(grid), 2))
    for c in comps:
        amp = np.asarray([float(c.at_time(float(t))) for t in grid])
        vecs += amp[:, None] * np.asarray(c.direction, dtype=float)[None, :2]
    return list(vecs)


def frame_objects(config: str | Path | dict, job: int = 0):
    """(lattice_frame, vort_source, vort_flow, PlotConfig) of one job, ready for
    `orbitronics_2d.show_simulation_frame` (frame indices refer to the job's common time grid)."""
    _STATE.update(plan=plan(config), datasets={}, aligned={}, shared=None)
    return _scene_inputs(_STATE["plan"]["jobs"][job])


def _scene_inputs(job: dict):
    from ..orbitronics_2d.plot_utils import PlotConfig
    ds = _dataset_for(job)
    arr = _aligned(job)
    grid = arr["_grid"]
    values = {"densities": arr["densities"], "currents": arr["currents"]}
    if "current_vorts" in arr:
        values["current_vorts"] = arr["current_vorts"]
    lattice = _LatticeFrames(ds.geometry, values, grid)
    source = _Series(arr["vort_source"], grid) if "vort_source" in arr else None
    flow = _Series(arr["vort_flow"], grid) if "vort_flow" in arr else None

    options = dict(job["plot"])
    if _STATE["plan"]["config"]["scales"]["shared"]:
        for field, value in _shared_scales().items():
            if options.get(field) is None:
                options[field] = value
    fig = job["figure"]
    if fig["title"]:
        fields = {"dataset": job["data"]["dataset"], "job": job["_label"],
                  **{p.split(".")[-1]: v for p, v in job["_swept"].items()}}
        options["frame_texts"] = [fig["title"].format(frame=i, time=float(t), time_fs=float(t) * AU_TO_FS, **fields)
                                  for i, t in enumerate(grid)]
    if fig["efield_arrow"]:
        options["electric_field_vectors"] = _efield_vectors(ds.config, grid)
    return lattice, source, flow, PlotConfig(**options)


def _rc(fig: dict) -> dict:
    rc = dict(fig["rcparams"])
    if fig["editable_text"]:
        rc.setdefault("svg.fonttype", "none")
        rc.setdefault("pdf.fonttype", 42)
    return rc


def _draw(job: dict, frame: int):
    import matplotlib.pyplot as plt
    from ..orbitronics_2d.plot_utils import _create_scene, _update_scene
    lattice, source, flow, pconf = _scene_inputs(job)
    fig, ax, ctx = _create_scene(lattice_frame_obs=lattice, config=pconf, vort_source_obs=source,
                                 vort_flow_obs=flow, initial_frame=frame)
    _update_scene(ctx, frame)
    if job["figure"]["tight_layout"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            plt.tight_layout()
    return fig, ax


def preview(config: str | Path | dict, job: int = 0, frame: int | None = None, time_: float | None = None):
    """Draw one frame of one job exactly as the renderer would (not saved). `frame` indexes the job's
    common grid; or give `time_` (a.u., nearest frame). Default: the job's first selected frame."""
    import matplotlib.pyplot as plt
    _STATE.update(plan=plan(config), datasets={}, aligned={}, shared=None)
    p = _STATE["plan"]
    j = p["jobs"][job]
    grid = p["grids"][job]
    if time_ is not None:
        frame = int(np.argmin(np.abs(grid - time_)))
    if frame is None:
        frame = next(it.frame for it in p["items"] if it.job == job)
    with plt.rc_context(_rc(j["figure"])):
        return _draw(j, frame)


def _render_item(item: Item, overwrite: bool) -> tuple[Item, str, float]:
    import matplotlib.pyplot as plt
    if not overwrite and all(Path(f).exists() for f in item.files):
        return item, "exists", 0.0
    t0 = time.perf_counter()
    job = _STATE["plan"]["jobs"][item.job]
    figcfg = job["figure"]
    with plt.rc_context(_rc(figcfg)):
        fig, _ = _draw(job, item.frame)
        for f in item.files:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(f).with_name(Path(f).stem + ".part" + Path(f).suffix)
            fig.savefig(tmp, dpi=figcfg["dpi"], bbox_inches=figcfg["bbox_inches"],
                        transparent=figcfg["transparent"])
            os.replace(tmp, f)                      # never leave a half-written figure behind
        plt.close(fig)
    return item, "written", time.perf_counter() - t0


def _worker_init(state: dict | None) -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    if state is not None:                           # spawn: the plan comes pickled, data are loaded lazily
        _STATE.update(state)


def _worker(args):
    item, overwrite = args
    try:
        return _render_item(item, overwrite)
    except Exception as err:                        # report and continue with the other frames
        import traceback
        return item, "failed: " + "".join(traceback.format_exception_only(type(err), err)).strip() \
            + "\n" + traceback.format_exc(), 0.0


def _task_items(items: list[Item], task: int, n_tasks: int) -> list[Item]:
    """Contiguous, balanced chunk `task` of `n_tasks` (consecutive frames share their dataset)."""
    if not 0 <= task < n_tasks:
        raise ConfigError(f"task {task} outside 0..{n_tasks - 1}")
    bounds = np.linspace(0, len(items), n_tasks + 1).round().astype(int)
    return items[bounds[task]:bounds[task + 1]]


def write_manifest(p: dict) -> Path:
    """<out>/render_manifest.json: config, jobs (swept values, runs used) and every item's files."""
    out = p["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "config": p["config"],
        "jobs": [{"index": j["_index"], "label": j["_label"], "swept": j["_swept"], "data": j["data"],
                  "plot": j["plot"], "figure": j["figure"], "frames": j["frames"]} for j in p["jobs"]],
        "items": [dataclasses.asdict(it) for it in p["items"]],
    }
    path = out / "render_manifest.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    os.replace(tmp, path)
    return path


def run(config: str | Path | dict, workers: int = 1, task: int = 0, n_tasks: int = 1,
        overwrite: bool = False, verbose: bool = True,
        start_method: str | None = None) -> list[tuple[Item, str, float]]:
    """Render the items of chunk `task` of `n_tasks` (all items by default) with `workers` processes.
    Existing figures are skipped unless `overwrite`. Returns (item, status, seconds) per item.

    start_method: "forkserver" (default on Linux) or "spawn" (default elsewhere): every worker
    starts clean and loads the data it needs once. "fork" shares the parent's loaded data instead,
    but is not safe after the parent has drawn figures (matplotlib's font objects are not fork-safe)."""
    p = plan(config)
    _STATE.update(plan=p, datasets={}, aligned={}, shared=None)
    mine = _task_items(p["items"], task, n_tasks)
    write_manifest(p)
    todo = [it for it in mine if overwrite or not all(Path(f).exists() for f in it.files)]
    if verbose:
        print(f"[render {p['config']['name']}] task {task}/{n_tasks}: {len(mine)} of {len(p['items'])} items, "
              f"{len(mine) - len(todo)} already exist, {workers} worker(s) -> {p['out_dir']}", flush=True)
    if not todo:
        return [(it, "exists", 0.0) for it in mine]

    method = start_method or ("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
    if workers > 1 and method == "fork":
        # load the data once in the parent; forked workers share it (copy-on-write)
        t0 = time.perf_counter()
        for job_index in sorted({it.job for it in todo}):
            _aligned(p["jobs"][job_index])
        if p["config"]["scales"]["shared"]:
            _shared_scales()
        if verbose:
            mb = sum(d.nbytes for d in _STATE["datasets"].values()) / 2**20
            print(f"[render] data loaded in {time.perf_counter() - t0:.1f} s ({mb:.0f} MB)", flush=True)

    results = []
    args = [(it, overwrite) for it in todo]
    if workers <= 1:
        _worker_init(None)
        iterator = map(_worker, args)
        pool = None
    else:
        ctx = mp.get_context(method)
        state = None if method == "fork" else {"plan": p, "datasets": {}, "aligned": {}, "shared": None}
        pool = ctx.Pool(processes=workers, initializer=_worker_init, initargs=(state,))
        iterator = pool.imap_unordered(_worker, args)
    try:
        for item, status, seconds in iterator:
            results.append((item, status, seconds))
            if verbose:
                name = Path(item.files[0]).name if item.files else "?"
                print(f"[render] job {item.job} frame {item.frame} (t = {item.time:.2f}): {status} "
                      f"{name} {seconds:.1f} s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    failed = [r for r in results if r[1].startswith("failed")]
    if verbose:
        print(f"[render] done: {sum(r[1] == 'written' for r in results)} written, {len(failed)} failed", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} frame(s) failed; first: job {failed[0][0].job} frame "
                           f"{failed[0][0].frame}: {failed[0][1]}")
    return results


# ============================================================================== command line
RENDER_SLURM_TEMPLATE = """#!/bin/bash
# generated by: python -m realspace_tb.workflow render-slurm {config}
#SBATCH -J {job_name}
#SBATCH -A {account}
#SBATCH -p {partition}
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH -t {time}
#SBATCH --array=0-{last}{throttle}
#SBATCH -o {log_dir}/%x_%A_%a.out
{qos_line}
set -eo pipefail
source "{env_file}"
export MPLBACKEND=Agg
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" "$PYTHON" -m realspace_tb.workflow render "{config}" \\
    --task "$SLURM_ARRAY_TASK_ID" --n-tasks {n_tasks} --workers "$SLURM_CPUS_PER_TASK"
"""


def cmd_render(args) -> None:
    if args.list:
        p = plan(args.config)
        print(f"{len(p['jobs'])} job(s), {len(p['items'])} item(s) -> {p['out_dir']}")
        for job in p["jobs"]:
            its = [it for it in p["items"] if it.job == job["_index"]]
            grid = p["grids"][job["_index"]]
            done = sum(all(Path(f).exists() for f in it.files) for it in its)
            swept = ", ".join(f"{k}={_fmt(v)}" for k, v in job["_swept"].items()) or "-"
            print(f"  job {job['_index']:3d} [{job['_label']}]  {swept}")
            print(f"      dataset {job['data']['dataset']}, common grid {len(grid)} frames "
                  f"(t = {grid[0]:g} ... {grid[-1]:g}, dt = {np.diff(grid).min() if len(grid) > 1 else 0:g}), "
                  f"{len(its)} frame(s) selected, {done} done")
            for it in its[: args.show]:
                print(f"      frame {it.frame:5d}  t = {it.time:10.3f}  {Path(it.files[0]).name}")
            if len(its) > args.show:
                print(f"      ... ({len(its) - args.show} more)")
        return
    env = os.environ
    task = args.task if args.task is not None else int(env.get("SLURM_ARRAY_TASK_ID", 0))
    n_tasks = args.n_tasks if args.n_tasks is not None else int(env.get("SLURM_ARRAY_TASK_COUNT", 1))
    workers = args.workers if args.workers is not None else int(env.get("SLURM_CPUS_PER_TASK", 1))
    run(args.config, workers=workers, task=task, n_tasks=n_tasks, overwrite=args.overwrite,
        start_method=args.start_method)


def cmd_render_slurm(args) -> None:
    import subprocess
    config = str(Path(args.config).resolve())
    p = plan(config)
    n_items = len(p["items"])
    todo = sum(not all(Path(f).exists() for f in it.files) for it in p["items"])
    n_tasks = max(1, min(args.tasks, n_items))
    name = _safe(p["config"]["name"])
    log_dir = str(Path(args.log_dir).resolve())
    script = RENDER_SLURM_TEMPLATE.format(
        config=config, job_name=args.job_name or f"render_{name}", account=args.account,
        partition=args.partition, cpus=args.cpus, mem=args.mem, time=args.time, last=n_tasks - 1,
        throttle=f"%{args.max_parallel}" if args.max_parallel else "", log_dir=log_dir,
        env_file=str(Path(args.env).resolve()), n_tasks=n_tasks,
        qos_line=f"#SBATCH -q {args.qos}\n" if args.qos else "")
    out = Path(args.script or f"render_{name}.slurm")
    out.write_text(script)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    per_task = math.ceil(n_items / n_tasks)
    print(f"wrote {out}: {n_items} figures ({todo} not done yet) in {n_tasks} task(s) of <= {per_task} "
          f"frames, {args.cpus} worker processes each -> {p['out_dir']}")
    cmd = ["sbatch", str(out)]
    print("submit with:  " + " ".join(cmd))
    if args.submit:
        if todo == 0:
            print("nothing to do: all figures exist (use `render --overwrite` to redo them)")
            return
        subprocess.run(cmd, check=True)


def add_commands(sub) -> None:
    sp = sub.add_parser("render", help="render frames (show_simulation_frame) from stored results")
    sp.add_argument("config", help="render configuration (TOML/JSON)")
    sp.add_argument("--list", action="store_true", help="only show jobs, frames and file names")
    sp.add_argument("--show", type=int, default=5, help="with --list: frames shown per job")
    sp.add_argument("--task", type=int, default=None, help="chunk index (default: $SLURM_ARRAY_TASK_ID or 0)")
    sp.add_argument("--n-tasks", type=int, default=None, help="number of chunks (default: $SLURM_ARRAY_TASK_COUNT or 1)")
    sp.add_argument("--workers", type=int, default=None, help="processes (default: $SLURM_CPUS_PER_TASK or 1)")
    sp.add_argument("--overwrite", action="store_true", help="render again even if the files exist")
    sp.add_argument("--start-method", choices=["fork", "spawn", "forkserver"], default=None,
                    help="multiprocessing start method (default: forkserver on Linux, else spawn)")
    sp.set_defaults(func=cmd_render)

    sp = sub.add_parser("render-slurm", help="write (and submit) a Slurm array script for `render`")
    sp.add_argument("config")
    sp.add_argument("--account", required=True)
    sp.add_argument("--partition", default="normal")
    sp.add_argument("--qos", default=None)
    sp.add_argument("--tasks", type=int, default=4, help="array tasks; the frames are split among them")
    sp.add_argument("--cpus", type=int, default=16, help="worker processes (cores) per task")
    sp.add_argument("--mem", default="32G")
    sp.add_argument("--time", default="02:00:00")
    sp.add_argument("--max-parallel", type=int, default=None)
    sp.add_argument("--env", default="cluster_env.sh")
    sp.add_argument("--log-dir", default="logs")
    sp.add_argument("--job-name", default=None)
    sp.add_argument("--script", default=None)
    sp.add_argument("--submit", action="store_true")
    sp.set_defaults(func=cmd_render_slurm)
