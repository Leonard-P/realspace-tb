"""Tests for the parallel frame renderer (workflow/render.py).

Run from the folder that contains `realspace_tb`:   python -m pytest realspace_tb/tests/test_render.py -q
"""

import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import realspace_tb as tb  # noqa: E402
import realspace_tb.orbitronics_2d as orb  # noqa: E402
from realspace_tb.orbitronics_2d.plot_utils import _build_bfield_plane  # noqa: E402
from realspace_tb.workflow import (
    ConfigError,
    expand,
    load_config,
    run_simulation,
)  # noqa: E402
from realspace_tb.workflow import render  # noqa: E402
from realspace_tb.workflow.__main__ import main as cli  # noqa: E402

SIM = {
    "name": "tiny_pulse",
    "system": {"Lx": 9, "Ly": 4, "pbc_x": False, "pbc_y": True},
    "method": {"mode": "kspace", "n_k": 6, "n_workers": 1},
    "state": {"beta": 1053.0},
    "time": {"dt": 0.2, "total_time": 60.0},
    "fields": [
        {
            "type": "elliptical_pulse",
            "E0": 1e-3,
            "t_c": 30.0,
            "sigma": 8.0,
            "omega": 0.3,
        }
    ],
    "observables": [
        {"name": "lattice_frame", "stride": 5},
        {"name": "vort_flux", "stride": 10},
        {"name": "vort_source", "stride": 5},
    ],
    "sweep": {
        "product": {"fields.0.ellipticity": [1.0, -1.0], "method.k_shift": [0.0, 0.5]}
    },
}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    cfg = copy.deepcopy(SIM)
    cfg["output_dir"] = str(out)
    for run in expand(load_config(cfg)):
        run_simulation(run)
    return out / "tiny_pulse"


def base_config(results, out):
    return {
        "name": "frames",
        "output_dir": str(out),
        "datasets": {
            "pos": {
                "results": str(results),
                "terms": [{"select": {"fields.0.ellipticity": 1.0}}],
                "scale": {"current_vorts": "a_nn / plaquette_area"},
            },
            "odd": {
                "results": str(results),
                "terms": [
                    {"select": {"fields.0.ellipticity": 1.0}, "weight": 0.5},
                    {"select": {"fields.0.ellipticity": -1.0}, "weight": -0.5},
                ],
            },
        },
        "data": {
            "dataset": "pos",
            "vort_flow": "vort_flux",
            "vort_source": "vort_source",
        },
        "frames": {"times": [24.0, 36.0]},
        "plot": {
            "show_bfield_underlay": True,
            "bfield_x_pixels": 24,
            "bfield_y_pixels": 24,
            "bfield_vmin": -1e-5,
            "bfield_vmax": 1e-5,
            "oam_arrow_color_mode": "continuous",
        },
        "figure": {"formats": ["png"], "dpi": 40, "filename": "{job}_f{frame:03d}"},
    }


def _npz(results):
    runs = []
    for d in sorted(Path(results).iterdir()):
        cfg = json.loads((d / "config.json").read_text())
        with np.load(d / "observables.npz") as z:
            runs.append((cfg, {k: z[k] for k in z.files}))
    return runs


# ------------------------------------------------------------------------------------ plan
def test_plan_common_grid_frames_and_names(results, tmp_path):
    p = render.plan(base_config(results, tmp_path))
    grid = p["grids"][0]
    # lattice_frame every 5 steps, vort_flux every 10 -> common grid every 10 steps = 2 a.u.
    assert np.allclose(np.diff(grid), 2.0)
    assert [it.time for it in p["items"]] == [24.0, 36.0]
    assert Path(p["items"][0].files[0]).name == "pos_f012.png"


def test_sweep_jobs_and_duplicate_file_names(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["sweep"] = {
        "product": {"data.dataset": ["pos", "odd"], "plot.bfield_z_height": [0.0, 2.0]}
    }
    p = render.plan(cfg)
    assert len(p["jobs"]) == 4 and len(p["items"]) == 8
    assert {j["_label"] for j in p["jobs"]} == {
        "pos_bfield_z_height_0",
        "pos_bfield_z_height_2",
        "odd_bfield_z_height_0",
        "odd_bfield_z_height_2",
    }
    cfg["figure"]["filename"] = "f{frame:03d}"  # loses the swept values -> clash
    with pytest.raises(ConfigError, match="same file"):
        render.plan(cfg)


def test_frame_selection_variants():
    grid = np.arange(0.0, 20.0, 2.0)
    assert render.select_frames({"index": [0, -1], "times": None}, grid) == [0, 9]
    assert render.select_frames({"index": None, "times": [3.1, 2.9]}, grid) == [1, 2]
    spec = {"index": None, "times": None, "t_min": 4.0, "t_max": 12.0, "every": 2}
    assert render.select_frames(spec, grid) == [2, 4, 6]
    with pytest.raises(ConfigError):
        render.select_frames({"index": [10]}, grid)


# ------------------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    "plot, match",
    [
        ({"oam_arow_radius": 1.0}, "did you mean oam_arrow_radius"),
        ({"show_bfield_underlay": "True"}, "true/false without quotes"),
        ({"bfield_x_pixels": 10.5}, "wrong type"),
        ({"frame_texts": ["a"]}, "figure.title"),
    ],
)
def test_plot_validation(results, tmp_path, plot, match):
    cfg = base_config(results, tmp_path)
    cfg["plot"].update(plot)
    with pytest.raises(ConfigError, match=match):
        render.plan(cfg)


def test_auto_means_none(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["plot"]["oam_vmax"] = "auto"
    assert render.plan(cfg)["jobs"][0]["plot"]["oam_vmax"] is None


def test_term_that_mixes_parameters_is_rejected(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["datasets"]["pos"]["terms"] = []  # all runs: both ellipticities mixed
    with pytest.raises(ConfigError, match="fields.0.ellipticity"):
        render.frame_objects(cfg, job=0)


# ---------------------------------------------------------------------------- data combination
def test_weighted_terms_scale_and_flow_shape(results, tmp_path):
    cfg = base_config(results, tmp_path)
    runs = _npz(results)
    pos = [d for c, d in runs if c["fields"][0]["ellipticity"] == 1.0]
    neg = [d for c, d in runs if c["fields"][0]["ellipticity"] == -1.0]
    geo = orb.HoneycombLatticeGeometry(Lx=9, Ly=4, a_nn=2.6834, pbc_x=False, pbc_y=True)

    lf, src, flow, pc = render.frame_objects(cfg, job=0)  # "pos"
    sl = slice(None, None, 2)  # lattice_frame -> common grid
    want = (
        np.mean([d["lattice_frame__current_vorts"] for d in pos], axis=0)[sl]
        * geo.a_nn
        / geo.plaquette_area
    )
    assert np.allclose(lf.values["current_vorts"], want)
    assert flow.values.shape[1:] == (want.shape[1], want.shape[1])
    assert np.allclose(flow.values, np.mean([d["vort_flux"] for d in pos], axis=0))
    assert np.allclose(src.values, np.mean([d["vort_source"] for d in pos], axis=0)[sl])

    cfg["data"]["dataset"] = "odd"
    lf, *_ = render.frame_objects(cfg, job=0)
    odd = (
        0.5
        * (
            np.mean([d["lattice_frame__currents"] for d in pos], axis=0)
            - np.mean([d["lattice_frame__currents"] for d in neg], axis=0)
        )[sl]
    )
    assert np.allclose(lf.values["currents"], odd)


def test_subtract_equilibrium(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["datasets"]["pos"]["subtract_equilibrium"] = ["densities"]
    lf, *_ = render.frame_objects(cfg, job=0)
    assert (
        np.abs(lf.values["densities"][0]).max() < 1e-10
    )  # before the pulse = equilibrium


# ------------------------------------------------------------------------------- rendering
def _png(path):
    return plt.imread(path)


def test_render_equals_notebook_style_show_simulation_frame(results, tmp_path):
    """The renderer draws exactly what show_simulation_frame draws with hand-built observables."""
    cfg = base_config(results, tmp_path)
    cfg["frames"] = {"index": [12]}
    render.run(cfg, workers=1, verbose=False)
    out = _png(tmp_path / "frames" / "pos_f012.png")

    # notebook route: inject the averaged arrays into observables and call show_simulation_frame
    runs = _npz(results)
    pos = [d for c, d in runs if c["fields"][0]["ellipticity"] == 1.0]
    avg = {k: np.mean([d[k] for d in pos], axis=0) for k in pos[0]}
    geo = orb.HoneycombLatticeGeometry(Lx=9, Ly=4, a_nn=2.6834, pbc_x=False, pbc_y=True)
    H = orb.LinearFieldHamiltonianPeierls(geo, -0.0992, [], B0=0.0)
    vort = orb.observables.VorticityObservable(geo, hamiltonian=H)
    flux = orb.observables.VortFluxObservable(geo, hamiltonian=H)
    srco = orb.observables.VortSourceObservable(geo, hamiltonian=H)
    dens = orb.observables.SiteDensityObservable()
    curr = orb.observables.BondCurrentObservable(geo, hamiltonian=H)
    anim = orb.observables.LatticeFrameObservable(geo, hamiltonian=H)
    t = list(avg["lattice_frame__times"][::2])
    scale = geo.a_nn / geo.plaquette_area  # same rounding as the renderer's scale
    vort._times, vort._results = t, list(
        avg["lattice_frame__current_vorts"][::2] * scale
    )
    dens._times, dens._results = t, list(avg["lattice_frame__densities"][::2])
    curr._times, curr._results = t, list(avg["lattice_frame__currents"][::2])
    flux._times, flux._results = list(avg["vort_flux__times"]), list(avg["vort_flux"])
    srco._times, srco._results = t, list(avg["vort_source"][::2])
    for o in (vort, flux, srco):
        o.finalize()
    anim.density_obs, anim.current_obs, anim.current_vort_obs = dens, curr, vort
    anim.finalize()
    pc = orb.PlotConfig(**{k: v for k, v in cfg["plot"].items()})
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, _ = orb.show_simulation_frame(
            anim,
            frame=12,
            vort_source_obs=srco,
            vort_flow_obs=flux,
            config=pc,
            show=False,
        )
        plt.tight_layout()
        fig.savefig(tmp_path / "ref.png", dpi=40, bbox_inches="tight")
        plt.close(fig)
    ref = _png(tmp_path / "ref.png")
    # identical up to float rounding: a last-digit difference can move a value into the neighbouring
    # colour-map bin, i.e. a few pixels differ by a few 1/255 depending on the matplotlib version
    diff = np.abs(out - ref)
    assert out.shape == ref.shape
    assert diff.max() <= 4 / 255 + 1e-6 and np.mean(diff > 1e-6) < 1e-3


def test_bfield_raster_is_that_of_the_rendered_frame(results, tmp_path):
    from realspace_tb.orbitronics_2d.plot_utils import _create_scene, _update_scene

    cfg = base_config(results, tmp_path)
    lf, src, flow, pc = render.frame_objects(cfg, job=0)
    for f in (0, 15):
        fig, ax, ctx = _create_scene(lf, pc, src, flow, initial_frame=f)
        _update_scene(ctx, f)
        img = np.asarray(ctx["bfield_image"].get_array())
        _, _, bz, _ = _build_bfield_plane(
            lf.geometry,
            lf.values["currents"][f],
            z_height=pc.bfield_z_height,
            x_margin=pc.bfield_x_margin,
            y_margin=pc.bfield_y_margin,
            x_pixels=pc.bfield_x_pixels,
            y_pixels=pc.bfield_y_pixels,
            n_images=pc.bfield_n_images,
            block_size=pc.bfield_block_size,
        )
        assert np.allclose(img, bz) and ctx["bfield_frame"] == f
        _update_scene(ctx, 3)  # another frame: recomputed
        assert ctx["bfield_frame"] == 3
        plt.close(fig)


def test_tasks_split_skip_existing_and_parallel_identical(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["frames"] = {"t_min": 10.0, "t_max": 40.0, "every": 3}
    cfg["sweep"] = {"product": {"data.dataset": ["pos", "odd"]}}
    p = render.plan(cfg)
    n = len(p["items"])
    chunks = [render._task_items(p["items"], t, 3) for t in range(3)]
    assert sum(len(c) for c in chunks) == n
    assert [it for c in chunks for it in c] == p["items"]

    for t in range(3):  # three "array tasks", 2 workers each
        render.run(cfg, workers=2, task=t, n_tasks=3, verbose=False)
    files = [f for it in p["items"] for f in it.files]
    assert all(Path(f).exists() for f in files)
    again = render.run(cfg, workers=1, verbose=False)  # nothing left to do
    assert {s for _, s, _ in again} == {"exists"}

    serial = copy.deepcopy(cfg)
    serial["output_dir"] = str(tmp_path / "serial")
    render.run(serial, workers=1, verbose=False)
    for f in files:
        g = tmp_path / "serial" / "frames" / Path(f).name
        assert np.abs(_png(f) - _png(g)).max() < 1e-6
    manifest = json.loads((tmp_path / "frames" / "render_manifest.json").read_text())
    assert len(manifest["items"]) == n and len(manifest["jobs"]) == 2


def test_shared_scales(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["scales"] = {"shared": True}
    cfg["sweep"] = {"product": {"data.dataset": ["pos", "odd"]}}
    scales = [render.frame_objects(cfg, job=j)[3] for j in (0, 1)]
    assert scales[0].current_max == scales[1].current_max > 0
    assert scales[0].oam_vmax == scales[1].oam_vmax > 0
    cfg["plot"]["current_max"] = 1.0  # explicit values win
    assert render.frame_objects(cfg, job=1)[3].current_max == 1.0


def test_title_and_efield_arrow(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg["figure"].update(title="t = {time:.1f}", efield_arrow=True)
    lf, src, flow, pc = render.frame_objects(cfg, job=0)
    assert pc.frame_texts[12] == "t = 24.0"
    assert len(pc.electric_field_vectors) == len(lf.measurement_times)
    assert np.linalg.norm(pc.electric_field_vectors[15]) > 0


# ------------------------------------------------------------------------------- command line
def test_cli_list_render_and_slurm(results, tmp_path, capsys, monkeypatch):
    cfg = base_config(results, tmp_path / "figs")
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(cfg))
    cli(["render", str(path), "--list"])
    assert "2 frame(s) selected" in capsys.readouterr().out
    cli(["render", str(path), "--workers", "1"])
    assert (tmp_path / "figs" / "frames" / "pos_f012.png").exists()
    monkeypatch.chdir(tmp_path)
    cli(
        [
            "render-slurm",
            str(path),
            "--account",
            "acc",
            "--tasks",
            "5",
            "--cpus",
            "4",
            "--env",
            "env.sh",
        ]
    )
    script = (tmp_path / "render_frames.slurm").read_text()
    assert "#SBATCH --array=0-1" in script  # 2 items -> at most 2 tasks
    assert "--n-tasks 2" in script and "--cpus-per-task=4" in script


def test_render_example_loads_and_expands():
    example = (
        Path(render.__file__).parent / "examples" / "render" / "frames_light_pulse.toml"
    )
    cfg = render.load_render_config(example)
    jobs = render.expand_jobs(cfg)
    assert len(jobs) == 6
    assert {j["data"]["dataset"] for j in jobs} == {"arm_pos", "arm_neg", "zig_pos"}
    assert jobs[2]["plot"]["bfield_vmax"] == 7e-5 and jobs[3]["data"]["vort_flow"] == ""


def test_single_number_instead_of_list():
    grid = np.arange(0.0, 20.0, 2.0)
    assert render.select_frames(
        {"index": None, "times": 7}, grid
    ) == render.select_frames({"index": None, "times": [7.0]}, grid)
    assert render.select_frames({"index": -1, "times": None}, grid) == [9]


def test_zip_of_single_times_per_job(results, tmp_path):
    cfg = base_config(results, tmp_path)
    cfg.pop("frames")
    cfg["figure"]["filename"] = "{dataset}_t{time:07.1f}"
    cfg["sweep"] = {
        "zip": {
            "data.dataset": ["pos", "pos", "odd"],
            "frames.times": [16, 36.0, 30],
            "plot.bfield_vmax": [5e-5, 5e-6, 7e-5],
        }
    }
    p = render.plan(cfg)
    assert [(it.job, it.time) for it in p["items"]] == [(0, 16.0), (1, 36.0), (2, 30.0)]
    assert p["jobs"][1]["plot"]["bfield_vmax"] == 5e-6
