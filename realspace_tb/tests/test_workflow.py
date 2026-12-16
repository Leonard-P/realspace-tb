"""Tests for realspace_tb.workflow: configuration, sweeps, runs, results, command line."""
import json
from pathlib import Path

import numpy as np
import pytest

import realspace_tb as tb
import realspace_tb.orbitronics_2d as orb
from realspace_tb.workflow import ConfigError, expand, load_config, load_results, run_simulation
from realspace_tb.workflow.__main__ import main as cli

EXAMPLES = Path(__file__).resolve().parents[1] / "workflow" / "examples"


def small_config(tmp_path, **overrides):
    cfg = {
        "name": "t", "output_dir": str(tmp_path),
        "system": {"ribbon": "armchair", "width": 9, "B0": -0.05},          # atomic units throughout
        "method": {"n_k": 8},
        "time": {"dt": 0.5, "total_time": 40.0},
        "fields": [
            {"type": "pulse", "E0": 1e-4, "t_c": 20.0, "sigma": 5.0, "omega": 0.11},
            {"type": "ramped_dc", "E0": 1e-5, "T_ramp": 10.0, "direction": "transverse"},
        ],
        "observables": [{"name": "vorticity", "stride": 2}, {"name": "bond_current"}],
    }
    for k, v in overrides.items():
        cfg[k] = v
    return cfg


@pytest.mark.parametrize("example", sorted(EXAMPLES.glob("*.toml")))
def test_examples_load_and_expand(example):
    runs = expand(load_config(example))
    assert len(runs) >= 1
    assert len({r["_run_id"] for r in runs}) == len(runs)


def test_sweep_product_and_zip():
    runs = expand(load_config(EXAMPLES / "ribbons_pm_sweep.toml"))
    assert len(runs) == 8
    combos = {(r["system"]["ribbon"], r["system"]["width"], r["system"]["B0"], r["fields"][0]["E0"]) for r in runs}
    assert len(combos) == 8
    assert all((rb, w) in {("armchair", 17), ("zigzag", 10)} for rb, w, _, _ in combos)


@pytest.mark.parametrize("bad, match", [
    ({"system": {"widht": 17}}, "Unknown key"),
    ({"fields": [{"type": "pulse", "E0": 1, "t_c": 1, "sigma": 1, "omega": 1, "sigam": 2}]}, "unknown key"),
    ({"fields": [{"type": "laser"}]}, "unknown type"),
    ({"sweep": {"zip": {"system.B0": [1, 2], "system.width": [3]}}}, "same length"),
    ({"sweep": {"product": {"system.nonsense": [1]}}}, "not a valid key"),
    ({"observables": [{"name": "vortcity"}]}, "unknown observable"),
    ({"units": "scale"}, "atomic units"),
    ({"method": {"gpu": "False"}}, "true/false without quotes"),
    ({"time": {"dt": "0.1", "total_time": 4.0}}, "time.dt must be float"),
    ({"method": {"k_shift": 1.0}}, "k_shift"),
    ({"fields": {"type": "pulse", "E0": 1e-5, "t_c": 1.0, "sigma": 1.0, "omega": 0.1}}, "double brackets"),
])
def test_invalid_configs_are_rejected(tmp_path, bad, match):
    cfg = small_config(tmp_path)
    cfg.update(bad)
    with pytest.raises(ConfigError, match=match):
        expand(load_config(cfg))          # everything is checked before anything runs


def test_workflow_equals_manual_construction(tmp_path):
    """Superimposed fields in k-space, inputs in atomic units: identical to building everything by hand."""
    out = run_simulation(expand(load_config(small_config(tmp_path)))[0])
    data = np.load(out / "observables.npz")

    geo = orb.HoneycombLatticeGeometry(Lx=9, Ly=2, a_nn=2.6834, pbc_y=True)
    fields = [orb.LightPulseComponent(E0=1e-4, t_c=20.0, sigma=5.0, omega=0.11,
                                      phase_shift=0.0, direction=np.array([0.0, 1.0])),
              orb.RampedConstantFieldAmplitude(E0=1e-5, T_ramp=10.0, direction=np.array([1.0, 0.0]))]
    H = tb.BlochHamiltonian(orb.LinearFieldHamiltonianPeierls(geo, -0.0992, fields, B0=-0.05,
                                                              gauge_origin="center"), tb.KMesh(8))
    rho = H.thermal_state_density_matrix()
    v = orb.observables.VorticityObservable(geo, window=tb.MeasurementWindow(stride=2), hamiltonian=H)
    eq = tb.evaluate_observable(v, rho, H, 0.0)
    tb.BlochRK4NeumannSolver().evolve(rho, H, 0.5, 40.25, observables=[v], progress=False)
    assert np.allclose(data["vorticity"], v.values, atol=1e-14)
    assert np.allclose(data["vorticity_equilibrium"], eq, atol=1e-14)
    assert len(data["vorticity__times"]) == 40 and len(data["bond_current__times"]) == 80


def test_realspace_flake_with_composite_observable(tmp_path):
    cfg = small_config(tmp_path, observables=[{"name": "lattice_frame", "stride": 4}])
    cfg["system"] = {"Lx": 8, "Ly": 4, "pbc_x": False, "pbc_y": False, "B0": -0.05}
    cfg["method"] = {"mode": "realspace"}
    cfg["fields"] = [{"type": "pulse", "E0": 1e-4, "t_c": 20.0, "sigma": 5.0, "omega": 0.11, "direction": "x"}]
    out = run_simulation(expand(load_config(cfg))[0])
    data = np.load(out / "observables.npz")
    assert {"lattice_frame__densities", "lattice_frame__currents", "lattice_frame__current_vorts",
            "lattice_frame_equilibrium__densities"} <= set(data.files)


def test_skip_existing_and_load_results(tmp_path):
    runs = expand(load_config(small_config(tmp_path, sweep={"product": {"system.B0": [0.0, -0.05]}})))
    dirs = [run_simulation(r) for r in runs]
    stamp = (dirs[0] / "observables.npz").stat().st_mtime_ns
    run_simulation(runs[0])                                       # skipped: same config, results exist
    assert (dirs[0] / "observables.npz").stat().st_mtime_ns == stamp
    res = load_results(Path(tmp_path) / "t")
    assert [r["config"]["system"]["B0"] for r in res] == [0.0, -0.05]
    assert res[1]["metadata"]["swept"] == {"system.B0": -0.05}


def test_command_line(tmp_path, capsys):
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps(small_config(tmp_path, sweep={"system.B0": [0.0, -0.05, 0.05]})))
    cli(["count", str(cfg_path)])
    assert capsys.readouterr().out.strip() == "3"
    cli(["run", str(cfg_path), "--index", "1"])
    cli(["list", str(cfg_path)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split()[2] for ln in lines[-3:]] == ["todo", "done", "todo"]
    script = tmp_path / "job.slurm"
    cli(["slurm", str(cfg_path), "--account", "hpc-prf-metdyn", "--cpus", "8", "--max-parallel", "2",
         "--env", str(tmp_path / "cluster_env.sh"), "--log-dir", str(tmp_path / "logs"), "--script", str(script)])
    text = script.read_text()
    assert "#SBATCH --array=0-2%2" in text and "#SBATCH -A hpc-prf-metdyn" in text
    assert 'srun --cpus-per-task="$SLURM_CPUS_PER_TASK" "$PYTHON" -m realspace_tb.workflow run' in text


def test_estimate_counts_and_sizes(tmp_path, capsys):
    """The estimate predicts exactly the number and size of the stored measurements."""
    from realspace_tb.workflow.estimate import estimate
    cfg = small_config(tmp_path)
    cfg["observables"] = [{"name": "vorticity", "stride": 3, "start": 10.0}, {"name": "vort_flux", "stride": 2}]
    cfg["method"]["n_workers"] = 2
    cfg["system"]["cells"] = 2          # plaquette-pair fluxes need a long enough cell
    run = expand(load_config(cfg))[0]
    est = estimate(dict(run))
    out = run_simulation(expand(load_config(cfg))[0])
    data = np.load(out / "observables.npz")
    for name in ("vorticity", "vort_flux"):
        assert est["observables"][name]["measurements"] == len(data[name + "__times"])
        assert est["observables"][name]["bytes_per_measurement"] == data[name][0].nbytes
    assert est["recommended_mem_GB"] >= 1 and est["time_loop_s"] > 0
    cli(["estimate", str(tmp_path / "c.json") if False else _write(tmp_path, cfg), "--cpus", "2"])
    assert "for all runs: --mem=" in capsys.readouterr().out


def _write(tmp_path, cfg):
    p = tmp_path / "e.json"
    p.write_text(json.dumps(cfg))
    return str(p)


def test_quoted_inf_is_accepted(tmp_path):
    runs = expand(load_config(small_config(tmp_path, sweep={"state.beta": ["inf", 2000.0]})))
    assert runs[0]["state"]["beta"] == float("inf") and runs[1]["state"]["beta"] == 2000.0


def test_every_observable_in_parallel_workers(tmp_path):
    """Every registered observable must work inside worker processes and agree with a serial run."""
    from realspace_tb.workflow import observable_registry
    names = sorted(observable_registry())
    results = {}
    for n_workers in (1, 2):
        cfg = small_config(tmp_path, name=f"all_{n_workers}",
                           observables=[{"name": n, "stride": 5} for n in names])
        cfg["method"]["n_workers"] = n_workers
        cfg["system"]["cells"] = 2      # plaquette-pair fluxes need a long enough cell
        cfg["time"]["total_time"] = 10.0
        out = run_simulation(expand(load_config(cfg))[0])
        with np.load(out / "observables.npz") as d:
            results[n_workers] = {k: d[k] for k in d.files}
    assert set(results[1]) == set(results[2])
    for key in results[1]:
        assert np.allclose(results[1][key], results[2][key], atol=1e-12), key


def test_convergence_report(tmp_path, capsys):
    from realspace_tb.workflow.analysis import check_mesh_identity, convergence_report
    cfg = small_config(tmp_path, name="conv", observables=[{"name": "vorticity", "stride": 4}],
                       sweep={"product": {"method.n_k": [4, 8, 16], "method.k_shift": [0.0, 0.5]}})
    cfg["method"]["n_workers"] = 1
    for r in expand(load_config(cfg)):
        run_simulation(r)
    rep = convergence_report(tmp_path / "conv", ["vorticity"], verbose=False)["vorticity"]
    assert rep["n_k"] == [4, 8, 16] and rep["shifts"] == [2, 2, 2]
    assert rep["spread"][2] < rep["spread"][0]
    ident = check_mesh_identity(tmp_path / "conv", "vorticity")
    assert ident and all(d < 1e-12 for _, _, d in ident)          # mean of 2 shifts at N == run at 2N
    cli(["convergence", str(tmp_path / "conv"), "--observables", "vorticity"])
    assert "spread ~ n_k^" in capsys.readouterr().out


def test_slurm_cpus_auto_groups_runs(tmp_path, capsys):
    from realspace_tb.workflow.__main__ import _ranges
    assert _ranges([0, 1, 2, 3, 8, 9, 11]) == "0-3,8-9,11"
    cfg_path = tmp_path / "c.json"
    cfg_path.write_text(json.dumps(small_config(tmp_path, sweep={"product": {"method.n_k": [8, 64, 256],
                                                                              "method.k_shift": [0.0, 0.5]}})))
    cli(["slurm", str(cfg_path), "--account", "hpc-prf-metdyn", "--cpus", "auto", "--k-per-worker", "32",
         "--max-cpus", "4", "--env", str(tmp_path / "env.sh"), "--log-dir", str(tmp_path / "logs"),
         "--script", str(tmp_path / "j.slurm")])
    out = capsys.readouterr().out
    assert "--array=0-1 --cpus-per-task=1" in out
    assert "--array=2-3 --cpus-per-task=2" in out
    assert "--array=4-5 --cpus-per-task=4" in out          # 256/32 = 8, capped at 4


def test_observable_interval_follows_dt(tmp_path):
    cfg = small_config(tmp_path, observables=[{"name": "vorticity", "interval": 2.0},
                                              {"name": "vort_flux", "stride": 4}],
                       sweep={"time.dt": [0.5, 0.25, 0.125]})
    runs = expand(load_config(cfg))
    assert [r["observables"][0]["stride"] for r in runs] == [4, 8, 16]      # same times for every dt
    assert [r["observables"][1]["stride"] for r in runs] == [4, 4, 4]       # stride stays in steps
    bad = small_config(tmp_path, observables=[{"name": "vorticity", "interval": 0.3}])
    with pytest.raises(ConfigError, match="whole multiple"):
        expand(load_config(bad))
    both = small_config(tmp_path, observables=[{"name": "vorticity", "interval": 1.0, "stride": 2}])
    with pytest.raises(ConfigError, match="not both"):
        expand(load_config(both))


def test_plaquette_flux_needs_long_enough_cell(tmp_path):
    """A plaquette pair sharing two bonds would lose flux; the workflow refuses such cells."""
    from realspace_tb.workflow import build
    for ribbon, width in (("armchair", 9), ("zigzag", 5)):
        short = expand(load_config(small_config(tmp_path, system={"ribbon": ribbon, "width": width, "cells": 1},
                                                observables=[{"name": "vort_flux", "stride": 5}])))[0]
        geo = build.build_geometry(short)
        assert build.plaquette_pairs_sharing_several_bonds(geo)
        with pytest.raises(ConfigError, match="cells = 2"):
            run_simulation(short)
        long_ = expand(load_config(small_config(tmp_path, system={"ribbon": ribbon, "width": width, "cells": 2},
                                                observables=[{"name": "vort_flux", "stride": 5}])))[0]
        assert not build.plaquette_pairs_sharing_several_bonds(build.build_geometry(long_))


# --------------------------------------------------------------- time-dependent magnetic field
def _with_mf(tmp_path, mf, **system):
    cfg = small_config(tmp_path, magnetic_field=mf)
    cfg["system"] = {"ribbon": "armchair", "width": 9, **system}
    return cfg


def test_magnetic_field_section_builds_the_profile(tmp_path):
    import realspace_tb.orbitronics_2d as orb
    from realspace_tb.workflow import build
    run = expand(load_config(_with_mf(tmp_path, {"type": "ramped", "B_initial": 0.0, "B_final": 0.04,
                                                 "T_ramp": 20.0})))[0]
    assert run["magnetic_field"]["t_start"] == 0.0                     # default filled in
    Bf = build.build_magnetic_field(run)
    assert isinstance(Bf, orb.RampedMagneticField) and Bf.at_time(50.0) == pytest.approx(0.04)
    geo = build.build_geometry(run)
    H_real, H = build.build_hamiltonian(run, geo, build.build_fields(run))
    assert H_real.magnetic_field is Bf or isinstance(H_real.magnetic_field, orb.RampedMagneticField)
    osc = expand(load_config(_with_mf(tmp_path, {"type": "oscillating", "B_ac": 0.01, "omega": 0.05})))[0]
    assert isinstance(build.build_magnetic_field(osc), orb.OscillatingMagneticField)


def test_constant_section_equals_system_B0(tmp_path):
    a = small_config(tmp_path, name="a")
    b = _with_mf(tmp_path, {"type": "constant", "B0": -0.05})
    b["name"] = "b"
    out_a, out_b = run_simulation(expand(load_config(a))[0]), run_simulation(expand(load_config(b))[0])
    with np.load(out_a / "observables.npz") as da, np.load(out_b / "observables.npz") as db:
        for key in da.files:
            assert np.allclose(da[key], db[key], atol=1e-14), key


def test_ramped_B_runs_and_changes_the_result(tmp_path):
    base = _with_mf(tmp_path, {"type": "ramped", "B_initial": 0.0, "B_final": 0.04, "T_ramp": 20.0})
    base["name"] = "ramp"
    base["sweep"] = {"magnetic_field.B_final": [0.0, 0.04]}            # sweepable like any key
    runs = expand(load_config(base))
    assert [r["magnetic_field"]["B_final"] for r in runs] == [0.0, 0.04]
    assert len({r["_run_id"] for r in runs}) == 2
    vals = []
    for r in runs:
        with np.load(run_simulation(r) / "observables.npz") as d:
            vals.append(d["vorticity"][-1])
    assert np.abs(vals[0] - vals[1]).max() > 1e-6


def test_hash_unchanged_without_magnetic_field(tmp_path):
    from realspace_tb.workflow.config import config_hash
    run = expand(load_config(small_config(tmp_path)))[0]
    legacy = {k: v for k, v in run.items() if k != "magnetic_field"}  # config.json written before
    assert config_hash(run) == config_hash(legacy)


@pytest.mark.parametrize("mf, system, message", [
    ({"type": "ramped", "B_initial": 0.0, "B_final": 0.04, "T_ramp": 20.0}, {"B0": 0.01}, "not both"),
    ({"type": "spiral", "B0": 0.1}, {}, "unknown type"),
    ({"type": "ramped", "B_initial": 0.0, "B_final": 0.04}, {}, "missing"),
    ({"type": "ramped", "B_initial": 0.0, "B_final": 0.04, "T_ramp": 0.0}, {}, "T_ramp"),
    ({"type": "oscillating", "B_ac": 0.01, "omega": 0.05, "tau": 3.0}, {}, "unknown key"),
    ({"type": "constant", "B0": "0.1"}, {}, "must be float"),
])
def test_magnetic_field_validation(tmp_path, mf, system, message):
    with pytest.raises(ConfigError, match=message):
        expand(load_config(_with_mf(tmp_path, mf, **system)))


def test_magnetic_field_section_must_be_single_table(tmp_path):
    with pytest.raises(ConfigError, match="single table"):
        load_config(small_config(tmp_path, magnetic_field=[{"type": "constant", "B0": 0.1}]))
