# `realspace_tb.workflow`: configuration-driven simulations and sweeps

A simulation is described by a configuration (TOML or JSON file, or a Python dict). A
configuration can contain a sweep; every combination of the swept values is one run. The same
configuration drives local runs, notebooks and Slurm job arrays.

```bash
python -m realspace_tb.workflow list  sweep.toml          # runs, swept values, done/todo
python -m realspace_tb.workflow run   sweep.toml --index 3 # one run (Slurm: index from the array task)
python -m realspace_tb.workflow run   sweep.toml --all     # all runs, one after the other
python -m realspace_tb.workflow estimate sweep.toml --cpus 16   # memory and time per run
python -m realspace_tb.workflow slurm sweep.toml --account hpc-prf-metdyn --cpus 16 --mem auto --time auto --submit
```

```python
from realspace_tb.workflow import load_config, expand, run_simulation, load_results
runs = expand(load_config("sweep.toml"))
run_simulation(runs[0])
results = load_results("/scratch/.../results/<name>")   # list of {config, metadata, data, path}
```

## Configuration reference

Units: every number is in Hartree atomic units, as everywhere in the package (energies and
frequencies in Hartree, fields in E_h/(e a_0), times in hbar/E_h = 0.0242 fs, lengths in bohr,
`beta` in 1/E_h, `B0` as in `LinearFieldHamiltonianPeierls`). Nothing is converted.
Handy values: 2.7 eV = 0.0992 Ha, 3.0 eV = 0.1101 Ha, 1 fs = 41.34 a.u. of time,
5.1 MV/m = 9.92e-6 a.u. of field. Unknown keys are errors (typos are caught).

| Section | Key | Default | Meaning |
|---|---|---|---|
| top | `name`, `output_dir` | `"run"`, `"results"` | results go to `output_dir/name/<run_id>/` |
| `[system]` | `ribbon`, `width` | – | `"armchair"` (open x, periodic y; width = dimer lines) or `"zigzag"` (periodic x, open y; width = rows) |
| | `cells` | 1 | periodic cells in the supercell (armchair: 2 rows each, zigzag: 4 columns each) |
| | `periodic` | true | false: open ends, i.e. a finite flake (real space) |
| | `Lx`, `Ly`, `pbc_x`, `pbc_y` | – | explicit geometry instead of `ribbon`/`width` |
| | `t_hop`, `B0`, `a_nn` | -0.0992, 0, 2.6834 | hopping (Ha), magnetic field (a.u.), bond length (bohr) |
| | `gauge_origin` | `"center"` | `"center"`, `"zero"` or `[x0, y0]` |
| | `gauge` | `"velocity"` | `"velocity"` (Peierls; any fields, B) or `"length"` (one field, no B) |
| `[method]` | `mode` | `"kspace"` | `"kspace"` (Bloch, infinite ribbon) or `"realspace"` |
| | `n_k`, `k_shift` | 320, 0 | k-points, mesh shift (threaded flux) |
| | `n_workers` | `"auto"` | processes for the k-chunks; auto = `$SLURM_CPUS_PER_TASK` |
| | `precision`, `gpu` | `"double"`, false | backend |
| `[state]` | `fermi_level`, `beta`, `tol` | 0, inf, None | initial grand-canonical state |
| `[time]` | `dt`, `total_time`, `tau` | 0.1, required, inf | time step, length, relaxation time (hbar/E_h) |
| `[[fields]]` | `type` + parameters | – | any number; superimposed (see below) |
| `[[observables]]` | `name`, `stride`, `start`, `end` | –, 1, 0, inf | what to measure and when |
| `[output]` | `save_equilibrium`, `save_final_state`, `skip_existing` | true, false, true | |

Field types (`direction`: `"periodic"`, `"transverse"`, `"x"`, `"y"` or `[dx, dy]`):

| `type` | parameters (defaults) |
|---|---|
| `pulse` | `E0, t_c, sigma, omega, cep (0), direction ("periodic")` |
| `elliptical_pulse` | `E0, t_c, sigma, omega, cep (0), ellipticity (1), vartheta (0), varphi (0)` |
| `ramped_ac` | `E0, omega, T_ramp, direction ("periodic")` |
| `ramped_dc` | `E0, T_ramp, direction ("periodic")` |
| `delta_kick` | `E0 (field x time), direction ("periodic")` |

Observables: `bond_current`, `bond_current_flux`, `bond_current_force`, `lattice_frame`,
`site_density`, `vector_bond_current`, `vector_vort_flux`, `vector_vort_flux_mod`, `vort_flux`,
`vort_flux_mod`, `vort_pol`, `vort_pol_restricted`, `vort_source`, `vort_source_pol`,
`vort_source_pol_restricted`, `vorticity` (every `...Observable` class, found automatically).

## Sweeps

```toml
[sweep.product]                       # every combination
"system.B0" = [-0.0496, 0.0, 0.0496]
"fields.0.E0" = [9.92e-6, -9.92e-6]

[sweep.zip]                           # vary together (same length)
"system.ribbon" = ["armchair", "zigzag"]
"system.width" = [17, 10]
```

Paths address any key; list entries by index (`fields.1.t_c`). Runs = product x zip
(here 3 x 2 x 2 = 12). Each run gets a `run_id` = index + hash of its physical configuration.

## Output of each run

`config.json` (complete configuration of the run), `observables.npz` (for each observable
`<name>` and `<name>__times`, `<name>_equilibrium`; composite ones as `<name>__<key>`),
`metadata.json` (wall time, steps, residual integral of E, versions, git commit, Slurm ids),
optional `final_state.npy`. A run whose results exist for the same configuration is skipped,
so a sweep can be resubmitted after failures; `slurm --submit` only submits unfinished runs.

## Extending

New field type: add its parameter units to `config.FIELD_TYPES` and a builder with
`build.register_field("name", lambda run, f: [MyFieldAmplitude(...)])`. New observables in
`orbitronics_2d/observables.py` are available by their snake_case name automatically.

## Estimating memory and time

`estimate CONFIG --cpus N` builds every run, evaluates each observable once (exact size of one
measurement), counts the measurements, and benchmarks a few RK4 steps on one worker's share of
the k-points. It prints per run the state size, the stored measurement series, the total memory
of all processes (main + forkserver + N workers, each with its own copy of the series) and the
expected time loop, with recommended `--mem` / `-t` (30 % margin; time + 2 min for start-up).
`--details` lists the memory per observable. In tests the memory estimate was 20-40 % above the
measured peak. Timing depends on the machine: run `estimate` on a compute node
(`srun -A ... -p normal -c N -t 00:30:00 --pty bash`) for numbers that match the jobs.
`slurm ... --mem auto --time auto` uses the largest estimate of the sweep.

## Different core counts per run

`slurm ... --cpus auto --k-per-worker 32 --max-cpus 32` gives every run
ceil(n_k / 32) cores (between `--min-cpus` and `--max-cpus`). Runs with identical resources
are submitted together; the command writes one script and prints (or with `--submit` runs) one
`sbatch --array=... --cpus-per-task=... --mem=... --time=...` per group (command-line options
override the `#SBATCH` lines). Combine with `--mem auto` / `--time auto`: memory grows with the
number of workers (~150-200 MB per process).

## Measurement interval in time instead of steps

`[[observables]] interval = 1.0` measures every 1.0 a.u. of time (stride = interval / dt, which must
be a whole number). Use it when `time.dt` is swept (time-step convergence): the measurement times
then coincide across runs. `stride` and `interval` are alternatives; give one of them.

## Time-dependent magnetic field

`system.B0` is a constant field. For a field that changes in time, add a `[magnetic_field]` table
(and leave `system.B0` at 0):

| type | parameters (atomic units) | B(t) |
|---|---|---|
| `constant` | `B0` | B0 |
| `ramped` | `B_initial`, `B_final`, `T_ramp`, `t_start` (0) | sin^2 switch from B_initial to B_final over [t_start, t_start + T_ramp] |
| `oscillating` | `B_ac`, `omega`, `B_dc` (0), `T_ramp` (0), `phase` (0) | B_dc + B_ac g(t) sin(omega t + phase), g: sin^2 switch-on |

Every key can be swept, e.g. `"magnetic_field.B_final" = [4.25e-5, -4.25e-5]`. The initial thermal
state uses B(0). A changing B induces the electric field E = -dB/dt (x - x0) e_y (armchair; zigzag:
x <-> y), which vanishes at the gauge origin, so `gauge_origin` is a physical choice here; keep
`"center"`. See `examples/magnetic_ramp.toml`. Other profiles: `orb.CustomMagneticField` in Python.

## Rendering frames in parallel (`render`, `render-slurm`)

`orbitronics_2d.show_simulation_frame` draws one time step (densities, bond currents, vorticity,
vorticity flow and sources, induced B field). The `render` command does this for many frames and
many plot settings at once, from the stored results, in parallel, and writes one file per frame
(PDF, SVG, PNG, ...). Everything is set in a render configuration; see
`examples/render/frames_light_pulse.toml`.

```bash
python -m realspace_tb.workflow render frames.toml --list                # jobs, frames, file names
python -m realspace_tb.workflow render frames.toml --workers 8           # locally, 8 processes
python -m realspace_tb.workflow render-slurm frames.toml --account hpc-prf-metdyn \
       --tasks 8 --cpus 16 --mem 32G --time 04:00:00 --env cluster_env.sh --submit
```

* **Datasets** (`[datasets.<label>]`): a results folder and how its runs are combined. Each term is
  the mean over the runs that match `select` (normally all k_shifts of one parameter set) times
  `weight`; terms are added. So `weight = 0.5` / `-0.5` for ellipticity +1 / -1 gives the
  helicity-odd part. A term that would average over runs differing in anything but `method.k_shift`
  is refused. `scale` multiplies an array (number or expression in `a_nn`, `plaquette_area`, `pi`),
  `subtract_equilibrium` subtracts the stored equilibrium value.
* **Roles** (`[data]`): which stored arrays are drawn: `densities`, `currents`, `current_vorts`
  (default: the `lattice_frame` arrays; `site_density`, `bond_current`, `vorticity` are used if there
  is no `lattice_frame`), `vort_flow` (e.g. `vort_flux`), `vort_source`. `""` switches an overlay off.
* **Frames** (`[frames]`): `index = [...]`, `times = [...]` (nearest), or `t_min`, `t_max`, `every`.
  Frames live on the *common time grid* of the used arrays: lattice_frame every 5 steps and vort_flux
  every 10 steps give a frame every 10 steps (the `[::2]` of the notebooks, done automatically).
* **Plot settings** (`[plot]`): any `PlotConfig` field, checked for name and type; `"auto"` = `None`.
  `frame_texts` / `electric_field_vectors` are per-frame and come from `figure.title` (a format string
  with `time`, `time_fs`, `frame`, ...) and `figure.efield_arrow` (E(t) of the run's `[[fields]]`).
* **Sweep** (`[sweep.product]`, `[sweep.zip]`): any `data.*`, `plot.*`, `figure.*`, `frames.*` entry.
  Every combination is a job; every job renders all its frames. Swept values are available in
  `figure.filename`.
* **Scales.** Unset `current_max`, `oam_vmax`, `vorticity_flow_max`, `vorticity_source_max` are taken
  from the whole time series of the job, as `show_simulation_frame` does, so all frames of a job share
  them. `[scales] shared = true` makes them common to all jobs (e.g. +1 and -1 on one scale). The
  B-field colour limits must be given (`bfield_vmin`, `bfield_vmax`) for a consistent series.
* **Parallelism.** The items (job x frame) are split into contiguous chunks, one per Slurm array task;
  each task runs `--workers` processes (default `$SLURM_CPUS_PER_TASK`). Every worker starts clean
  (`forkserver` on Linux) and loads the datasets it needs once. Existing files are skipped, so a timed-out
  array is simply submitted again; `--overwrite` redoes them. `render_manifest.json` in the output
  folder lists every file with its job settings and the runs used.
* **Cost.** The B-field raster dominates: 1000 x 1000 pixels with `bfield_n_images = 4` took about
  2 min per frame for the 33 x 4 armchair cell on one core (300 x 300: about 11 s). Memory: about
  0.3 GB per worker plus the loaded arrays.
* **In a notebook:** `render.preview(cfg, job=0, time_=788.0)` draws one frame exactly as the renderer
  does; `lf, src, flow, pc = render.frame_objects(cfg, job=0)` gives the objects for
  `orb.show_simulation_frame(lf, frame=..., vort_source_obs=src, vort_flow_obs=flow, config=pc)`.
