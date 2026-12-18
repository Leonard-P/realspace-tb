# realspace-tb

Real-space tight-binding simulations with time-dependent density-matrix evolution, primarily for
orbital (loop-current) dynamics in graphene and graphene nanoribbons.

`realspace_tb` integrates the von Neumann equation (optionally with relaxation) for the density
matrix of a tight-binding lattice driven by homogeneous electric and magnetic fields, and measures
observables along the way. It provides

* a **real-space** solver for finite systems (flakes) and supercells, and a **k-space (Bloch)**
  solver for systems periodic along one axis (infinite nanoribbons), with the same Hamiltonians and
  observables;
* **orbitronics observables** built on the current vorticity: plaquette vorticity, the
  vorticity flux between plaquettes (orbital-circulation current), vorticity sources, vortex
  polarization, bond currents and their fluxes and forces, and the induced magnetic field
  (Biot-Savart);
* a **configuration-driven workflow**: TOML files, parameter sweeps, Slurm job arrays, memory and
  time estimates, convergence reports;
* **figures**: single frames and animations of densities, currents, vortices, vorticity flow and
  the induced B field, also rendered in parallel from stored results.

**Documentation:** [API reference (pdoc)](https://leonard-p.github.io/realspace-tb/) ·
[k-space method](realspace_tb/K_SPACE.md) · [workflow and rendering](realspace_tb/workflow/README.md)

## Installation

Python ≥ 3.11.

```bash
pip install realspace-tb                 # release from PyPI
pip install "realspace-tb[gpu]"          # optional CuPy backend
```

From a clone (latest version, including the workflow):

```bash
git clone https://github.com/Leonard-P/realspace-tb.git
cd realspace-tb
pip install -e .
```

Run the tests with `MPLBACKEND=Agg python -m pytest realspace_tb/tests -q`.

## Units

Everything is in **Hartree atomic units** (e = ħ = m_e = 4πε₀ = 1): energies and frequencies in
Hartree, times in ħ/E_h = 0.0242 fs, lengths in bohr, fields in E_h/(e a₀), currents in
e E_h/ħ = 6.62 mA, `beta` in 1/E_h. Nothing is converted on input. Useful values:

| quantity | value |
|---|---|
| graphene hopping 2.7 eV | `t_hop = -0.0992` |
| C–C bond length 1.42 Å | `a_nn = 2.6834` |
| photon energy 1.55 eV / 3.0 eV | `omega = 0.0570` / `0.1101` |
| 1 fs | 41.34 |
| field 5.14 MV/m | 1e-5 |
| room temperature (300 K) | `beta = 1053` |
| magnetic field 1 T | 4.25e-6 |

`realspace_tb.orbitronics_2d.units` converts back to SI where needed (`current_unit_amperes()`);
the Biot-Savart helpers take bond currents in atomic units and return Tesla.

## Quick start: a finite flake in real space

```python
import numpy as np
import realspace_tb as tb
from realspace_tb import orbitronics_2d as orb
from realspace_tb.orbitronics_2d import observables as obs

geom = orb.HoneycombLatticeGeometry(Lx=12, Ly=6, a_nn=2.6834)            # open in x and y
field = orb.RampedACFieldAmplitude(E0=1e-4, omega=0.1101, T_ramp=200.0,
                                   direction=np.array([1.0, 0.0]))       # 3.0 eV along x
H = orb.LinearFieldHamiltonianPeierls(geom, t_hop=-0.0992, field_amplitudes=[field],
                                      B0=0.0, gauge_origin="center")
rho = H.thermal_state_density_matrix(fermi_level=0.0, beta=1053.0)       # 300 K

window = tb.MeasurementWindow(start_time=0.0, stride=10)
frames = obs.LatticeFrameObservable(geom, hamiltonian=H, window=window)  # densities, currents, vorticity
flux = obs.VortFluxObservable(geom, hamiltonian=H, window=window)        # vorticity flux P -> Q

tb.RK4NeumannSolver().evolve(rho, H, dt=0.1, total_time=40.0, observables=[frames, flux])

fig, ax = orb.show_simulation_frame(frames, frame=-1, vort_flow_obs=flux, config=orb.PlotConfig())
orb.save_simulation_animation(frames, "flake.gif", fps=15)
```

`evolve` changes `rho` in place. Results are in `obs.values` and `obs.measurement_times`.

## Quick start: an infinite nanoribbon in k-space

A ribbon periodic along one axis is simulated as one unit cell and a mesh of Bloch phases
(`N_k` small problems instead of one ring of `N_k` cells):

```python
cell = orb.HoneycombLatticeGeometry(Lx=17, Ly=4, a_nn=2.6834, pbc_x=False, pbc_y=True)  # armchair
pulse = list(orb.EllipticalPulseFactory.create(
    E0=1e-4, t_c=60.0, sigma=15.0, omega=0.1101, phase_shift=0.0,
    varepsilon=0.0, vartheta=0.0, varphi=np.pi / 2))                    # linear, along the ribbon
H = tb.BlochHamiltonian(
    orb.LinearFieldHamiltonianPeierls(cell, -0.0992, pulse, gauge_origin="center"),
    tb.KMesh(64, shift=0.0))
rho = H.thermal_state_density_matrix(fermi_level=0.0, beta=1053.0)
vort = obs.VorticityObservable(cell, hamiltonian=H, window=tb.MeasurementWindow(stride=5))
tb.BlochRK4NeumannSolver().evolve(rho, H, dt=0.1, total_time=20.0, observables=[vort], n_workers=4)
```

Observables are averaged over k and have the same shapes as in real space. Convergence in `n_k`
is checked by repeating a run with shifted meshes (`KMesh(n_k, shift=s)`): the spread over the
shifts estimates the error, and their mean equals a finer mesh. See
[K_SPACE.md](realspace_tb/K_SPACE.md).

## Quick start: configuration files, sweeps and Slurm

The same simulation as a configuration file:

```toml
name = "armchair_pulse"
output_dir = "results"

[system]
ribbon = "armchair"          # open x, periodic y
width = 17
cells = 2                    # needed for plaquette-pair observables (vort_flux)

[method]
mode = "kspace"
n_k = 1000

[state]
beta = 1053.0

[time]
dt = 0.1
total_time = 1800.0

[[fields]]
type = "elliptical_pulse"
E0 = 1e-5
t_c = 1260.0
sigma = 252.0
omega = 0.1101
varphi = 1.5707963267948966

[[observables]]
name = "lattice_frame"
stride = 10
[[observables]]
name = "vort_flux"
stride = 20

[sweep.product]
"fields.0.ellipticity" = [1.0, -1.0]
"method.k_shift" = [0.0, 0.25, 0.5, 0.75]
```

```bash
python -m realspace_tb.workflow list     armchair_pulse.toml       # runs and their status
python -m realspace_tb.workflow estimate armchair_pulse.toml --cpus 16
python -m realspace_tb.workflow run      armchair_pulse.toml --all
python -m realspace_tb.workflow slurm    armchair_pulse.toml --account <project> \
       --cpus auto --mem auto --time auto --env cluster_env.sh --submit
python -m realspace_tb.workflow convergence <results folder>       # spread over k_shift vs n_k
```

Every run writes `config.json`, `observables.npz` and `metadata.json` to
`output_dir/name/<run_id>/`. Field types: `pulse`, `elliptical_pulse`, `ramped_ac`, `ramped_dc`,
`delta_kick`; a time-dependent magnetic field is set in `[magnetic_field]` (`constant`, `ramped`,
`oscillating`). The full reference is in [workflow/README.md](realspace_tb/workflow/README.md).

### Figures from stored results, in parallel

```bash
python -m realspace_tb.workflow render frames.toml --list
python -m realspace_tb.workflow render-slurm frames.toml --account <project> \
       --tasks 4 --cpus 16 --mem 16G --time 01:00:00 --env cluster_env.sh --submit
```

A render configuration names the datasets (results folders and how runs are combined: mean over
k-shifts, helicity parts, ...), the frames (by time or index), any `PlotConfig` setting and a
sweep over them; one PDF/SVG/PNG per frame and setting is written. Arrays measured with different
strides are aligned automatically. Example:
[`workflow/examples/render/frames_light_pulse.toml`](realspace_tb/workflow/examples/render/frames_light_pulse.toml).

## Architecture

```
realspace_tb
  backend                -- NumPy/CuPy switch and precision (set before constructing anything)
  Hamiltonian            -- abstract base class: sparse H(t), dH/dt, ground/thermal states
  Observable             -- abstract base class: measure from rho(t); MeasurementWindow
  RK4NeumannSolver       -- RK4 for the von Neumann equation (+ optional relaxation, tau)
  BlochHamiltonian, KMesh, RingHamiltonian
                         -- k-space (Bloch) form of any Hamiltonian periodic along one axis
  BlochRK4NeumannSolver  -- RK4 for all k at once, k-chunks on several processes
  evaluate_observable    -- k-averaged observable without time evolution
  fermi_occupation       -- occupation rule shared by all initial states

realspace_tb.orbitronics_2d
  HoneycombLatticeGeometry, Lattice2DGeometry  -- lattices with open/periodic boundaries, plaquettes
  LinearFieldHamiltonianPeierls                -- velocity gauge (Peierls phases): E fields and B
  LinearFieldHamiltonian                       -- length gauge (one field, no B)
  RampedACFieldAmplitude, RampedConstantFieldAmplitude, DeltaKickFieldAmplitude,
  LightPulseComponent, EllipticalPulseFactory  -- E(t) profiles (pulses with ellipticity, CEP, incidence)
  ConstantMagneticField, RampedMagneticField, OscillatingMagneticField, CustomMagneticField
                                               -- homogeneous B(t) (with the induced E field)
  observables.*                                -- see the table below
  biot_savart.*                                -- magnetic field of the bond currents
  ohc, fourier_at_omega                        -- orbital Hall conductivity analysis
  show_simulation_frame, save_simulation_animation, PlotConfig
                                               -- figures and GIF/MP4 animations
  units                                        -- conversion to SI

realspace_tb.workflow
  config, build, runner  -- configuration files, sweeps, one run
  estimate, analysis     -- memory/time estimate, k-convergence report
  render                 -- parallel figures from stored results
  python -m realspace_tb.workflow {list, run, estimate, slurm, convergence, render, render-slurm}
```

## Observables

Names in the second column are those used in configuration files. P = plaquettes (including
boundary pseudo-plaquettes), N = sites, E = bonds.

| Class | config name | value per time | meaning |
|---|---|---|---|
| `VorticityObservable` | `vorticity` | (P,) | current vorticity ω of each plaquette |
| `VortFluxObservable` | `vort_flux` | (P, P) | vorticity flux j̃ from plaquette P to Q (orbital-circulation current) |
| `VortFluxModObservable` | `vort_flux_mod` | (P, P) | modified vorticity flux |
| `VortSourceObservable` | `vort_source` | (P,) | vorticity source S |
| `VortPolObservable` | `vort_pol` | (2,) | vortex polarization Σ (r − r̄) ω / A (all plaquettes) |
| `VortPolRestrictedObservable` | `vort_pol_restricted` | (2,) | the same without boundary pseudo-plaquettes |
| `VectorVortFluxObservable` | `vector_vort_flux` | (2,) | ½ Σ j̃(P→Q)(R_Q − R_P) / A |
| `VectorVortFluxModObservable` | `vector_vort_flux_mod` | (2,) | the same for the modified flux |
| `VortSourcePolObservable` | `vort_source_pol` | (2,) | polarization of the vorticity source |
| `VortSourcePolRestrictedObservable` | `vort_source_pol_restricted` | (2,) | the same without pseudo-plaquettes |
| `SiteDensityObservable` | `site_density` | (N,) | ρ_ii |
| `BondCurrentObservable` | `bond_current` | (E,) | I = 2 Im(H_ij ρ_ji), gauge invariant with Peierls phases |
| `VectorBondCurrentObservable` | `vector_bond_current` | (2,) | ½ Σ I (R_k − R_i) |
| `BondCurrentForceObservable` | `bond_current_force` | (E,) | 2 Im(∂_t H_ij ρ_ji) |
| `BondCurrentFluxObservable` | `bond_current_flux` | (E, N) | flux of bond current |
| `LatticeFrameObservable` | `lattice_frame` | dict | densities, currents, vorticity (for figures) |

The stored data obey the plaquette continuity equation
dω_P/dt = −Σ_Q j̃(P→Q) − S_P and, per bond, dI/dt = −Σ_k Π + F.

## Common pitfalls

- **Set the backend first** (`tb.backend.set_backend(use_gpu=False, precision="double")`); objects
  read dtype and device when they are constructed.
- **Use the velocity gauge** (`LinearFieldHamiltonianPeierls`) for periodic systems and for any
  magnetic field; the length gauge is for a single field in a finite flake.
- **Pass the Hamiltonian** to current-based observables (`hamiltonian=H`); without it the currents
  are not gauge invariant.
- **Plaquette-pair observables need long enough cells.** In an armchair cell with `Ly = 2` or a
  zigzag cell with `Lx = 4`, neighbouring plaquettes share two bonds and `vort_flux` loses one of
  them. Use armchair `Ly >= 4`, zigzag `Lx >= 6` (`cells = 2`); the workflow refuses the short cells.
- **A time-dependent B field makes the gauge origin physical** (induced field −Ḃ(x − x₀)ŷ): set
  `gauge_origin` explicitly (`"center"`).
- **Initial states use dense diagonalisation**, O(N³) per k-point; practical up to a few thousand
  sites per cell. At T = 0, (near-)degenerate states at μ make results converge slowly in `n_k`;
  a finite temperature (`beta = 1053`) helps.
- **`PlotConfig()` is an instance.** Writing `config = orb.PlotConfig` and setting attributes
  changes the class defaults for every later figure.

## Extending

Custom Hamiltonians, observables, geometries and field amplitudes are subclasses of the
corresponding base classes; new observables are found by the workflow automatically by name. See
[`examples/custom_observable.ipynb`](examples/custom_observable.ipynb) and the
[API reference](https://leonard-p.github.io/realspace-tb/).

## License

MIT
