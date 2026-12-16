"""Tests for a spatially homogeneous, time-dependent magnetic field B(t).

Run from the folder that contains `realspace_tb`:   python -m pytest realspace_tb/tests -q
"""
import warnings

import numpy as np
import pytest

import realspace_tb as tb
import realspace_tb.orbitronics_2d as orb
from realspace_tb.bloch_solver import _MeasureContext

SCALE = 0.0992
A_NN = 2.6834
T_HOP = -SCALE

ORIENTATIONS = {
    "armchair": (dict(Lx=17, Ly=2, pbc_x=False, pbc_y=True), dict(Lx=17, Ly=10, pbc_x=False, pbc_y=True)),
    "zigzag": (dict(Lx=4, Ly=10, pbc_x=True, pbc_y=False), dict(Lx=20, Ly=10, pbc_x=True, pbc_y=False)),
}
PROFILES = {
    "ramped": lambda: orb.RampedMagneticField(B_initial=-0.02, B_final=0.03, T_ramp=8 / SCALE, t_start=2 / SCALE),
    "oscillating": lambda: orb.OscillatingMagneticField(B_dc=0.01, B_ac=0.02, omega=1.3 * SCALE,
                                                        T_ramp=5 / SCALE, phase=0.4),
    "custom": lambda: orb.CustomMagneticField(lambda t: 0.02 * np.tanh(0.05 * t),
                                              lambda t: 0.02 * 0.05 / np.cosh(0.05 * t) ** 2),
}


def efield(direction=(1.0, 0.0)):
    return orb.RampedACFieldAmplitude(E0=1e-3 * SCALE, omega=1.11 * SCALE, T_ramp=20 / SCALE,
                                      direction=np.array(direction))


def peierls(geo_kwargs, Bfield, direction=(1.0, 1.0), origin="center", fields=None):
    geo = orb.HoneycombLatticeGeometry(a_nn=A_NN, **geo_kwargs)
    fields = [efield(direction)] if fields is None else fields
    return orb.LinearFieldHamiltonianPeierls(geo, T_HOP, fields, B0=Bfield, gauge_origin=origin)


# ------------------------------------------------------------------------- the profiles
@pytest.mark.parametrize("name", list(PROFILES))
def test_profile_derivative_matches_finite_difference(name):
    Bf = PROFILES[name]()
    h = 1e-3
    for t in np.linspace(-5.0, 150.0, 41):
        fd = (Bf.at_time(t + h) - Bf.at_time(t - h)) / (2 * h)
        assert abs(Bf.derivative_at_time(t) - fd) < 1e-7


def test_ramp_end_values_and_static_flags():
    r = orb.RampedMagneticField(0.1, 0.3, T_ramp=10.0, t_start=5.0)
    assert r.at_time(0.0) == pytest.approx(0.1) and r.at_time(100.0) == pytest.approx(0.3)
    assert r.derivative_at_time(0.0) == 0.0 and r.derivative_at_time(100.0) == 0.0
    assert not r.is_static and orb.RampedMagneticField(0.2, 0.2, 1.0).is_static
    assert orb.ConstantMagneticField(0.2).is_static


# ------------------------------------------------------------------- the Hamiltonian
@pytest.mark.parametrize("orientation", list(ORIENTATIONS))
def test_constant_profile_equals_number(orientation):
    """B0=<float> and B0=ConstantMagneticField(<float>) give identical H(t) and dH/dt."""
    cell, _ = ORIENTATIONS[orientation]
    H1 = peierls(cell, 0.04, origin=None)
    H2 = peierls(cell, orb.ConstantMagneticField(0.04), origin=None)
    for t in (0.0, 37.0, 250.0):
        assert np.allclose(H1.at_time(t).toarray(), H2.at_time(t).toarray(), atol=1e-15)
        assert np.allclose(H1.derivative_at_time(t).toarray(), H2.derivative_at_time(t).toarray(), atol=1e-15)


@pytest.mark.parametrize("orientation", list(ORIENTATIONS))
@pytest.mark.parametrize("name", list(PROFILES))
def test_snapshot_equals_static_field_of_same_value(orientation, name):
    """H(t) with B(t) equals the constant-B Hamiltonian with B = B(t) at that instant."""
    cell, _ = ORIENTATIONS[orientation]
    Bf = PROFILES[name]()
    H = peierls(cell, Bf)
    for t in (0.0, 30.0, 90.0):
        Hs = peierls(cell, Bf.at_time(t))
        assert np.allclose(H.at_time(t).toarray(), Hs.at_time(t).toarray(), atol=1e-14)


@pytest.mark.parametrize("orientation", list(ORIENTATIONS))
@pytest.mark.parametrize("name", list(PROFILES))
def test_dH_dt_matches_finite_difference(orientation, name):
    cell, _ = ORIENTATIONS[orientation]
    H = peierls(cell, PROFILES[name]())
    h = 1e-3
    for t in (3.0, 40.0, 120.0):
        fd = (H.at_time(t + h).toarray() - H.at_time(t - h).toarray()) / (2 * h)
        assert np.allclose(H.derivative_at_time(t).toarray(), fd, atol=1e-9)


def test_moving_origin_adds_uniform_field_dB_dt_times_shift():
    """Faraday: E_ind = -dB/dt (x - x0) e_y. Shifting x0 by Delta adds a uniform field
    dB/dt * Delta along y (plus the static threaded flux B(0) * Delta), i.e. the origin is
    physical for a time-dependent B."""
    cell, _ = ORIENTATIONS["armchair"]
    Bf, delta = PROFILES["ramped"](), 3.7

    class Extra(orb.HomogeneousFieldAmplitude):
        direction = np.array([0.0, 1.0])

        def at_time(self, t):
            return Bf.derivative_at_time(t) * delta

        def integrate_to_time(self, t):        # contains the constant B(0) * Delta as well
            return Bf.at_time(t) * delta

    H_shift = peierls(cell, Bf, origin=(delta, 0.0), fields=[])
    H_ref = peierls(cell, Bf, origin=(0.0, 0.0), fields=[Extra()])
    for t in (0.0, 30.0, 90.0):
        assert np.allclose(H_shift.at_time(t).toarray(), H_ref.at_time(t).toarray(), atol=1e-14)
        assert np.allclose(H_shift.derivative_at_time(t).toarray(), H_ref.derivative_at_time(t).toarray(), atol=1e-14)


def test_warns_without_explicit_origin_and_rejects_torus():
    cell, _ = ORIENTATIONS["armchair"]
    with pytest.warns(UserWarning, match="gauge origin"):
        peierls(cell, PROFILES["ramped"](), origin=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        peierls(cell, 0.03, origin=None)                 # constant B: no warning
    torus = orb.HoneycombLatticeGeometry(Lx=4, Ly=4, a_nn=A_NN, pbc_x=True, pbc_y=True)
    with pytest.raises(ValueError):
        orb.LinearFieldHamiltonianPeierls(torus, T_HOP, [], B0=PROFILES["oscillating"]())


# ------------------------------------------------------------ k-space == real-space ring
@pytest.mark.parametrize("orientation", list(ORIENTATIONS))
@pytest.mark.parametrize("name", ["ramped", "oscillating"])
def test_bloch_equals_ring_with_time_dependent_B(orientation, name):
    """Cell + KMesh(5) == ring of 5 cells, elementwise, for H(t), dH/dt, rho(t) and bond currents
    while B changes in time (E field along x and y simultaneously). Room temperature: at T = 0 the
    nearly degenerate zigzag edge states make the two diagonalizations differ at the 1e-11 level
    already in the initial state (an eigensolver effect, not dynamics)."""
    cell, ring = ORIENTATIONS[orientation]
    dt, T = 0.05 / SCALE, 14 / SCALE
    H_r = peierls(ring, PROFILES[name]())
    rho_r = H_r.thermal_state_density_matrix(0.0, 1053.0)
    obs_r = orb.observables.BondCurrentObservable(H_r.geometry, hamiltonian=H_r)
    H_k = tb.BlochHamiltonian(peierls(cell, PROFILES[name]()), tb.KMesh(5, shift=0.0))
    rho_k = H_k.thermal_state_density_matrix(0.0, 1053.0)
    H_ring = H_k.to_real_space()
    for t in (0.0, None):
        if t is None:
            tb.RK4NeumannSolver().evolve(rho_r, H_r, dt, T, progress=False)
            tb.BlochRK4NeumannSolver().evolve(rho_k, H_k, dt, T, progress=False)
            t = int(T / dt) * dt
        assert np.allclose(H_k.real_space_hamiltonian(t), H_r.at_time(t).toarray(), atol=1e-14)
        assert np.allclose(H_ring.derivative_at_time(t).toarray(), H_r.derivative_at_time(t).toarray(), atol=1e-14)
        assert np.allclose(H_k.real_space_density_matrix(rho_k), rho_r, atol=1e-12)
        assert np.allclose(H_k.real_space_bond_currents(rho_k, t), obs_r._compute(rho_r, t), atol=1e-13)


# ------------------------------------------------------------- physics: continuity laws
def test_bond_current_balance_includes_induced_field():
    """dI/dt = -sum_k Pi + F holds with B(t): the force F uses dH/dt, which now carries dB/dt.
    Without the dB/dt term the balance would fail (checked by removing it)."""
    cell, _ = ORIENTATIONS["armchair"]
    Bf = orb.RampedMagneticField(0.0, 0.05, T_ramp=6 / SCALE)     # strong, fast ramp, no E field
    H = tb.BlochHamiltonian(peierls(cell, Bf, fields=[]), tb.KMesh(8))
    geo = H.geometry
    rho = H.thermal_state_density_matrix(0.0, 1053.0)
    I = orb.observables.BondCurrentObservable(geo, hamiltonian=H)
    P = orb.observables.BondCurrentFluxObservable(geo, hamiltonian=H)
    F = orb.observables.BondCurrentForceObservable(geo, hamiltonian=H)
    dt, t, traj = 0.01, 0.0, []
    for step in range(302):
        if step >= 299:
            traj.append((t, rho.copy()))
        tb.BlochRK4NeumannSolver()._step(t, rho, H, dt)
        t += dt
    (tm, rm), (t0, r0), (tp, rp) = traj
    val = lambda o, r, tt: np.asarray(_MeasureContext(H, r, tt).value(o))
    dI = (val(I, rp, tp) - val(I, rm, tm)) / (tp - tm)
    n_e, n_s = len(geo.nearest_neighbors), geo.Lx * geo.Ly
    div = val(P, r0, t0).reshape(n_e, n_s).sum(axis=1)
    force = val(F, r0, t0)
    scale = np.abs(dI).max()
    assert scale > 1e-8                                            # the ramp really drives currents
    assert np.abs(dI - (-div + force)).max() < 1e-5 * scale
    assert np.abs(force).max() > 1e-2 * scale                      # the induced-field force matters
