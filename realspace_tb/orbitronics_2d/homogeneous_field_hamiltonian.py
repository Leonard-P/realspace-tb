from ..hamiltonian import Hamiltonian
from .lattice_2d_geometry import Lattice2DGeometry
from .. import backend as B
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
import scipy.special as sp

try:
    import cupyx.scipy.special as csp  # only needed for GPU runs
except ImportError:
    csp = None


def _build_hopping_csr(
    geometry: Lattice2DGeometry, t_hop: float = -0.0367, dtype: type = B.DTYPE
) -> "B.SparseArray":
    """Build a sparse nearest-neighbor hopping matrix from geometry with t_hop.
    Default t_hop = -0.0367 roughly equals 1 eV"""
    size = geometry.Lx * geometry.Ly
    nn = geometry.nearest_neighbors  # (E, 2)
    rows = np.concatenate([nn[:, 0], nn[:, 1]])
    cols = np.concatenate([nn[:, 1], nn[:, 0]])
    data = B.xp().full(len(rows), t_hop, dtype=dtype)
    return (
        B.xp_sparse()
        .coo_matrix(
            (data, (B.xp().array(rows), B.xp().array(cols))),
            shape=(size, size),
        )
        .tocsr()
    )


class HomogeneousFieldAmplitude(ABC):
    """Abstract base class for homogeneous electric field with only scalar time dependence."""

    @abstractmethod
    def at_time(self, time: "float | B.Array") -> "float | B.Array":
        """Return the electric field amplitude at a given time."""
        ...

    def integrate_to_time(self, time: "float | B.Array") -> "float | B.Array":
        """Return the electric field amplitude integrated from 0 to a given time.
        Needed for Peierls substitution phase factor.
        """
        raise NotImplementedError(
            "Integration not implemented for this field amplitude."
        )

    direction: B.FCPUArray = np.zeros(2)


class RampedACFieldAmplitude(HomogeneousFieldAmplitude):
    """
    Electric field amplitude ramping over time:
    E(t) = E0 * sin^2(pi * t / 2 * T_ramp) * sin(ω t), capped at E0.
    """

    def __init__(
        self,
        E0: float,
        omega: float,
        T_ramp: float,
        direction: B.FCPUArray,
    ):
        self.E0 = B.FDTYPE(E0)
        self.omega = B.FDTYPE(omega)
        self.T_ramp = B.FDTYPE(T_ramp)
        self.direction = B.FDTYPE(direction)

    def at_time(self, t: "float | B.Array") -> "float | B.Array":
        # TODO maybe make it CPU only and move backend transfer to Hamiltonian class
        # -> avoid confusion and minimize code scope of GPU backend
        xp = B.xp()
        if xp.isscalar(t):
            if t < self.T_ramp:
                ramp = xp.sin(np.pi * t / (2 * self.T_ramp)) ** 2
            else:
                ramp = 1.0
            return self.E0 * ramp * xp.sin(self.omega * t)

        ramp = xp.where(
            t < self.T_ramp,
            xp.sin(xp.pi * t / (2 * self.T_ramp)) ** 2,
            xp.ones_like(t, dtype=B.FDTYPE),
        )
        return self.E0 * ramp * xp.sin(self.omega * t)

    def integrate_to_time(self, t: "float | B.Array") -> "float | B.Array":
        """Integrate the field amplitude from time 0 to t. Needed for Peierls substitution."""
        xp = B.xp()
        w = self.omega
        T = self.T_ramp
        pi = xp.pi
        if xp.isscalar(t):
            integral = 0.0
            s = t if t < T else T
            if t > 0.0 and T > 0.0:
                integral += (
                    (T**2 * w**2 - pi * T * w) * xp.cos((s * T * w + pi * s) / T)
                    + (T**2 * w**2 + pi * T * w) * xp.cos((s * T * w - pi * s) / T)
                    + (2 * pi**2 - 2 * T**2 * w**2) * xp.cos(w * s)
                    - 2 * pi**2
                )
                integral /= 4 * w * (T**2 * w**2 - pi**2)
            if t > T:
                integral += (xp.cos(w * T) - xp.cos(w * t)) / w
            return self.E0 * integral

        integral = xp.zeros_like(t, dtype=B.FDTYPE)
        s = xp.where(t < T, t, T)
        if T > 0.0:
            ramp_integral = (
                (T**2 * w**2 - pi * T * w) * xp.cos((s * T * w + pi * s) / T)
                + (T**2 * w**2 + pi * T * w) * xp.cos((s * T * w - pi * s) / T)
                + (2 * pi**2 - 2 * T**2 * w**2) * xp.cos(w * s)
                - 2 * pi**2
            )
            ramp_integral /= 4 * w * (T**2 * w**2 - pi**2)
            # Apply ramp integral only where t > 0
            integral = xp.where(t > 0.0, ramp_integral, integral)

        # For array elements where t > T, add the post-ramp continuous oscillation integral
        post_ramp_integral = (xp.cos(w * T) - xp.cos(w * t)) / w
        integral = xp.where(t > T, integral + post_ramp_integral, integral)

        return self.E0 * integral


class LightPulseComponent(HomogeneousFieldAmplitude):
    r"""
    A single linearly polarized COMPONENT of an ultrashort light pulse.
    E(t) = E0 * exp(-(t-t_c)^2 / (2*sigma^2)) * cos(omega*(t-t_c) - phase_shift)

    To construct ultrashort light pulse, use EllipticalPulseFactory class

    The spatial dependence of the electromagnetic field is neglected,
    assuming the system size $L$ is much smaller than the spatial extent of the pulse.

    Validity range:
    ($kL \ll 1$ or $\omega \ll c/L$) and $L/(c\sigma) \ll 1

    Parameters
    ----------
    E0          : float
        Peak electric field amplitude.
    t_c         : float
        Pulse-center time.
    sigma       : float
        Gaussian pulse width ($\sigma$).
    omega       : float
        Pulse carrier oscillation frequency ($\omega$).
    phase_shift : float
        Extra phase of the light. CEP is encoded here.
    direction   : B.FCPUArray
        Direction along which E-field oscillates
    """

    def __init__(
        self,
        E0: float,
        t_c: float,
        sigma: float,
        omega: float,
        phase_shift: float,
        direction: B.FCPUArray,
    ):
        self.E0 = B.FDTYPE(E0)
        self.t_c = B.FDTYPE(t_c)
        self.sigma = B.FDTYPE(sigma)
        self.omega = B.FDTYPE(omega)
        self.phase_shift = B.FDTYPE(phase_shift)
        self.direction = B.FDTYPE(direction)

    def at_time(self, t: "float | B.Array") -> "float | B.Array":
        # TODO maybe make it CPU only and move backend transfer to Hamiltonian class
        # -> avoid confusion and minimize code scope of GPU backend
        xp = B.xp()
        return (
            self.E0
            * xp.exp(-((t - self.t_c) ** 2) / (2 * self.sigma**2))
            * xp.cos(self.omega * (t - self.t_c) - self.phase_shift)
        )

    def integrate_to_time(self, t: "float | B.Array") -> "float | B.Array":
        """Integrate the field amplitude from time 0 to t. Needed for Peierls substitution."""
        xp = B.xp()
        tc = self.t_c
        s = self.sigma
        w = self.omega
        d = self.phase_shift
        pi = xp.pi
        sqrt = xp.sqrt
        exp = xp.exp
        # wofz instead of exp(-z^2)*erf(z) to avoid numerical overflow
        if xp.__name__ == "cupy":
            wofz = csp.wofz
        if xp.__name__ == "numpy":
            wofz = sp.wofz

        b = s * w / sqrt(2)

        def f(a):
            return exp(-(a**2) - 2j * a * b) * wofz(-b + 1j * a)

        a1 = (tc - t) / (sqrt(2) * s)  # replaces erf(z(t))
        a2 = tc / (sqrt(2) * s)  # replaces erf(z(0))

        return self.E0 * sqrt(pi / 2) * s * xp.real(exp(-1j * d) * (f(a2) - f(a1)))
        # if xp.__name__ == "cupy":
        #    erf = csp.erf
        # if xp.__name__ == "numpy":
        #    erf = sp.erf
        # return (
        #    self.E0
        #    * sqrt(pi / 2)
        #    * s
        #    * exp(-((s * w) ** (2)) / 2)
        #    * xp.real(
        #        exp(-1j * d)
        #        * (
        #            erf((1j * s ** (2) * w + tc - t) / (sqrt(2) * s))
        #            - erf((1j * s ** (2) * w + tc) / (sqrt(2) * s))
        #        )
        #    )
        # )


class EllipticalPulseFactory:
    r"""Factory to generate the orthogonal field components for an elliptical pulse.

    Parameters
    ----------
    E0          : float
        Peak electric field amplitude.
    t_c         : float
        Pulse-center time.
    sigma       : float
        Gaussian pulse width ($\sigma$).
    omega       : float
        Pulse carrier oscillation frequency ($\omega$).
    phase_shift : float
        Extra phase of the light. CEP is encoded here.
    vartheta    : float
        Polar angle ($\vartheta$) of the propagation vector $\mathbf{n}$.
    varphi         : float
        Azimuthal angle ($\varphi$) of the propagation vector $\mathbf{n}$.
    """

    @staticmethod
    def create(
        E0: float,
        t_c: float,
        sigma: float,
        varepsilon: float,
        omega: float,
        phase_shift: float,
        vartheta: float,
        varphi: float,
    ) -> list[LightPulseComponent]:
        """
        Returns a list of two HomogeneousFieldAmplitude objects representing
        the e1 and e2 components of the elliptical pulse.
        e1 and e2 are truncated only to their x- and y-component.
        """
        # e1 component: cos(omega*(t-t_c) - varphi_0)
        xp = B.xp()
        e1_direction = xp.array(
            [xp.cos(vartheta) * xp.cos(varphi), xp.cos(vartheta) * xp.sin(varphi)]
        )
        comp1 = LightPulseComponent(
            E0=E0,
            t_c=t_c,
            sigma=sigma,
            omega=omega,
            phase_shift=phase_shift,
            direction=e1_direction,
        )

        # e2 component: -varepsilon * sin(omega*(t-t_c) - varphi_0)
        # -sin(x) = cos(x + pi/2), so phase_shift becomes varphi_0 - pi/2
        e2_direction = xp.array([-xp.sin(varphi), xp.cos(varphi)])
        comp2 = LightPulseComponent(
            E0=E0 * varepsilon,
            t_c=t_c,
            sigma=sigma,
            omega=omega,
            phase_shift=phase_shift - (np.pi / 2),
            direction=e2_direction,
        )

        return comp1, comp2


class DeltaKickFieldAmplitude(HomogeneousFieldAmplitude):
    r"""Delta-kick E(t) = E0 * \delta(t)"""

    def __init__(
        self,
        E0: float,
        direction: B.FCPUArray,
    ):
        self.E0 = B.FDTYPE(E0)
        self.direction = B.FDTYPE(direction)

    def at_time(self, t: "float | B.Array") -> "float | B.Array":
        """NOT to be literally used. Observables requiring dH/dt_t=0
        should be interpreted with CARE"""
        xp = B.xp()
        if xp.isscalar(t):
            if t == 0.0:
                val = 10 ** (4)  # xp.inf
            else:
                val = 0.0
            return self.E0 * val

        vals = xp.where(
            t == 0.0,
            10 ** (4),  # xp.inf * t
            xp.zeros_like(t, dtype=B.FDTYPE),
        )
        return self.E0 * vals

    def integrate_to_time(self, t: "float | B.Array") -> "float | B.Array":
        r"""Integrate the field amplitude from time -\infty to t. Needed for Peierls substitution."""
        xp = B.xp()
        if xp.isscalar(t):
            integral = 0.0
            if t > 0.0:
                integral += 1.0
            return self.E0 * integral
        integral = xp.zeros_like(t, dtype=B.FDTYPE)
        integral = xp.where(t > 0.0, 1.0, integral)
        return self.E0 * integral


class RampedConstantFieldAmplitude(HomogeneousFieldAmplitude):
    """Initially ramped and, from T_ramp onwards, CONSTANT electric field amplitude.
    E(t) = E0 * sin^2(pi * t / 2 * T_ramp), capped at E0."""

    def __init__(
        self,
        E0: float,
        T_ramp: float,
        direction: B.FCPUArray,
    ):
        self.E0 = B.FDTYPE(E0)
        self.T_ramp = B.FDTYPE(T_ramp)
        self.direction = B.FDTYPE(direction)

    def at_time(self, t: "float | B.Array") -> "float | B.Array":
        xp = B.xp()
        if xp.isscalar(t):
            if t < self.T_ramp:
                ramp = xp.sin(np.pi * t / (2 * self.T_ramp)) ** 2
            else:
                ramp = 1.0
            return self.E0 * ramp

        ramp = xp.where(
            t < self.T_ramp,
            xp.sin(xp.pi * t / (2 * self.T_ramp)) ** 2,
            xp.ones_like(t, dtype=B.FDTYPE),
        )
        return self.E0 * ramp

    def integrate_to_time(self, t: "float | B.Array") -> "float | B.Array":
        """Integrate the field amplitude from time 0 to t. Needed for Peierls substitution."""
        xp = B.xp()
        T = self.T_ramp
        pi = xp.pi
        if xp.isscalar(t):
            integral = 0.0
            s = t if t < T else T
            if t > 0.0 and T > 0.0:
                integral += -(T * xp.sin(pi * s / T) - pi * s) / (2 * pi)
            if t > T:
                integral += t - T
            return self.E0 * integral

        integral = xp.zeros_like(t, dtype=B.FDTYPE)
        s = xp.where(t < T, t, T)
        if T > 0.0:
            ramp_integral = -(T * xp.sin(pi * s / T) - pi * s) / (2 * pi)
            integral = xp.where(t > 0.0, ramp_integral, integral)
        post_ramp_integral = t - T
        integral = xp.where(t > T, integral + post_ramp_integral, integral)

        return self.E0 * integral


class MagneticFieldAmplitude(ABC):
    r"""Spatially homogeneous magnetic field along z with a scalar time dependence B(t).

    Subclasses provide B(t) (``at_time``) and dB/dt (``derivative_at_time``); the Peierls
    Hamiltonian needs both (H(t) and dH/dt). All values in Hartree atomic units.

    Physics: a changing B induces an electric field (Faraday, curl E = -dB/dt). In the Landau
    gauge A = B(t) (x - x_0) e_y with no scalar potential, it is

        E_ind(r, t) = -dA/dt = -dB/dt (x - x_0) e_y        (A = -B(t) (y - y_0) e_x: x <-> y),

    which vanishes on the line through the gauge origin. With a time-dependent B the gauge origin
    therefore fixes the curl-free part of the induced field and is a PHYSICAL choice: moving it
    by Delta adds a uniform field dB/dt * Delta along the ribbon. "center" (induced field
    antisymmetric across the ribbon, no net push along it) is usually the sensible choice.
    """

    @abstractmethod
    def at_time(self, t: float) -> float:
        """B(t)."""
        ...

    @abstractmethod
    def derivative_at_time(self, t: float) -> float:
        """dB/dt at time t."""
        ...

    @property
    def is_static(self) -> bool:
        """True if B does not change in time (then the gauge origin is a gauge choice again)."""
        return False


class ConstantMagneticField(MagneticFieldAmplitude):
    """B(t) = B0 for all t (the previous behaviour of ``B0=<float>``)."""

    def __init__(self, B0: float):
        self.B0 = float(B0)

    def at_time(self, t: float) -> float:
        return self.B0

    def derivative_at_time(self, t: float) -> float:
        return 0.0

    @property
    def is_static(self) -> bool:
        return True


class RampedMagneticField(MagneticFieldAmplitude):
    r"""Smooth switch from B_initial to B_final:

        B(t) = B_i + (B_f - B_i) sin^2( pi (t - t_start) / (2 T_ramp) )   for t_start <= t <= t_start + T_ramp,

    B_i before, B_f after. B and dB/dt are continuous (the induced field rises and falls smoothly).
    The initial thermal state is built with B(0) = B_initial if t_start >= 0.
    """

    def __init__(
        self, B_initial: float, B_final: float, T_ramp: float, t_start: float = 0.0
    ):
        if T_ramp <= 0:
            raise ValueError("T_ramp must be positive")
        self.B_initial, self.B_final = float(B_initial), float(B_final)
        self.T_ramp, self.t_start = float(T_ramp), float(t_start)

    def _s(self, t: float) -> float:
        return min(max((t - self.t_start) / self.T_ramp, 0.0), 1.0)

    def at_time(self, t: float) -> float:
        return (
            self.B_initial
            + (self.B_final - self.B_initial) * np.sin(0.5 * np.pi * self._s(t)) ** 2
        )

    def derivative_at_time(self, t: float) -> float:
        s = self._s(t)
        if s <= 0.0 or s >= 1.0:
            return 0.0
        return (
            (self.B_final - self.B_initial)
            * 0.5
            * np.pi
            / self.T_ramp
            * np.sin(np.pi * s)
        )

    @property
    def is_static(self) -> bool:
        return self.B_initial == self.B_final


class OscillatingMagneticField(MagneticFieldAmplitude):
    r"""B(t) = B_dc + B_ac g(t) sin(omega t + phase), with a sin^2 switch-on g(t) over T_ramp
    (g = 1 afterwards; T_ramp = 0: no ramp)."""

    def __init__(
        self,
        B_dc: float,
        B_ac: float,
        omega: float,
        T_ramp: float = 0.0,
        phase: float = 0.0,
    ):
        self.B_dc, self.B_ac, self.omega = float(B_dc), float(B_ac), float(omega)
        self.T_ramp, self.phase = float(T_ramp), float(phase)

    def _g(self, t: float) -> tuple[float, float]:
        if self.T_ramp <= 0.0 or t >= self.T_ramp:
            return 1.0, 0.0
        if t <= 0.0:
            return 0.0, 0.0
        x = 0.5 * np.pi * t / self.T_ramp
        return np.sin(x) ** 2, 0.5 * np.pi / self.T_ramp * np.sin(2 * x)

    def at_time(self, t: float) -> float:
        g, _ = self._g(t)
        return self.B_dc + self.B_ac * g * np.sin(self.omega * t + self.phase)

    def derivative_at_time(self, t: float) -> float:
        g, dg = self._g(t)
        arg = self.omega * t + self.phase
        return self.B_ac * (dg * np.sin(arg) + g * self.omega * np.cos(arg))

    @property
    def is_static(self) -> bool:
        return self.B_ac == 0.0


class CustomMagneticField(MagneticFieldAmplitude):
    """Any profile: ``B_func(t)`` and its derivative ``dB_func(t)`` given as callables.

    If ``dB_func`` is omitted, dB/dt is taken by a central finite difference with step ``h``
    (adequate for smooth profiles; give the exact derivative when the vortex source or the
    bond-current force matters, since both use dH/dt)."""

    def __init__(self, B_func, dB_func=None, h: float = 1e-4):
        self.B_func, self.dB_func, self.h = B_func, dB_func, float(h)

    def at_time(self, t: float) -> float:
        return float(self.B_func(t))

    def derivative_at_time(self, t: float) -> float:
        if self.dB_func is not None:
            return float(self.dB_func(t))
        return (float(self.B_func(t + self.h)) - float(self.B_func(t - self.h))) / (
            2 * self.h
        )


def as_magnetic_field(B0: "float | MagneticFieldAmplitude") -> MagneticFieldAmplitude:
    """A number becomes a ConstantMagneticField; a MagneticFieldAmplitude is returned as is."""
    if isinstance(B0, MagneticFieldAmplitude):
        return B0
    return ConstantMagneticField(float(B0))


class LinearFieldHamiltonian(Hamiltonian):
    """Hamiltonian with position operator for a spatially homogeneous electric field.
    Unsuitable when the system is periodic in at least one direction
    B-field has not been integrated"""

    def __init__(
        self,
        geometry: Lattice2DGeometry,
        t_hop: float,
        field_amplitude: HomogeneousFieldAmplitude,
    ):
        super().__init__()

        self.geometry = geometry
        self.field_amplitude = field_amplitude
        # Remark: If B0 != 0.0, H_0 is not equal H(t=0)
        self.H_0 = _build_hopping_csr(geometry, t_hop, dtype=B.FDTYPE)

        # Sparse diagonal: diag(r_i · E_direction), centred around zero
        position_shifts = B.xp().array(
            geometry.site_positions @ field_amplitude.direction,
            dtype=B.FDTYPE,
        )
        position_shifts -= B.xp().mean(position_shifts)

        self.position_operator = B.xp_sparse().diags(
            position_shifts, format="csr", dtype=B.FDTYPE
        )

    def at_time(self, t: float) -> B.SparseArray:
        return self.H_0 + self.field_amplitude.at_time(t) * self.position_operator


class LinearFieldHamiltonianPeierls(Hamiltonian):
    """Hamiltonian with Peierls substitution for a spatially homogeneous electric field.

    Works for both open and periodic boundary conditions; the geometry is
    responsible for providing the correct short bond vectors via
    ``geometry.nn_bond_vectors``.
    If B0 \neq 0.0, the system has to have an open BOUNDARY in AT LEAST ONE direction
    """

    def __init__(
        self,
        geometry: Lattice2DGeometry,
        t_hop: int | float,
        field_amplitudes: list[HomogeneousFieldAmplitude],
        B0: "float | MagneticFieldAmplitude" = 0.0,
        gauge_origin: "str | B.FCPUArray | None" = None,
    ):
        """
        B0: the magnetic field along z. A number gives a constant field;
            a ``MagneticFieldAmplitude`` (``RampedMagneticField``, ``OscillatingMagneticField``,
            ``CustomMagneticField``, ...) gives a spatially homogeneous, time-dependent B(t).
            The initial thermal state uses B(0).
        gauge_origin: origin r_0 of the Landau gauge, A = B (x - x_0) e_y (pbc_y) or
            A = -B (y - y_0) e_x (otherwise). None or "zero" -> r_0 = 0,
            "center" -> mean site position, or an explicit 2D point.
            Constant B: for an open flake a pure gauge choice; for a ring (pbc_y) it threads an
            Aharonov-Bohm flux, whose effect disappears with k-sampling (BlochHamiltonian).
            Time-dependent B: the induced field E = -dB/dt (x - x_0) e_y vanishes at x_0, so the
            origin is a PHYSICAL choice (see ``MagneticFieldAmplitude``); "center" is recommended.
        """
        super().__init__()

        self.geometry = geometry
        self.field_amplitudes = field_amplitudes
        self.magnetic_field = as_magnetic_field(B0)
        self.B0 = B.FDTYPE(
            self.magnetic_field.at_time(0.0)
        )  # B at t = 0 (kept for compatibility)
        has_B = not (self.magnetic_field.is_static and self.B0 == 0.0)
        if has_B and self.geometry.pbc_x and self.geometry.pbc_y:
            raise ValueError(
                "System with B0 != 0.0 requires open boundary in at least one direction."
            )
        if not self.magnetic_field.is_static and gauge_origin is None:
            import warnings

            warnings.warn(
                "Time-dependent B: the gauge origin fixes where the induced electric field "
                "E = -dB/dt (x - x0) vanishes, i.e. it is a physical choice. Defaulting to "
                "origin (0, 0); pass gauge_origin='center' (recommended) or a point explicitly.",
                stacklevel=2,
            )
        # Remark: If B0 != 0.0, H_0 != H(t=0)
        self.H_0 = _build_hopping_csr(geometry, t_hop, dtype=B.DTYPE)

        # for Peierls substitution, we need a phase shift matrix with elements theta_kl = (r_k - r_l) . A(t)
        size = geometry.Lx * geometry.Ly
        nn = geometry.nearest_neighbors
        bv = geometry.nn_bond_vectors
        if gauge_origin is None or (
            isinstance(gauge_origin, str) and gauge_origin == "zero"
        ):
            origin = np.zeros(2)
        elif isinstance(gauge_origin, str) and gauge_origin == "center":
            origin = np.mean(geometry.site_positions, axis=0)
        else:
            origin = np.asarray(gauge_origin, dtype=float).reshape(2)
        self.gauge_origin = origin
        spnn = (geometry.site_positions - origin)[geometry.nearest_neighbors]
        rows = np.concatenate([nn[:, 0], nn[:, 1]])
        cols = np.concatenate([nn[:, 1], nn[:, 0]])
        # Create independent theta matrices for each E-field component
        self.theta_matrices = []
        for field in self.field_amplitudes:
            theta_fwd = (bv @ field.direction).astype(float)
            theta_data = B.xp().array(
                np.concatenate([theta_fwd, -theta_fwd]), dtype=B.DTYPE
            )
            self.theta_matrices.append(
                B.xp_sparse()
                .coo_matrix(
                    (theta_data, (B.xp().array(rows), B.xp().array(cols))),
                    shape=(size, size),
                    dtype=B.DTYPE,
                )
                .tocsr()
            )
        # B-field phases PER UNIT B (multiplied by B(t) in at_time): theta_B = d . A / B
        if geometry.pbc_y:
            # Such gauge is chosen that A (vector potential) does not depend on y
            direction2 = B.xp().array([0.0, 1.0])
            pref_theta_fwd2 = 1 / 2 * spnn[:, :, 0].sum(axis=1)
        else:
            # Such gauge is chosen that A (vector potential) does not depend on x
            direction2 = B.xp().array([1.0, 0.0])
            pref_theta_fwd2 = -1 / 2 * spnn[:, :, 1].sum(axis=1)
        theta_fwd2 = (bv @ direction2).astype(float) * pref_theta_fwd2  # (E,)
        # to add h.c., append nearest neighbors with indices swapped, and data with sign flipped
        theta_data2 = B.xp().array(
            np.concatenate([theta_fwd2, -theta_fwd2]), dtype=B.DTYPE
        )
        self.theta_matrix_B = (
            B.xp_sparse()
            .coo_matrix(
                (theta_data2, (B.xp().array(rows), B.xp().array(cols))),
                shape=(size, size),
                dtype=B.DTYPE,
            )
            .tocsr()
        )
        # B-phases at t = 0 (the former constant-B matrix; kept for compatibility)
        self.theta_matrix2 = self.theta_matrix_B * self.B0

    def _phase_factors(self, t: float):
        """exp(-i (sum_E theta_E int_0^t E - B(t) theta_B)) on the stored sparsity pattern."""
        total_theta = sum(
            theta_mat.data * field.integrate_to_time(t)
            for field, theta_mat in zip(self.field_amplitudes, self.theta_matrices)
        )
        B_t = self.magnetic_field.at_time(t)
        return B.xp().exp(-1j * (total_theta - B_t * self.theta_matrix_B.data))

    def at_time(self, t: float) -> B.SparseArray:
        # Modify hopping amplitudes by Peierls phase: t_kl -> t_kl * exp(-i * theta_kl(t))
        # In theta_matrix[0,1]: R_1 - R_0 instead of R_0 - R_1
        H_t = self.H_0.copy()
        H_t.data *= self._phase_factors(t)
        return H_t

    def derivative_at_time(self, t: float) -> B.SparseArray:
        # dH/dt = -i d(theta)/dt * H(t), with d(theta)/dt = sum_E theta_E E(t) - dB/dt theta_B
        dtheta_dt = sum(
            theta_mat.data * field.at_time(t)
            for field, theta_mat in zip(self.field_amplitudes, self.theta_matrices)
        )
        dB_dt = self.magnetic_field.derivative_at_time(t)
        if dB_dt != 0.0:
            dtheta_dt = dtheta_dt - dB_dt * self.theta_matrix_B.data
        dH_dt = self.H_0.copy()
        dH_dt.data *= -1j * dtheta_dt * self._phase_factors(t)
        return dH_dt
