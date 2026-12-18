"""Noiseless strict-FP64 `NumPy`/`CuPy` 1D3V asymmetrically weighted Fourier-Hermite Vlasov-Maxwell solver (`Step 4.4`).

Implements Step 4.4 (part 2) of `szaghi/AMOS#1`:
- Strict-FP64 1D3V continuum Eulerian Vlasov-Maxwell solver expanding `f(z, v_x, v_y, v_z, t)` in periodic `2/3`-
  dealiased Fourier modes along `z in [0, L_z)` and asymmetrically weighted (AW) Hermite functions `(m_x, m_y, m_z)`
  in 3-D velocity space with anisotropic reference thermal speeds `(v_th_x, v_th_y, v_th_z)`.
- Exact discrete conservation structure:
  - Total mass and charge depend exclusively on `(k_z = 0, m = (0, 0, 0))`, conserved to `<= 1e-15`;
  - Total electromagnetic + kinetic energy depends exclusively on `E, B` and `(k_z = 0, m in {(0,0,0), 2*e_s})`,
    conserved to RK4 truncation precision (`<= 1e-11`) for arbitrary nonlinear amplitudes and hypercollisional closures
    vanishing on `m_z <= 2`.
- Generates and audits the `< 500 KB` reference vault pack `python/vault/orthogonal/vlasov_landau_weibel/` comparing
  `(N_x, N_H) = (64, 48)` against `(128, 72)`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import tomli_w
from scipy.optimize import least_squares

from amos_vv.exact.kinetic_dispersion import (
    solve_landau_dispersion,
    solve_thermal_weibel_dispersion,
    solve_warm_whistler_dispersion,
)
from amos_vv.observables.pic_kinetics import fit_complex_exponential_mode

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class Vlasov1d3vParams:
    """Physical and spectral discretization parameters for 1D3V Fourier-Hermite Vlasov-Maxwell."""

    nx: int = 64
    nh_z: int = 48
    nh_perp: int = 4
    lz: float = 4.0 * np.pi
    omega_pe: float = 1.0
    omega_ce: float = 0.0
    q_charge: float = -1.0
    m_mass: float = 1.0
    eps0: float = 1.0
    mu0_em: float = 1.0
    v_th_par: float = 1.0
    v_th_perp: float = 1.0
    nu_hyper: float = 0.5
    hyper_order: int = 6


@dataclass(frozen=True)
class Vlasov1d3vHistory:
    """Recorded strict-FP64 time series and conservation diagnostics from a 1D3V Vlasov-Maxwell run."""

    times: np.ndarray
    electric_energy: np.ndarray
    magnetic_energy: np.ndarray
    kinetic_energy: np.ndarray
    total_energy: np.ndarray
    charge_drift_series: np.ndarray
    t_par_eff: np.ndarray
    t_perp_eff: np.ndarray
    mode_ez_k1: np.ndarray
    mode_bx_k1: np.ndarray
    mode_by_k1: np.ndarray
    max_charge_drift: float
    max_rel_energy_drift: float
    max_gauss_residual: float


class _Backend1dAdapter:
    """Dispatch strict-FP64 array and 1-D `rfft`/`irfft` operations across `NumPy` and `CuPy`."""

    def __init__(self, backend: str = "numpy") -> None:
        choice = backend.lower().strip()
        if choice not in {"auto", "numpy", "cupy"}:
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'cupy'")
        self.use_cupy = False
        self.xp: Any = np
        if choice in {"auto", "cupy"}:
            try:
                import cupy as cp  # type: ignore[import-not-found]

                if cp.cuda.runtime.getDeviceCount() > 0:
                    self.use_cupy = True
                    self.xp = cp
            except Exception:
                if choice == "cupy":
                    raise
        self.name = "cupy" if self.use_cupy else "numpy"

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.use_cupy:
            return np.asarray(arr.get())
        return np.asarray(arr)

    def rfft(self, arr: Any, axis: int = -1) -> Any:
        return self.xp.fft.rfft(arr, axis=axis)

    def irfft(self, arr_hat: Any, n: int, axis: int = -1) -> Any:
        return self.xp.fft.irfft(arr_hat, n=n, axis=axis)


class Vlasov1d3vSolver:
    """Noiseless strict-FP64 1D3V asymmetrically weighted Fourier-Hermite continuum Vlasov-Maxwell solver."""

    def __init__(self, params: Vlasov1d3vParams, backend: str = "numpy") -> None:
        if params.nx < 8 or params.nx % 2 != 0:
            raise ValueError(f"nx must be an even integer >= 8, got {params.nx}")
        if params.nh_z < 4 or params.nh_perp < 1:
            raise ValueError(f"nh_z >= 4 and nh_perp >= 1 required, got nh_z={params.nh_z}, nh_perp={params.nh_perp}")

        self.params = params
        self.bk = _Backend1dAdapter(backend=backend)
        xp = self.bk.xp

        self.nx = int(params.nx)
        self.nk = self.nx // 2 + 1
        self.nh_z = int(params.nh_z)
        self.nh_p = int(params.nh_perp)
        self.lz = float(params.lz)
        self.dz = self.lz / float(self.nx)

        self.z_grid = np.arange(self.nx, dtype=np.float64) * self.dz
        n_modes = np.arange(self.nk, dtype=np.float64)
        self.kz_np = (2.0 * np.pi / self.lz) * n_modes
        # Strict 2/3 dealiasing mask (also zeroes Nyquist mode n = nx // 2 so discrete Parseval is exact)
        k_cut = self.nx // 3
        self.dealias_np = (n_modes <= float(k_cut)).astype(np.float64)

        self.kz = xp.asarray(self.kz_np, dtype=xp.float64)
        self.ikz = 1j * self.kz
        self.dealias = xp.asarray(self.dealias_np, dtype=xp.float64)

        # Precompute sqrt(m) ladder weights along m_x, m_y, m_z
        self.sqrt_mp = xp.asarray(np.sqrt(np.arange(self.nh_p + 1, dtype=np.float64)), dtype=xp.float64)
        self.sqrt_mz = xp.asarray(np.sqrt(np.arange(self.nh_z + 1, dtype=np.float64)), dtype=xp.float64)

        # Hypercollisional damping profile vanishing identically on m_z in {0, 1, 2}
        mz_idx = np.arange(self.nh_z, dtype=np.float64)
        if self.nh_z > 3 and params.nu_hyper > 0.0:
            denom = float((self.nh_z - 1) * (self.nh_z - 2) * (self.nh_z - 3))
            numer = np.where(mz_idx >= 3.0, mz_idx * (mz_idx - 1.0) * (mz_idx - 2.0), 0.0)
            p_exp = max(1, int(params.hyper_order) // 3)
            damp_z = float(params.nu_hyper) * ((numer / denom) ** p_exp)
            damp_z[:3] = 0.0
        else:
            damp_z = np.zeros(self.nh_z, dtype=np.float64)
        self.hyper_z = xp.asarray(damp_z.reshape(1, 1, self.nh_z, 1), dtype=xp.float64)

        # Physical constants: omega_pe^2 = n0 * q^2 / (eps0 * m)
        self.q_over_m = float(params.q_charge) / float(params.m_mass)
        self.n0 = (float(params.eps0) * float(params.m_mass) * float(params.omega_pe) ** 2) / (
            float(params.q_charge) ** 2
        )
        self.c2_em = 1.0 / (float(params.eps0) * float(params.mu0_em))
        # Background axial magnetic field B_{0,z} aligned with +z such that |q| B_{0,z} / m = omega_ce
        self.b0_z = (float(params.m_mass) * float(params.omega_ce)) / abs(float(params.q_charge))

    def _op_dv_x(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        if self.nh_p > 1:
            w = (-1.0 / float(self.params.v_th_perp)) * self.sqrt_mp[1 : self.nh_p].reshape(self.nh_p - 1, 1, 1, 1)
            out[1:, :, :, :] = w * c_arr[:-1, :, :, :]
        return out

    def _op_dv_y(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        if self.nh_p > 1:
            w = (-1.0 / float(self.params.v_th_perp)) * self.sqrt_mp[1 : self.nh_p].reshape(1, self.nh_p - 1, 1, 1)
            out[:, 1:, :, :] = w * c_arr[:, :-1, :, :]
        return out

    def _op_dv_z(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        w = (-1.0 / float(self.params.v_th_par)) * self.sqrt_mz[1 : self.nh_z].reshape(1, 1, self.nh_z - 1, 1)
        out[:, :, 1:, :] = w * c_arr[:, :, :-1, :]
        return out

    def _op_mul_vx(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        if self.nh_p > 1:
            vth = float(self.params.v_th_perp)
            w_dn = vth * self.sqrt_mp[1 : self.nh_p].reshape(self.nh_p - 1, 1, 1, 1)
            out[1:, :, :, :] += w_dn * c_arr[:-1, :, :, :]
            out[:-1, :, :, :] += w_dn * c_arr[1:, :, :, :]
        return out

    def _op_mul_vy(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        if self.nh_p > 1:
            vth = float(self.params.v_th_perp)
            w_dn = vth * self.sqrt_mp[1 : self.nh_p].reshape(1, self.nh_p - 1, 1, 1)
            out[:, 1:, :, :] += w_dn * c_arr[:, :-1, :, :]
            out[:, :-1, :, :] += w_dn * c_arr[:, 1:, :, :]
        return out

    def _op_mul_vz(self, c_arr: Any) -> Any:
        xp = self.bk.xp
        out = xp.zeros_like(c_arr)
        vth = float(self.params.v_th_par)
        w_dn = vth * self.sqrt_mz[1 : self.nh_z].reshape(1, 1, self.nh_z - 1, 1)
        out[:, :, 1:, :] += w_dn * c_arr[:, :, :-1, :]
        out[:, :, :-1, :] += w_dn * c_arr[:, :, 1:, :]
        return out

    def max_stable_dt(self, safety: float = 0.80) -> float:
        """Return classical RK4 imaginary-axis CFL step bound `safety * 2 * sqrt(2) / lambda_max`."""
        k_max = float(np.max(self.kz_np * self.dealias_np))
        lam_stream = k_max * 2.0 * float(np.sqrt(float(self.nh_z))) * float(self.params.v_th_par)
        lam_em = float(np.sqrt(self.c2_em * k_max * k_max + float(self.params.omega_pe) ** 2))
        lam_cyc = float(max(1, self.nh_p)) * abs(float(self.params.omega_ce))
        lam_max = max(lam_stream + float(self.params.nu_hyper), lam_em + lam_cyc, 1.0e-12)
        return float(safety) * (2.0 * float(np.sqrt(2.0))) / lam_max

    def poisson_ez_hat(self, c_hat: Any) -> Any:
        """Compute exact periodic zero-mean electrostatic field `E_z_hat(k)` from Gauss's law `i k eps0 E_z = rho`."""
        xp = self.bk.xp
        rho_hat = float(self.params.q_charge) * self.n0 * c_hat[0, 0, 0, :]
        ez_hat = xp.zeros(self.nk, dtype=xp.complex128)
        ez_hat[1:] = (rho_hat[1:] / (1j * self.kz[1:] * float(self.params.eps0))) * self.dealias[1:]
        return ez_hat

    def rhs(self, c_hat: Any, e_hat: Any, b_hat: Any, electrostatic_only: bool = False) -> tuple[Any, Any, Any]:
        """Evaluate dealiased semi-discrete time derivative `(dC_hat/dt, dE_hat/dt, dB_hat/dt)`."""
        xp = self.bk.xp
        c_h = c_hat * self.dealias.reshape(1, 1, 1, self.nk)
        e_h = e_hat * self.dealias.reshape(1, self.nk)
        b_h = b_hat * self.dealias.reshape(1, self.nk)

        # 1. Phase-space streaming -i * k_z * V_z(C_hat) and high-m hypercollisional sponge
        dc_hat = -self.ikz.reshape(1, 1, 1, self.nk) * self._op_mul_vz(c_h) - self.hyper_z * c_h

        # 2. Transform to physical z-space for quadratic Lorentz force (E + v x B) . grad_v f
        c_phys = self.bk.irfft(c_h, n=self.nx, axis=-1)
        e_phys = self.bk.irfft(e_h, n=self.nx, axis=-1)

        dz_c = self._op_dv_z(c_phys)
        ez_row = e_phys[2].reshape(1, 1, 1, self.nx)

        if electrostatic_only or self.nh_p == 1:
            lorentz_phys = -self.q_over_m * (ez_row * dz_c)
        else:
            b_phys = self.bk.irfft(b_h, n=self.nx, axis=-1)
            dx_c = self._op_dv_x(c_phys)
            dy_c = self._op_dv_y(c_phys)
            ex_row = e_phys[0].reshape(1, 1, 1, self.nx)
            ey_row = e_phys[1].reshape(1, 1, 1, self.nx)
            bx_row = b_phys[0].reshape(1, 1, 1, self.nx)
            by_row = b_phys[1].reshape(1, 1, 1, self.nx)
            bz_val = self.b0_z

            term_e = ex_row * dx_c + ey_row * dy_c + ez_row * dz_c
            term_bx = bx_row * (self._op_mul_vz(dy_c) - self._op_mul_vy(dz_c))
            term_by = by_row * (self._op_mul_vx(dz_c) - self._op_mul_vz(dx_c))
            if bz_val != 0.0:
                term_bz = bz_val * (self._op_mul_vy(dx_c) - self._op_mul_vx(dy_c))
                lorentz_phys = -self.q_over_m * (term_e + term_bx + term_by + term_bz)
            else:
                lorentz_phys = -self.q_over_m * (term_e + term_bx + term_by)

        dc_hat = dc_hat + self.bk.rfft(lorentz_phys, axis=-1) * self.dealias.reshape(1, 1, 1, self.nk)

        # 3. Current density J_hat from m = e_x, e_y, e_z Hermite modes and 1-D Maxwell evolution
        qn0 = float(self.params.q_charge) * self.n0
        inv_eps0 = 1.0 / float(self.params.eps0)
        jz_hat = qn0 * float(self.params.v_th_par) * c_h[0, 0, 1, :]

        de_hat = xp.zeros_like(e_h)
        db_hat = xp.zeros_like(b_h)
        de_hat[2, :] = -inv_eps0 * jz_hat

        if not electrostatic_only and self.nh_p > 1:
            jx_hat = qn0 * float(self.params.v_th_perp) * c_h[1, 0, 0, :]
            jy_hat = qn0 * float(self.params.v_th_perp) * c_h[0, 1, 0, :]
            db_hat[0, :] = self.ikz * e_h[1, :]
            db_hat[1, :] = -self.ikz * e_h[0, :]
            de_hat[0, :] = -self.c2_em * self.ikz * b_h[1, :] - inv_eps0 * jx_hat
            de_hat[1, :] = self.c2_em * self.ikz * b_h[0, :] - inv_eps0 * jy_hat

        de_hat = de_hat * self.dealias.reshape(1, self.nk)
        db_hat = db_hat * self.dealias.reshape(1, self.nk)
        return dc_hat, de_hat, db_hat

    def _diagnostics(self, c_hat: Any, e_hat: Any, b_hat: Any) -> dict[str, Any]:
        """Compute exact volume-integrated energies, charge, temperatures, Gauss residual, and `k_1` mode phasors."""
        c_h = self.bk.to_numpy(c_hat)
        e_h = self.bk.to_numpy(e_hat)
        b_h = self.bk.to_numpy(b_hat)

        e_phys = np.fft.irfft(e_h, n=self.nx, axis=-1)
        b_phys = np.fft.irfft(b_h, n=self.nx, axis=-1)

        u_e = 0.5 * float(self.params.eps0) * self.dz * float(np.sum(e_phys * e_phys, dtype=np.float64))
        # Perturbed magnetic energy U_B = (1 / (2 mu0)) int (B_x^2 + B_y^2) dz (B_{0,z} is static external field)
        u_b = (0.5 / float(self.params.mu0_em)) * self.dz * float(np.sum(b_phys[:2] * b_phys[:2], dtype=np.float64))

        # Mean k_z = 0 Hermite moments (rfft DC index 0 equals sum_j f_j, so integral over [0, Lz] is dz * hat[0].real)
        c000_int = self.dz * float(c_h[0, 0, 0, 0].real)
        c002_int = self.dz * float(c_h[0, 0, 2, 0].real)
        c200_int = self.dz * float(c_h[2, 0, 0, 0].real) if self.nh_p >= 3 else 0.0
        c020_int = self.dz * float(c_h[0, 2, 0, 0].real) if self.nh_p >= 3 else 0.0

        v_par2 = float(self.params.v_th_par) ** 2
        v_perp2 = float(self.params.v_th_perp) ** 2
        s2 = float(np.sqrt(2.0))

        # Kinetic energy split: K_par and K_perp
        mn0 = float(self.params.m_mass) * self.n0
        if self.nh_p == 1:
            # Pure 1D1V electrostatic mode (transverse equilibrium thermal bath sits at constant v_perp2)
            k_par = 0.5 * mn0 * v_par2 * (c000_int + s2 * c002_int)
            k_perp = mn0 * v_perp2 * c000_int
        else:
            k_par = 0.5 * mn0 * v_par2 * (c000_int + s2 * c002_int)
            k_perp = 0.5 * mn0 * v_perp2 * (2.0 * c000_int + s2 * (c200_int + c020_int))

        u_kin = k_par + k_perp
        t_par_eff = (2.0 * k_par) / (mn0 * max(c000_int, 1.0e-300))
        t_perp_eff = k_perp / (mn0 * max(c000_int, 1.0e-300))

        # Net mobile species charge normalized by total mobile charge |q| n_0 L_z
        tot_mobile_q_norm = c000_int / self.lz

        # Gauss law residual ||i k eps0 E_z - rho||_2 / (|q| n0)
        rho_k = float(self.params.q_charge) * self.n0 * c_h[0, 0, 0, 1:] * self.dealias_np[1:]
        div_d_k = 1j * self.kz_np[1:] * float(self.params.eps0) * e_h[2, 1:]
        gauss_res = float(np.max(np.abs(div_d_k - rho_k))) / (
            abs(float(self.params.q_charge)) * self.n0 * float(self.nx)
        )

        # Complex fundamental spatial harmonic (n = 1 -> k_1 = 2 * pi / L_z) normalized by N_x
        scale_f = 1.0 / float(self.nx)
        return {
            "u_e": u_e,
            "u_b": u_b,
            "u_kin": u_kin,
            "u_tot": u_e + u_b + u_kin,
            "q_norm": tot_mobile_q_norm,
            "t_par_eff": t_par_eff,
            "t_perp_eff": t_perp_eff,
            "gauss_res": gauss_res,
            "ez_k1": complex(e_h[2, 1] * scale_f),
            "bx_k1": complex(b_h[0, 1] * scale_f),
            "by_k1": complex(b_h[1, 1] * scale_f),
        }

    def run(
        self,
        c0_phys: np.ndarray,
        e0_phys: np.ndarray | None,
        b0_phys: np.ndarray | None,
        dt: float,
        n_steps: int,
        sample_stride: int = 1,
        electrostatic_only: bool = False,
    ) -> Vlasov1d3vHistory:
        """Integrate the 1D3V Vlasov-Maxwell system with classical 4th-order Runge-Kutta in strict `float64`."""
        xp = self.bk.xp
        c_init = np.asarray(c0_phys, dtype=np.float64)
        if c_init.shape != (self.nh_p, self.nh_p, self.nh_z, self.nx):
            raise ValueError(f"Expected c0_phys shape {(self.nh_p, self.nh_p, self.nh_z, self.nx)}, got {c_init.shape}")

        c_hat = self.bk.rfft(xp.asarray(c_init, dtype=xp.float64), axis=-1) * self.dealias.reshape(1, 1, 1, self.nk)

        if e0_phys is None:
            e_hat = xp.zeros((3, self.nk), dtype=xp.complex128)
        else:
            e_hat = self.bk.rfft(xp.asarray(e0_phys, dtype=xp.float64), axis=-1) * self.dealias.reshape(1, self.nk)
        # Always enforce exact discrete Gauss law on E_z(t = 0)
        e_hat[2, :] = self.poisson_ez_hat(c_hat)

        if b0_phys is None:
            b_hat = xp.zeros((3, self.nk), dtype=xp.complex128)
        else:
            b_hat = self.bk.rfft(xp.asarray(b0_phys, dtype=xp.float64), axis=-1) * self.dealias.reshape(1, self.nk)

        times: list[float] = []
        ue_list: list[float] = []
        ub_list: list[float] = []
        uk_list: list[float] = []
        ut_list: list[float] = []
        q_list: list[float] = []
        tpar_list: list[float] = []
        tperp_list: list[float] = []
        ez_list: list[complex] = []
        bx_list: list[complex] = []
        by_list: list[complex] = []
        max_gauss = 0.0

        def _record(step_idx: int) -> None:
            nonlocal max_gauss
            diag = self._diagnostics(c_hat, e_hat, b_hat)
            times.append(float(step_idx) * float(dt))
            ue_list.append(diag["u_e"])
            ub_list.append(diag["u_b"])
            uk_list.append(diag["u_kin"])
            ut_list.append(diag["u_tot"])
            q_list.append(diag["q_norm"])
            tpar_list.append(diag["t_par_eff"])
            tperp_list.append(diag["t_perp_eff"])
            ez_list.append(diag["ez_k1"])
            bx_list.append(diag["bx_k1"])
            by_list.append(diag["by_k1"])
            max_gauss = max(max_gauss, diag["gauss_res"])

        _record(0)
        h = float(dt)
        for step in range(1, int(n_steps) + 1):
            dc1, de1, db1 = self.rhs(c_hat, e_hat, b_hat, electrostatic_only=electrostatic_only)
            dc2, de2, db2 = self.rhs(
                c_hat + 0.5 * h * dc1,
                e_hat + 0.5 * h * de1,
                b_hat + 0.5 * h * db1,
                electrostatic_only=electrostatic_only,
            )
            dc3, de3, db3 = self.rhs(
                c_hat + 0.5 * h * dc2,
                e_hat + 0.5 * h * de2,
                b_hat + 0.5 * h * db2,
                electrostatic_only=electrostatic_only,
            )
            dc4, de4, db4 = self.rhs(
                c_hat + h * dc3,
                e_hat + h * de3,
                b_hat + h * db3,
                electrostatic_only=electrostatic_only,
            )
            c_hat = c_hat + (h / 6.0) * (dc1 + 2.0 * dc2 + 2.0 * dc3 + dc4)
            e_hat = e_hat + (h / 6.0) * (de1 + 2.0 * de2 + 2.0 * de3 + de4)
            b_hat = b_hat + (h / 6.0) * (db1 + 2.0 * db2 + 2.0 * db3 + db4)

            if step % sample_stride == 0 or step == n_steps:
                _record(step)

        ut_arr = np.asarray(ut_list, dtype=np.float64)
        q_arr = np.asarray(q_list, dtype=np.float64)
        q_drift = np.abs(q_arr - q_arr[0])
        e_drift = float(np.max(np.abs(ut_arr - ut_arr[0]))) / max(abs(float(ut_arr[0])), 1.0e-30)

        return Vlasov1d3vHistory(
            times=np.asarray(times, dtype=np.float64),
            electric_energy=np.asarray(ue_list, dtype=np.float64),
            magnetic_energy=np.asarray(ub_list, dtype=np.float64),
            kinetic_energy=np.asarray(uk_list, dtype=np.float64),
            total_energy=ut_arr,
            charge_drift_series=q_drift,
            t_par_eff=np.asarray(tpar_list, dtype=np.float64),
            t_perp_eff=np.asarray(tperp_list, dtype=np.float64),
            mode_ez_k1=np.asarray(ez_list, dtype=np.complex128),
            mode_bx_k1=np.asarray(bx_list, dtype=np.complex128),
            mode_by_k1=np.asarray(by_list, dtype=np.complex128),
            max_charge_drift=float(np.max(q_drift)),
            max_rel_energy_drift=e_drift,
            max_gauss_residual=max_gauss,
        )


def fit_damped_standing_mode(
    times: np.ndarray,
    real_signal: np.ndarray,
    t_window: tuple[float, float],
    gamma_init: float = -0.15,
    omega_init: float = 1.4,
) -> tuple[float, float]:
    """Fit standing oscillation `exp(gamma * (t - t0)) * (a * cos(w * (t - t0)) + b * sin(w * (t - t0)))`."""
    t_arr = np.asarray(times, dtype=np.float64).ravel()
    y_arr = np.asarray(real_signal, dtype=np.float64).ravel()
    mask = (t_arr >= float(t_window[0])) & (t_arr <= float(t_window[1]))
    tw = t_arr[mask]
    yw = y_arr[mask]
    if tw.size < 8:
        raise ValueError("fit_damped_standing_mode requires >= 8 samples in window")

    t0 = float(tw[0])
    dt_w = tw - t0
    amp0 = max(float(np.max(np.abs(yw))), 1.0e-30)
    yw_norm = yw / amp0
    # Fixed positive weights based on initial decay/growth scale so all 4 e-foldings carry comparable weight
    fixed_w = np.clip(np.exp(-float(gamma_init) * dt_w), 1.0e-3, 150.0)
    # Initial (a_c, b_s) via 2-column linear least squares at (gamma_init, omega_init)
    env0 = np.exp(float(gamma_init) * dt_w)
    col_c = env0 * np.cos(float(omega_init) * dt_w) * fixed_w
    col_s = env0 * np.sin(float(omega_init) * dt_w) * fixed_w
    ab0, *_ = np.linalg.lstsq(np.column_stack([col_c, col_s]), yw_norm * fixed_w, rcond=None)

    def _res(p: np.ndarray) -> np.ndarray:
        gam, om, a_c, b_s = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        env = np.exp(gam * dt_w)
        model = env * (a_c * np.cos(om * dt_w) + b_s * np.sin(om * dt_w))
        return (model - yw_norm) * fixed_w

    p0 = np.array([gamma_init, omega_init, float(ab0[0]), float(ab0[1])], dtype=np.float64)
    bounds = (
        np.array([-5.0, 1.0e-3, -20.0, -20.0], dtype=np.float64),
        np.array([5.0, 50.0, 20.0, 20.0], dtype=np.float64),
    )
    sol = least_squares(_res, p0, bounds=bounds, ftol=1.0e-14, xtol=1.0e-14, gtol=1.0e-14, max_nfev=2000)
    return float(sol.x[0]), abs(float(sol.x[1]))


def _run_synchronized(
    solver: Vlasov1d3vSolver,
    c0: np.ndarray,
    e0: np.ndarray | None,
    b0: np.ndarray | None,
    t_end: float,
    dt_sample: float,
    electrostatic_only: bool = False,
) -> Vlasov1d3vHistory:
    """Integrate to `t_end` with exact synchronized output cadence `dt_sample` across coarse/fine resolutions."""
    n_samp = max(8, round(float(t_end) / float(dt_sample)))
    dt_s = float(t_end) / float(n_samp)
    n_sub = max(1, int(np.ceil(dt_s / solver.max_stable_dt())))
    dt_rk = dt_s / float(n_sub)
    return solver.run(
        c0,
        e0_phys=e0,
        b0_phys=b0,
        dt=dt_rk,
        n_steps=n_samp * n_sub,
        sample_stride=n_sub,
        electrostatic_only=electrostatic_only,
    )


def run_landau_benchmark(
    nx: int = 64,
    nh_z: int = 48,
    k_wave: float = 0.6,
    amp: float = 1.0e-5,
    t_end: float = 19.5,
    dt_sample: float = 0.025,
    backend: str = "numpy",
) -> tuple[Vlasov1d3vHistory, float, float]:
    """Run electrostatic Landau damping (`k * lambda_D = 0.6`, > 4 e-foldings) and fit `(gamma, omega_r)`."""
    lz = 2.0 * np.pi / float(k_wave)
    params = Vlasov1d3vParams(
        nx=nx,
        nh_z=nh_z,
        nh_perp=1,
        lz=lz,
        omega_pe=1.0,
        v_th_par=1.0,
        v_th_perp=1.0,
        nu_hyper=4.0,
        hyper_order=6,
    )
    solver = Vlasov1d3vSolver(params, backend=backend)
    c0 = np.zeros((1, 1, nh_z, nx), dtype=np.float64)
    c0[0, 0, 0, :] = 1.0 + float(amp) * np.cos(float(k_wave) * solver.z_grid)

    hist = _run_synchronized(solver, c0, None, None, t_end=t_end, dt_sample=dt_sample, electrostatic_only=True)
    fc_ref = solve_landau_dispersion(k_wave=k_wave, omega_pe=1.0, v_th_par=1.0)
    t4 = 4.0 / max(abs(fc_ref.gamma), 1.0e-3)
    t_start = min(3.0, 0.2 * float(t_end))
    gamma_fit, omega_fit = fit_damped_standing_mode(
        hist.times,
        hist.mode_ez_k1.imag,
        t_window=(t_start, min(float(t_end), t_start + 1.05 * t4)),
        gamma_init=fc_ref.gamma,
        omega_init=fc_ref.omega_r,
    )
    return hist, gamma_fit, omega_fit


def run_warm_whistler_benchmark(
    nx: int = 64,
    nh_z: int = 48,
    k_wave: float = 1.5,
    amp: float = 5.0e-7,
    t_end: float = 32.5,
    dt_sample: float = 0.05,
    backend: str = "numpy",
) -> tuple[Vlasov1d3vHistory, float, float]:
    """Run warm magnetized parallel Whistler (`R`-mode) evolution over > 4 e-foldings and fit `(gamma, omega_r)`."""
    lz = 2.0 * np.pi / float(k_wave)
    params = Vlasov1d3vParams(
        nx=nx,
        nh_z=nh_z,
        nh_perp=3,
        lz=lz,
        omega_pe=2.0,
        omega_ce=1.0,
        v_th_par=0.12,
        v_th_perp=0.36,
        nu_hyper=0.2,
        hyper_order=9,
    )
    solver = Vlasov1d3vSolver(params, backend=backend)

    # Initialize circularly polarized cold-Whistler R-mode seed (no Fried-Conte root used in initialization!)
    from amos_vv.exact.cold_plasma_beams import PicColdParams, whistler_state_python

    p_seed = PicColdParams(amp=amp, omega_pe=params.omega_pe, omega_ce=params.omega_ce, lx=lz)
    c0 = np.zeros((3, 3, nh_z, nx), dtype=np.float64)
    c0[0, 0, 0, :] = 1.0
    e0 = np.zeros((3, nx), dtype=np.float64)
    b0 = np.zeros((3, nx), dtype=np.float64)
    for j, z_val in enumerate(solver.z_grid):
        q_st, _j_st, v_st = whistler_state_python(0.0, 0.0, float(z_val), 0.0, p_seed)
        e0[:, j] = q_st[:3] / params.eps0
        b0[0, j] = q_st[3]
        b0[1, j] = q_st[4]
        c0[1, 0, 0, j] = v_st[0] / params.v_th_perp
        c0[0, 1, 0, j] = v_st[1] / params.v_th_perp

    hist = _run_synchronized(solver, c0, e0, b0, t_end=t_end, dt_sample=dt_sample, electrostatic_only=False)

    # Right-handed circularly polarized complex phasor B_R(k_1, t) = B_x(k_1, t) - i * B_y(k_1, t)
    b_right = hist.mode_bx_k1 - 1j * hist.mode_by_k1
    fit = fit_complex_exponential_mode(hist.times, b_right, t_window=(13.5, min(32.0, float(t_end))))
    return hist, fit.gamma, fit.omega_r


def run_thermal_weibel_benchmark(
    nx: int = 64,
    nh_z: int = 48,
    k_wave: float = 1.25,
    amp: float = 1.0e-4,
    t_end: float = 52.5,
    dt_sample: float = 0.05,
    backend: str = "numpy",
) -> tuple[Vlasov1d3vHistory, float]:
    """Run bi-Maxwellian (`v_th_perp = 0.28, v_th_par = 0.08`) thermal EM Weibel through 4+ e-foldings & saturation."""
    lz = 2.0 * np.pi / float(k_wave)
    params = Vlasov1d3vParams(
        nx=nx,
        nh_z=nh_z,
        nh_perp=3,
        lz=lz,
        omega_pe=1.0,
        omega_ce=0.0,
        v_th_par=0.08,
        v_th_perp=0.28,
        nu_hyper=0.5,
        hyper_order=9,
    )
    solver = Vlasov1d3vSolver(params, backend=backend)

    c0 = np.zeros((3, 3, nh_z, nx), dtype=np.float64)
    c0[0, 0, 0, :] = 1.0
    b0 = np.zeros((3, nx), dtype=np.float64)
    b0[1, :] = float(amp) * np.cos(float(k_wave) * solver.z_grid)
    # Magnetostatic Ampere balance J_x(0) = -(1 / mu0) dB_y/dz(0) suppressing free vacuum light-wave transient
    c0[1, 0, 0, :] = (
        (float(k_wave) * float(amp) / float(params.mu0_em))
        / (float(params.q_charge) * solver.n0 * float(params.v_th_perp))
        * np.sin(float(k_wave) * solver.z_grid)
    )

    hist = _run_synchronized(solver, c0, None, b0, t_end=t_end, dt_sample=dt_sample, electrostatic_only=False)

    # Linear 4-e-folding window: gamma_FC = 0.15893 -> 4 / 0.15893 = 25.17 -> fit over [5.0, 30.2]
    t_end_fit = min(30.2, float(t_end))
    fit = fit_complex_exponential_mode(hist.times, hist.mode_by_k1, t_window=(5.0, t_end_fit))
    return hist, fit.gamma


def write_vlasov_vault_pack(pack_dir: Path, backend: str = "numpy") -> dict[str, float]:
    """Generate and write `< 500 KB` certified `orthogonal/vlasov_landau_weibel/{data.h5,manifest.toml}` pack."""
    pdir = pack_dir.resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    h5_path = pdir / "data.h5"
    manifest_path = pdir / "manifest.toml"

    # Exact Fried-Conte kinetic dispersion roots
    fc_landau = solve_landau_dispersion(k_wave=0.6, omega_pe=1.0, v_th_par=1.0)
    fc_whistler = solve_warm_whistler_dispersion(
        k_wave=1.5,
        omega_pe=2.0,
        omega_ce=1.0,
        v_th_par=0.12,
        t_perp_over_t_par=(0.36 / 0.12) ** 2,
        c_em=1.0,
    )
    fc_weibel = solve_thermal_weibel_dispersion(
        k_wave=1.25,
        omega_pe=1.0,
        v_th_par=0.08,
        v_th_perp=0.28,
        c_em=1.0,
    )

    # Run coarse (64, 48) and fine (128, 72) resolution ladder across all three kinetic benchmarks
    lan_c, gam_lan_c, om_lan_c = run_landau_benchmark(nx=64, nh_z=48, backend=backend)
    lan_f, gam_lan_f, om_lan_f = run_landau_benchmark(nx=128, nh_z=72, backend=backend)

    whi_c, gam_whi_c, om_whi_c = run_warm_whistler_benchmark(nx=64, nh_z=48, backend=backend)
    whi_f, gam_whi_f, om_whi_f = run_warm_whistler_benchmark(nx=128, nh_z=72, backend=backend)

    wei_c, gam_wei_c = run_thermal_weibel_benchmark(nx=64, nh_z=48, backend=backend)
    wei_f, gam_wei_f = run_thermal_weibel_benchmark(nx=128, nh_z=72, backend=backend)

    # Compute spectral resolution uncertainty U_ref between (64, 48) and (128, 72)
    u_lan = float(np.max(np.abs(lan_f.electric_energy - lan_c.electric_energy))) / max(
        float(np.max(lan_f.electric_energy)), 1.0e-30
    )
    u_whi = float(np.max(np.abs(whi_f.magnetic_energy - whi_c.magnetic_energy))) / max(
        float(np.max(whi_f.magnetic_energy)), 1.0e-30
    )
    u_wei = float(np.max(np.abs(wei_f.magnetic_energy - wei_c.magnetic_energy))) / max(
        float(np.max(wei_f.magnetic_energy)), 1.0e-30
    )
    u_ref = float(max(u_lan, u_whi, u_wei))

    # Subsample stored 1-D series cleanly (every 4th recorded sample -> ~200 points, ~40 KB total HDF5!)
    sl_l = slice(None, None, 4)
    sl_w = slice(None, None, 4)
    sl_b = slice(None, None, 4)

    with h5py.File(h5_path, "w") as h5:
        # Top-level scalar observables for `vault_observable` gate assertions
        h5.create_dataset(
            "weibel_peak_b_energy", data=np.array([float(np.max(wei_f.magnetic_energy))], dtype=np.float64)
        )
        h5.create_dataset("landau_gamma_abs", data=np.array([abs(gam_lan_f)], dtype=np.float64))
        h5.create_dataset("whistler_gamma_abs", data=np.array([abs(gam_whi_f)], dtype=np.float64))
        h5.create_dataset("u_ref_max", data=np.array([u_ref], dtype=np.float64))

        # 1. Landau group
        g_l = h5.create_group("landau")
        g_l.create_dataset("time", data=lan_f.times[sl_l].astype(np.float64))
        g_l.create_dataset("electric_energy", data=lan_f.electric_energy[sl_l].astype(np.float64))
        g_l.create_dataset("kinetic_energy", data=lan_f.kinetic_energy[sl_l].astype(np.float64))
        g_l.create_dataset("total_energy", data=lan_f.total_energy[sl_l].astype(np.float64))
        g_l.create_dataset("dissipation_rate", data=np.zeros_like(lan_f.times[sl_l], dtype=np.float64))
        g_l.create_dataset("mode_ez_amp", data=(2.0 * np.abs(lan_f.mode_ez_k1[sl_l])).astype(np.float64))
        g_l.create_dataset("coarse_electric_energy", data=lan_c.electric_energy[sl_l].astype(np.float64))
        g_l.create_dataset(
            "dispersion_summary",
            data=np.array(
                [fc_landau.omega_r, fc_landau.gamma, om_lan_f, gam_lan_f, om_lan_c, gam_lan_c], dtype=np.float64
            ),
        )

        # 2. Warm Whistler group
        g_w = h5.create_group("warm_whistler")
        g_w.create_dataset("time", data=whi_f.times[sl_w].astype(np.float64))
        g_w.create_dataset("magnetic_energy", data=whi_f.magnetic_energy[sl_w].astype(np.float64))
        g_w.create_dataset("electric_energy", data=whi_f.electric_energy[sl_w].astype(np.float64))
        g_w.create_dataset("kinetic_energy", data=whi_f.kinetic_energy[sl_w].astype(np.float64))
        g_w.create_dataset("total_energy", data=whi_f.total_energy[sl_w].astype(np.float64))
        g_w.create_dataset("dissipation_rate", data=np.zeros_like(whi_f.times[sl_w], dtype=np.float64))
        b_r_f = whi_f.mode_bx_k1[sl_w] - 1j * whi_f.mode_by_k1[sl_w]
        b_r_c = whi_c.mode_bx_k1[sl_w] - 1j * whi_c.mode_by_k1[sl_w]
        g_w.create_dataset("mode_br_amp", data=(2.0 * np.abs(b_r_f)).astype(np.float64))
        g_w.create_dataset("coarse_mode_br_amp", data=(2.0 * np.abs(b_r_c)).astype(np.float64))
        g_w.create_dataset(
            "dispersion_summary",
            data=np.array(
                [fc_whistler.omega_r, fc_whistler.gamma, om_whi_f, gam_whi_f, om_whi_c, gam_whi_c],
                dtype=np.float64,
            ),
        )

        # 3. Thermal Weibel nonlinear saturation group
        g_b = h5.create_group("thermal_weibel")
        g_b.create_dataset("time", data=wei_f.times[sl_b].astype(np.float64))
        g_b.create_dataset("magnetic_energy", data=wei_f.magnetic_energy[sl_b].astype(np.float64))
        g_b.create_dataset("electric_energy", data=wei_f.electric_energy[sl_b].astype(np.float64))
        g_b.create_dataset("kinetic_energy", data=wei_f.kinetic_energy[sl_b].astype(np.float64))
        g_b.create_dataset("total_energy", data=wei_f.total_energy[sl_b].astype(np.float64))
        g_b.create_dataset("dissipation_rate", data=np.zeros_like(wei_f.times[sl_b], dtype=np.float64))
        g_b.create_dataset("mode_by_amp", data=(2.0 * np.abs(wei_f.mode_by_k1[sl_b])).astype(np.float64))
        g_b.create_dataset("t_par_eff", data=wei_f.t_par_eff[sl_b].astype(np.float64))
        g_b.create_dataset("t_perp_eff", data=wei_f.t_perp_eff[sl_b].astype(np.float64))
        g_b.create_dataset(
            "anisotropy_ratio",
            data=(wei_f.t_perp_eff[sl_b] / np.maximum(wei_f.t_par_eff[sl_b], 1.0e-30)).astype(np.float64),
        )
        g_b.create_dataset("coarse_magnetic_energy", data=wei_c.magnetic_energy[sl_b].astype(np.float64))
        g_b.create_dataset(
            "coarse_anisotropy_ratio",
            data=(wei_c.t_perp_eff[sl_b] / np.maximum(wei_c.t_par_eff[sl_b], 1.0e-30)).astype(np.float64),
        )
        g_b.create_dataset(
            "dispersion_summary",
            data=np.array([fc_weibel.gamma, gam_wei_f, gam_wei_c], dtype=np.float64),
        )

    sha_hex = hashlib.sha256(h5_path.read_bytes()).hexdigest()
    manifest_doc = {
        "pack": {
            "id": "vlasov_landau_weibel",
            "category": "orthogonal",
            "title": "1D3V Asymmetrically Weighted Fourier-Hermite Vlasov-Maxwell Pack ((64,48) vs (128,72))",
            "generator": "amos_vv.spectral.vlasov1d3v",
            "llm_wiki": "plasma-propulsion-simulation/methods/vlasov-maxwell-continuum",
            "u_ref": u_ref,
            "max_size_kb": 250.0,
            "sha256_h5": sha_hex,
        },
        "physics_checks": [
            {"kind": "monotonic_increasing", "dataset": "landau/time"},
            {"kind": "monotonic_increasing", "dataset": "warm_whistler/time"},
            {"kind": "monotonic_increasing", "dataset": "thermal_weibel/time"},
            {"kind": "positive_definite", "dataset": "thermal_weibel/total_energy", "min_value": 1.0e-3},
            {"kind": "positive_definite", "dataset": "thermal_weibel/anisotropy_ratio", "min_value": 1.0},
            {
                "kind": "energy_balance",
                "time": "landau/time",
                "total_energy": "landau/total_energy",
                "dissipation_rate": "landau/dissipation_rate",
                "tolerance": 1.0e-11,
            },
            {
                "kind": "energy_balance",
                "time": "warm_whistler/time",
                "total_energy": "warm_whistler/total_energy",
                "dissipation_rate": "warm_whistler/dissipation_rate",
                "tolerance": 1.0e-11,
            },
            {
                "kind": "energy_balance",
                "time": "thermal_weibel/time",
                "total_energy": "thermal_weibel/total_energy",
                "dissipation_rate": "thermal_weibel/dissipation_rate",
                "tolerance": 1.0e-11,
            },
        ],
    }
    manifest_path.write_text(tomli_w.dumps(manifest_doc), encoding="utf-8")

    return {
        "u_ref": u_ref,
        "u_lan": u_lan,
        "u_whi": u_whi,
        "u_wei": u_wei,
        "err_gamma_landau": abs(gam_lan_f - fc_landau.gamma),
        "err_gamma_whistler": abs(gam_whi_f - fc_whistler.gamma),
        "err_gamma_weibel": abs(gam_wei_f - fc_weibel.gamma),
        "max_charge_drift": max(lan_f.max_charge_drift, whi_f.max_charge_drift, wei_f.max_charge_drift),
        "max_energy_drift": max(lan_f.max_rel_energy_drift, whi_f.max_rel_energy_drift, wei_f.max_rel_energy_drift),
        "size_bytes": float(h5_path.stat().st_size),
    }
