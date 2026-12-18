"""Strict-FP64 `2/3`-dealiased 3-D Fourier pseudo-spectral compressible visco-resistive-conductive MHD solver."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
from scipy.fft import irfftn as scipy_irfftn
from scipy.fft import rfftn as scipy_rfftn

from amos_vv.codegen.mms_ns_periodic import VISC_CONSTANT, VISC_POWER, VISC_SUTHERLAND
from amos_vv.exceptions import AmosError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_BUDGET_KEYS: tuple[str, ...] = ("e_kin", "e_mag", "eps_s", "eps_d", "eps_eta")


def _pairwise_mean_fp64(arr: Any) -> float:
    """Compute volume mean in strict `float64` using C-level SIMD pairwise cascade summation."""
    return float(arr.sum(dtype=np.float64)) / float(arr.size)


@dataclass(frozen=True)
class Mhd3dParams:
    """Physical and domain parameters for 3-D periodic compressible visco-resistive-conductive MHD."""

    gamma: float = 5.0 / 3.0
    r_gas: float = 1.0
    mu0_visc: float = 4.0e-3
    zeta_bulk: float = 0.0
    prandtl: float = 0.71
    eta_mhd: float = 4.0e-3
    visc_law: int = VISC_CONSTANT
    t_ref: float = 1.0
    s_suth: float = 0.3686
    visc_exp: float = 0.75
    lx: float = 2.0 * np.pi
    ly: float = 2.0 * np.pi
    lz: float = 2.0 * np.pi


@dataclass(frozen=True)
class Mhd3dBudgets:
    """Instantaneous volume-averaged compressible MHD turbulence budgets and 3-D shell spectra."""

    time: float
    e_kin: float
    e_mag: float
    e_int: float
    e_tot: float
    eps_s: float
    eps_d: float
    eps_visc_total: float
    p_dilatation: float
    eps_eta: float
    max_k_dot_bhat: float
    k_shells: np.ndarray
    spectrum_kin: np.ndarray
    spectrum_mag: np.ndarray


@dataclass(frozen=True)
class Mhd3dHistory:
    """Time-integrated 3-D spectral MHD run history and RK4-integrated budget conservation diagnostics."""

    times: np.ndarray
    e_kin: np.ndarray
    e_mag: np.ndarray
    e_int: np.ndarray
    e_tot: np.ndarray
    e_eff_mech: np.ndarray
    eps_s: np.ndarray
    eps_d: np.ndarray
    eps_visc_total: np.ndarray
    p_dilatation: np.ndarray
    eps_eta: np.ndarray
    cum_p_dilatation: np.ndarray
    cum_total_dissipation: np.ndarray
    max_k_dot_bhat: float
    total_energy_rel_drift: float
    mech_energy_balance_rel_err: float
    k_shells: np.ndarray
    final_spectrum_kin: np.ndarray
    final_spectrum_mag: np.ndarray
    final_state: np.ndarray


class _BackendAdapter:
    """Dispatch `xp` array and L3-cache-friendly 3-D half-complex FFT calls across `NumPy`/`SciPy` and `CuPy`."""

    def __init__(self, backend: str = "auto") -> None:
        choice = backend.lower().strip()
        if choice not in {"auto", "numpy", "cupy"}:
            msg = f"Unsupported spectral backend {backend!r}; expected 'auto', 'numpy', or 'cupy'"
            raise ValueError(msg)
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

    def asarray(self, arr: Any) -> Any:
        return self.xp.asarray(arr, dtype=self.xp.float64)

    def to_numpy(self, arr: Any) -> np.ndarray:
        if self.use_cupy:
            return np.asarray(self.xp.asnumpy(arr), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    def to_numpy_complex(self, arr: Any) -> np.ndarray:
        if self.use_cupy:
            return np.asarray(self.xp.asnumpy(arr), dtype=np.complex128)
        return np.asarray(arr, dtype=np.complex128)

    def rfftn3(self, arr: Any, overwrite_x: bool = False) -> Any:
        if self.use_cupy:
            return self.xp.fft.rfftn(arr)
        return scipy_rfftn(arr, workers=-1, overwrite_x=overwrite_x)

    def irfftn3(self, arr_hat: Any, shape_3d: tuple[int, int, int], overwrite_x: bool = False) -> Any:
        if self.use_cupy:
            return self.xp.fft.irfftn(arr_hat, s=shape_3d)
        return scipy_irfftn(arr_hat, s=shape_3d, workers=-1, overwrite_x=overwrite_x)


class SpectralMhd3dSolver:
    """Strict-FP64 `2/3`-dealiased 3-D Fourier pseudo-spectral compressible visco-resistive-conductive MHD solver."""

    def __init__(
        self,
        nx: int,
        ny: int | None = None,
        nz: int | None = None,
        params: Mhd3dParams | None = None,
        backend: str = "auto",
        dealias: bool = True,
        cpu_threads: int = 8,
    ) -> None:
        self.nx = int(nx)
        self.ny = int(ny if ny is not None else nx)
        self.nz = int(nz if nz is not None else nx)
        if min(self.nx, self.ny, self.nz) < 8:
            msg = f"Spectral grid dimensions must be >= 8, got {(self.nx, self.ny, self.nz)}"
            raise ValueError(msg)
        self.shape_3d = (self.nx, self.ny, self.nz)
        self.shape_hat = (self.nx, self.ny, self.nz // 2 + 1)
        self.params = params if params is not None else Mhd3dParams()
        self.bk = _BackendAdapter(backend=backend)
        self.dealias = dealias

        xp = self.bk.xp
        nx_i = np.fft.fftfreq(self.nx, d=1.0 / self.nx)
        ny_i = np.fft.fftfreq(self.ny, d=1.0 / self.ny)
        nz_i = np.fft.rfftfreq(self.nz, d=1.0 / self.nz)
        n1, n2, n3 = np.meshgrid(nx_i, ny_i, nz_i, indexing="ij")

        kx_np = (2.0 * np.pi / self.params.lx) * n1
        ky_np = (2.0 * np.pi / self.params.ly) * n2
        kz_np = (2.0 * np.pi / self.params.lz) * n3

        if dealias:
            c1 = self.nx // 3
            c2 = self.ny // 3
            c3 = self.nz // 3
            mask_np = ((np.abs(n1) <= c1) & (np.abs(n2) <= c2) & (np.abs(n3) <= c3)).astype(np.float64)
        else:
            mask_np = np.ones_like(kx_np, dtype=np.float64)
            if self.nx % 2 == 0:
                mask_np[self.nx // 2, :, :] = 0.0
            if self.ny % 2 == 0:
                mask_np[:, self.ny // 2, :] = 0.0
            if self.nz % 2 == 0:
                mask_np[:, :, self.nz // 2] = 0.0

        kx_m = kx_np * mask_np
        ky_m = ky_np * mask_np
        kz_m = kz_np * mask_np
        k2_m = kx_m * kx_m + ky_m * ky_m + kz_m * kz_m
        inv_k2_m = np.where(k2_m > 0.0, 1.0 / np.where(k2_m > 0.0, k2_m, 1.0), 0.0) * mask_np
        self.k_max_retained = float(np.sqrt(np.max(k2_m)))

        self.mask = xp.asarray(mask_np, dtype=xp.float64)
        self.kx = xp.asarray(kx_m, dtype=xp.float64)
        self.ky = xp.asarray(ky_m, dtype=xp.float64)
        self.kz = xp.asarray(kz_m, dtype=xp.float64)
        self.ikx = xp.asarray(1j * kx_m, dtype=xp.complex128)
        self.iky = xp.asarray(1j * ky_m, dtype=xp.complex128)
        self.ikz = xp.asarray(1j * kz_m, dtype=xp.complex128)
        self.k2 = xp.asarray(k2_m, dtype=xp.float64)
        self.inv_k2 = xp.asarray(inv_k2_m, dtype=xp.float64)

        x1 = np.linspace(0.0, self.params.lx, self.nx, endpoint=False, dtype=np.float64)
        y1 = np.linspace(0.0, self.params.ly, self.ny, endpoint=False, dtype=np.float64)
        z1 = np.linspace(0.0, self.params.lz, self.nz, endpoint=False, dtype=np.float64)
        self.x_grid, self.y_grid, self.z_grid = np.meshgrid(x1, y1, z1, indexing="ij")

        k0_fund = 2.0 * np.pi / max(self.params.lx, self.params.ly, self.params.lz)
        kmag_norm = np.sqrt(kx_np * kx_np + ky_np * ky_np + kz_np * kz_np) / k0_fund
        self._shell_idx = np.floor(kmag_norm + 0.5).astype(np.int64)
        self._k_max_shell = max(1, min(self.nx, self.ny, self.nz) // 3)
        self.k_shells = np.arange(1, self._k_max_shell + 1, dtype=np.float64)
        rfft_w = np.full(nz_i.size, 2.0, dtype=np.float64)
        rfft_w[0] = 1.0
        if self.nz % 2 == 0:
            rfft_w[-1] = 1.0
        self._rfft_weights = rfft_w[None, None, :] / (2.0 * float(self.nx * self.ny * self.nz) ** 2)

        self._use_slab_threads = (not self.bk.use_cupy) and self.nx >= 64 and cpu_threads > 1
        self._n_threads = min(int(cpu_threads), self.nx) if self._use_slab_threads else 1
        self._slab_slices: tuple[slice, ...] = tuple(
            slice(i * self.nx // self._n_threads, (i + 1) * self.nx // self._n_threads) for i in range(self._n_threads)
        )
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self._n_threads) if self._use_slab_threads else None
        )
        self._cpu_scratch: dict[str, np.ndarray] = {}
        if self._use_slab_threads:
            for key in (
                "u",
                "v",
                "w",
                "p_gas",
                "temp",
                "fpxx",
                "fpyy",
                "fpzz",
                "fpxy",
                "fpxz",
                "fpyz",
                "fex",
                "fey",
                "fez",
                "eix",
                "eiy",
                "eiz",
            ):
                self._cpu_scratch[key] = np.empty(self.shape_3d, dtype=np.float64)

    def estimate_stable_dt(self, q_phys: np.ndarray, cfl: float = 0.60) -> float:
        """Estimate classical RK4 hyperbolic + parabolic stable time step on the dealiased grid."""
        p = self.params
        rho = np.asarray(q_phys[0], dtype=np.float64)
        u = np.asarray(q_phys[1], dtype=np.float64) / rho
        v = np.asarray(q_phys[2], dtype=np.float64) / rho
        w = np.asarray(q_phys[3], dtype=np.float64) / rho
        re = np.asarray(q_phys[4], dtype=np.float64)
        bx, by, bz = q_phys[5], q_phys[6], q_phys[7]
        b2 = bx * bx + by * by + bz * bz
        p_gas = (p.gamma - 1.0) * (re - 0.5 * rho * (u * u + v * v + w * w) - 0.5 * b2)
        cs2 = np.maximum(p.gamma * p_gas / rho, 1.0e-12)
        ca2 = b2 / rho
        cf = np.sqrt(cs2 + ca2)
        umag = np.sqrt(u * u + v * v + w * w)
        lam_hyp = float(np.max(umag + cf))
        dt_hyp = (2.828 * float(cfl)) / max(self.k_max_retained * lam_hyp, 1.0e-12)

        rho_min = max(float(np.min(rho)), 1.0e-12)
        diff_max = max(
            ((4.0 / 3.0) * p.mu0_visc + p.zeta_bulk) / rho_min,
            (p.gamma * p.mu0_visc / p.prandtl) / rho_min,
            p.eta_mhd,
        )
        dt_par = (2.785 * float(cfl)) / max((self.k_max_retained**2) * diff_max, 1.0e-12)
        return min(dt_hyp, dt_par)

    def _viscosity_xp(self, temp: Any) -> Any:
        p = self.params
        xp = self.bk.xp
        if p.visc_law == VISC_SUTHERLAND:
            tr = temp / p.t_ref
            return p.mu0_visc * (tr * xp.sqrt(tr)) * ((p.t_ref + p.s_suth) / (temp + p.s_suth))
        if p.visc_law == VISC_POWER:
            return p.mu0_visc * ((temp / p.t_ref) ** p.visc_exp)
        return p.mu0_visc

    def project_div_free_hat(self, bx_h: Any, by_h: Any, bz_h: Any) -> tuple[Any, Any, Any]:
        """Apply exact Leray-Helmholtz solenoidal projection `B_hat <- B_hat - (k . B_hat / |k|^2) k`."""
        fac = (self.kx * bx_h + self.ky * by_h + self.kz * bz_h) * self.inv_k2
        return (
            (bx_h - fac * self.kx) * self.mask,
            (by_h - fac * self.ky) * self.mask,
            (bz_h - fac * self.kz) * self.mask,
        )

    def max_div_b_hat(self, q_hat: Any) -> float:
        """Return `max_k |k . B_hat(k)| / N_pts` in Fourier space."""
        n_pts = float(self.nx * self.ny * self.nz)
        k_dot_b = (self.kx * q_hat[5] + self.ky * q_hat[6] + self.kz * q_hat[7]) / n_pts
        arr = self.bk.to_numpy_complex(k_dot_b)
        return float(np.max(np.abs(arr)))

    def state_to_hat(self, q_phys: np.ndarray) -> Any:
        """Transform physical `(8, nx, ny, nz)` conservative state to dealiased solenoidal Fourier state."""
        xp = self.bk.xp
        q_hat = xp.empty((8, *self.shape_hat), dtype=xp.complex128)
        for m in range(8):
            q_hat[m] = self.bk.rfftn3(self.bk.asarray(q_phys[m])) * self.mask
        q_hat[5], q_hat[6], q_hat[7] = self.project_div_free_hat(q_hat[5], q_hat[6], q_hat[7])
        return q_hat

    def hat_to_state(self, q_hat: Any) -> np.ndarray:
        """Transform Fourier state `q_hat` back to physical `float64` `(8, nx, ny, nz)` array."""
        out = np.empty((8, *self.shape_3d), dtype=np.float64)
        for m in range(8):
            out[m] = self.bk.to_numpy(self.bk.irfftn3(q_hat[m] * self.mask, self.shape_3d))
        return out

    def _rhs_and_rates_slab_cpu(
        self,
        t: float,
        q_hat: np.ndarray,
        source_hat_fn: Callable[[float], Any] | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """L3-cache-resident multi-threaded slab evaluator for large `NumPy` grids (`nx >= 64`)."""
        assert self._pool is not None
        p = self.params
        cp_gas = p.gamma * p.r_gas / (p.gamma - 1.0)
        ikx, iky, ikz = self.ikx, self.iky, self.ikz
        s3d = self.shape_3d
        sc = self._cpu_scratch
        slices = self._slab_slices

        bx_h, by_h, bz_h = q_hat[5], q_hat[6], q_hat[7]
        rho = self.bk.irfftn3(q_hat[0], s3d, overwrite_x=False)
        ru = self.bk.irfftn3(q_hat[1], s3d, overwrite_x=False)
        rv = self.bk.irfftn3(q_hat[2], s3d, overwrite_x=False)
        rw = self.bk.irfftn3(q_hat[3], s3d, overwrite_x=False)
        re = self.bk.irfftn3(q_hat[4], s3d, overwrite_x=False)
        bx = self.bk.irfftn3(bx_h, s3d, overwrite_x=False)
        by = self.bk.irfftn3(by_h, s3d, overwrite_x=False)
        bz = self.bk.irfftn3(bz_h, s3d, overwrite_x=False)

        jx = self.bk.irfftn3(iky * bz_h - ikz * by_h, s3d, overwrite_x=True)
        jy = self.bk.irfftn3(ikz * bx_h - ikx * bz_h, s3d, overwrite_x=True)
        jz = self.bk.irfftn3(ikx * by_h - iky * bx_h, s3d, overwrite_x=True)

        u, v, w = sc["u"], sc["v"], sc["w"]
        p_gas, temp = sc["p_gas"], sc["temp"]

        def _prim_slab(sl: slice) -> None:
            inv_r = 1.0 / rho[sl]
            uu = ru[sl] * inv_r
            vv = rv[sl] * inv_r
            ww = rw[sl] * inv_r
            u[sl] = uu
            v[sl] = vv
            w[sl] = ww
            pb = 0.5 * (bx[sl] * bx[sl] + by[sl] * by[sl] + bz[sl] * bz[sl])
            pg = (p.gamma - 1.0) * (re[sl] - 0.5 * rho[sl] * (uu * uu + vv * vv + ww * ww) - pb)
            p_gas[sl] = pg
            temp[sl] = pg * inv_r / p.r_gas

        list(self._pool.map(_prim_slab, slices))

        u_h = self.bk.rfftn3(u, overwrite_x=False)
        v_h = self.bk.rfftn3(v, overwrite_x=False)
        w_h = self.bk.rfftn3(w, overwrite_x=False)
        t_h = self.bk.rfftn3(temp, overwrite_x=False)

        ux = self.bk.irfftn3(ikx * u_h, s3d, overwrite_x=True)
        vy = self.bk.irfftn3(iky * v_h, s3d, overwrite_x=True)
        wz = self.bk.irfftn3(ikz * w_h, s3d, overwrite_x=True)
        uy_vx = self.bk.irfftn3(iky * u_h + ikx * v_h, s3d, overwrite_x=True)
        uz_wx = self.bk.irfftn3(ikz * u_h + ikx * w_h, s3d, overwrite_x=True)
        vz_wy = self.bk.irfftn3(ikz * v_h + iky * w_h, s3d, overwrite_x=True)

        tx_arr: np.ndarray | None = None
        ty_arr: np.ndarray | None = None
        tz_arr: np.ndarray | None = None
        if p.visc_law != VISC_CONSTANT:
            tx_arr = self.bk.irfftn3(ikx * t_h, s3d, overwrite_x=True)
            ty_arr = self.bk.irfftn3(iky * t_h, s3d, overwrite_x=True)
            tz_arr = self.bk.irfftn3(ikz * t_h, s3d, overwrite_x=True)

        fpxx, fpyy, fpzz = sc["fpxx"], sc["fpyy"], sc["fpzz"]
        fpxy, fpxz, fpyz = sc["fpxy"], sc["fpxz"], sc["fpyz"]
        fex, fey, fez = sc["fex"], sc["fey"], sc["fez"]
        eix, eiy, eiz = sc["eix"], sc["eiy"], sc["eiz"]

        def _flux_slab(sl: slice) -> tuple[float, float]:
            uxs, vys, wzs = ux[sl], vy[sl], wz[sl]
            uyvxs, uzwxs, vzwys = uy_vx[sl], uz_wx[sl], vz_wy[sl]
            div_u = uxs + vys + wzs
            mu = self._viscosity_xp(temp[sl])
            dsh = (p.zeta_bulk - (2.0 / 3.0) * mu) * div_u
            txx = 2.0 * mu * uxs + dsh
            tyy = 2.0 * mu * vys + dsh
            tzz = 2.0 * mu * wzs + dsh
            txy = mu * uyvxs
            txz = mu * uzwxs
            tyz = mu * vzwys

            us, vs, ws = u[sl], v[sl], w[sl]
            bxs, bys, bzs = bx[sl], by[sl], bz[sl]
            jxs, jys, jzs = jx[sl], jy[sl], jz[sl]
            pgs = p_gas[sl]
            pts = pgs + 0.5 * (bxs * bxs + bys * bys + bzs * bzs)

            pd_sum = float((pgs * div_u).sum(dtype=np.float64))
            ds_sum = float(
                (
                    txx * uxs
                    + tyy * vys
                    + tzz * wzs
                    + txy * uyvxs
                    + txz * uzwxs
                    + tyz * vzwys
                    + p.eta_mhd * (jxs * jxs + jys * jys + jzs * jzs)
                ).sum(dtype=np.float64)
            )

            fpxx[sl] = ru[sl] * us + pts - bxs * bxs - txx
            fpyy[sl] = rv[sl] * vs + pts - bys * bys - tyy
            fpzz[sl] = rw[sl] * ws + pts - bzs * bzs - tzz
            fpxy[sl] = ru[sl] * vs - bxs * bys - txy
            fpxz[sl] = ru[sl] * ws - bxs * bzs - txz
            fpyz[sl] = rv[sl] * ws - bys * bzs - tyz

            htot = re[sl] + pts
            ub = us * bxs + vs * bys + ws * bzs
            fx_e = htot * us - ub * bxs - (us * txx + vs * txy + ws * txz) + p.eta_mhd * (jys * bzs - jzs * bys)
            fy_e = htot * vs - ub * bys - (us * txy + vs * tyy + ws * tyz) + p.eta_mhd * (jzs * bxs - jxs * bzs)
            fz_e = htot * ws - ub * bzs - (us * txz + vs * tyz + ws * tzz) + p.eta_mhd * (jxs * bys - jys * bxs)
            if tx_arr is not None and ty_arr is not None and tz_arr is not None:
                kap = mu * (cp_gas / p.prandtl)
                fx_e = fx_e - kap * tx_arr[sl]
                fy_e = fy_e - kap * ty_arr[sl]
                fz_e = fz_e - kap * tz_arr[sl]
            fex[sl] = fx_e
            fey[sl] = fy_e
            fez[sl] = fz_e

            eix[sl] = ws * bys - vs * bzs
            eiy[sl] = us * bzs - ws * bxs
            eiz[sl] = vs * bxs - us * bys
            return pd_sum, ds_sum

        sums = list(self._pool.map(_flux_slab, slices))
        n_pts = float(rho.size)
        p_dil_mean = sum(x[0] for x in sums) / n_pts
        diss_mean = sum(x[1] for x in sums) / n_pts

        f_pxx_h = self.bk.rfftn3(fpxx, overwrite_x=True)
        f_pyy_h = self.bk.rfftn3(fpyy, overwrite_x=True)
        f_pzz_h = self.bk.rfftn3(fpzz, overwrite_x=True)
        f_pxy_h = self.bk.rfftn3(fpxy, overwrite_x=True)
        f_pxz_h = self.bk.rfftn3(fpxz, overwrite_x=True)
        f_pyz_h = self.bk.rfftn3(fpyz, overwrite_x=True)
        f_ex_h = self.bk.rfftn3(fex, overwrite_x=True)
        f_ey_h = self.bk.rfftn3(fey, overwrite_x=True)
        f_ez_h = self.bk.rfftn3(fez, overwrite_x=True)
        eix_h = self.bk.rfftn3(eix, overwrite_x=True)
        eiy_h = self.bk.rfftn3(eiy, overwrite_x=True)
        eiz_h = self.bk.rfftn3(eiz, overwrite_x=True)

        kap_const = p.mu0_visc * (cp_gas / p.prandtl) if p.visc_law == VISC_CONSTANT else 0.0
        dq_dt = np.empty_like(q_hat)

        def _fourier_slab(sl: slice) -> None:
            ikxs, ikys, ikzs = ikx[sl], iky[sl], ikz[sl]
            k2s = self.k2[sl]
            dq_dt[0, sl] = -(ikxs * q_hat[1, sl] + ikys * q_hat[2, sl] + ikzs * q_hat[3, sl])
            dq_dt[1, sl] = -(ikxs * f_pxx_h[sl] + ikys * f_pxy_h[sl] + ikzs * f_pxz_h[sl])
            dq_dt[2, sl] = -(ikxs * f_pxy_h[sl] + ikys * f_pyy_h[sl] + ikzs * f_pyz_h[sl])
            dq_dt[3, sl] = -(ikxs * f_pxz_h[sl] + ikys * f_pyz_h[sl] + ikzs * f_pzz_h[sl])
            dq_dt[4, sl] = -(ikxs * f_ex_h[sl] + ikys * f_ey_h[sl] + ikzs * f_ez_h[sl]) - kap_const * k2s * t_h[sl]
            dbx = -(ikys * eiz_h[sl] - ikzs * eiy_h[sl]) - p.eta_mhd * k2s * bx_h[sl]
            dby = -(ikzs * eix_h[sl] - ikxs * eiz_h[sl]) - p.eta_mhd * k2s * by_h[sl]
            dbz = -(ikxs * eiy_h[sl] - ikys * eix_h[sl]) - p.eta_mhd * k2s * bz_h[sl]
            fac = (self.kx[sl] * dbx + self.ky[sl] * dby + self.kz[sl] * dbz) * self.inv_k2[sl]
            dq_dt[5, sl] = dbx - fac * self.kx[sl]
            dq_dt[6, sl] = dby - fac * self.ky[sl]
            dq_dt[7, sl] = dbz - fac * self.kz[sl]

        list(self._pool.map(_fourier_slab, slices))
        if source_hat_fn is not None:
            dq_dt = dq_dt + source_hat_fn(t) * self.mask[None, ...]
        return dq_dt, p_dil_mean, diss_mean

    def _rhs_and_rates(
        self,
        t: float,
        q_hat: Any,
        source_hat_fn: Callable[[float], Any] | None = None,
    ) -> tuple[Any, float, float]:
        """Evaluate `-i k . F_hat(Q)` plus `(p_dilatation_mean, total_dissipation_mean)` across `NumPy`/`CuPy`."""
        if self._use_slab_threads:
            return self._rhs_and_rates_slab_cpu(t, q_hat, source_hat_fn)

        xp = self.bk.xp
        p = self.params
        cp_gas = p.gamma * p.r_gas / (p.gamma - 1.0)
        ikx, iky, ikz = self.ikx, self.iky, self.ikz
        s3d = self.shape_3d

        bx_h, by_h, bz_h = self.project_div_free_hat(q_hat[5], q_hat[6], q_hat[7])
        rho = self.bk.irfftn3(q_hat[0] * self.mask, s3d)
        ru = self.bk.irfftn3(q_hat[1] * self.mask, s3d)
        rv = self.bk.irfftn3(q_hat[2] * self.mask, s3d)
        rw = self.bk.irfftn3(q_hat[3] * self.mask, s3d)
        re = self.bk.irfftn3(q_hat[4] * self.mask, s3d)
        bx = self.bk.irfftn3(bx_h, s3d)
        by = self.bk.irfftn3(by_h, s3d)
        bz = self.bk.irfftn3(bz_h, s3d)

        jx = self.bk.irfftn3(iky * bz_h - ikz * by_h, s3d)
        jy = self.bk.irfftn3(ikz * bx_h - ikx * bz_h, s3d)
        jz = self.bk.irfftn3(ikx * by_h - iky * bx_h, s3d)

        inv_rho = 1.0 / rho
        u = ru * inv_rho
        v = rv * inv_rho
        w = rw * inv_rho
        b2 = bx * bx + by * by + bz * bz
        pb = 0.5 * b2
        p_gas = (p.gamma - 1.0) * (re - 0.5 * rho * (u * u + v * v + w * w) - pb)
        temp = p_gas * inv_rho / p.r_gas
        pt = p_gas + pb

        u_h = self.bk.rfftn3(u) * self.mask
        v_h = self.bk.rfftn3(v) * self.mask
        w_h = self.bk.rfftn3(w) * self.mask
        t_h = self.bk.rfftn3(temp) * self.mask

        ux = self.bk.irfftn3(ikx * u_h, s3d)
        vy = self.bk.irfftn3(iky * v_h, s3d)
        wz = self.bk.irfftn3(ikz * w_h, s3d)
        uy_vx = self.bk.irfftn3(iky * u_h + ikx * v_h, s3d)
        uz_wx = self.bk.irfftn3(ikz * u_h + ikx * w_h, s3d)
        vz_wy = self.bk.irfftn3(ikz * v_h + iky * w_h, s3d)

        div_u = ux + vy + wz
        mu = self._viscosity_xp(temp)
        diag_shift = (p.zeta_bulk - (2.0 / 3.0) * mu) * div_u

        tau_xx = 2.0 * mu * ux + diag_shift
        tau_yy = 2.0 * mu * vy + diag_shift
        tau_zz = 2.0 * mu * wz + diag_shift
        tau_xy = mu * uy_vx
        tau_xz = mu * uz_wx
        tau_yz = mu * vz_wy

        eps_v_field = tau_xx * ux + tau_yy * vy + tau_zz * wz + tau_xy * uy_vx + tau_xz * uz_wx + tau_yz * vz_wy
        eps_eta_field = p.eta_mhd * (jx * jx + jy * jy + jz * jz)
        p_dil_mean = _pairwise_mean_fp64(p_gas * div_u)
        diss_mean = _pairwise_mean_fp64(eps_v_field + eps_eta_field)

        ub = u * bx + v * by + w * bz
        f_pxx = self.bk.rfftn3(ru * u + pt - bx * bx - tau_xx) * self.mask
        f_pyy = self.bk.rfftn3(rv * v + pt - by * by - tau_yy) * self.mask
        f_pzz = self.bk.rfftn3(rw * w + pt - bz * bz - tau_zz) * self.mask
        f_pxy = self.bk.rfftn3(ru * v - bx * by - tau_xy) * self.mask
        f_pxz = self.bk.rfftn3(ru * w - bx * bz - tau_xz) * self.mask
        f_pyz = self.bk.rfftn3(rv * w - by * bz - tau_yz) * self.mask

        fe_x = (re + pt) * u - ub * bx - (u * tau_xx + v * tau_xy + w * tau_xz) + p.eta_mhd * (jy * bz - jz * by)
        fe_y = (re + pt) * v - ub * by - (u * tau_xy + v * tau_yy + w * tau_yz) + p.eta_mhd * (jz * bx - jx * bz)
        fe_z = (re + pt) * w - ub * bz - (u * tau_xz + v * tau_yz + w * tau_zz) + p.eta_mhd * (jx * by - jy * bx)

        if p.visc_law == VISC_CONSTANT:
            kap_const = p.mu0_visc * (cp_gas / p.prandtl)
            cond_rhs_hat = -kap_const * self.k2 * t_h
        else:
            kap = mu * (cp_gas / p.prandtl)
            fe_x = fe_x - kap * self.bk.irfftn3(ikx * t_h, s3d)
            fe_y = fe_y - kap * self.bk.irfftn3(iky * t_h, s3d)
            fe_z = fe_z - kap * self.bk.irfftn3(ikz * t_h, s3d)
            cond_rhs_hat = 0.0

        f_ex = self.bk.rfftn3(fe_x) * self.mask
        f_ey = self.bk.rfftn3(fe_y) * self.mask
        f_ez = self.bk.rfftn3(fe_z) * self.mask

        eind_x_h = self.bk.rfftn3(-(v * bz - w * by)) * self.mask
        eind_y_h = self.bk.rfftn3(-(w * bx - u * bz)) * self.mask
        eind_z_h = self.bk.rfftn3(-(u * by - v * bx)) * self.mask

        dq_dt = xp.empty_like(q_hat)
        dq_dt[0] = -(ikx * (q_hat[1] * self.mask) + iky * (q_hat[2] * self.mask) + ikz * (q_hat[3] * self.mask))
        dq_dt[1] = -(ikx * f_pxx + iky * f_pxy + ikz * f_pxz)
        dq_dt[2] = -(ikx * f_pxy + iky * f_pyy + ikz * f_pyz)
        dq_dt[3] = -(ikx * f_pxz + iky * f_pyz + ikz * f_pzz)
        dq_dt[4] = -(ikx * f_ex + iky * f_ey + ikz * f_ez) + cond_rhs_hat

        dbx = -(iky * eind_z_h - ikz * eind_y_h) - p.eta_mhd * self.k2 * bx_h
        dby = -(ikz * eind_x_h - ikx * eind_z_h) - p.eta_mhd * self.k2 * by_h
        dbz = -(ikx * eind_y_h - iky * eind_x_h) - p.eta_mhd * self.k2 * bz_h
        dq_dt[5], dq_dt[6], dq_dt[7] = self.project_div_free_hat(dbx, dby, dbz)

        if source_hat_fn is not None:
            dq_dt = dq_dt + source_hat_fn(t) * self.mask[None, ...]
        return dq_dt, p_dil_mean, diss_mean

    def compute_budgets(self, t: float, q_hat: Any) -> Mhd3dBudgets:
        """Compute exact spectral volume-averaged budgets and 3-D isotropic shell spectra `E_{K,M}(k)`."""
        xp = self.bk.xp
        p = self.params
        ikx, iky, ikz = self.ikx, self.iky, self.ikz
        s3d = self.shape_3d

        bx_h, by_h, bz_h = self.project_div_free_hat(q_hat[5], q_hat[6], q_hat[7])
        q_clean = q_hat * self.mask[None, ...]
        q_clean[5], q_clean[6], q_clean[7] = bx_h, by_h, bz_h
        max_div = self.max_div_b_hat(q_clean)

        rho = self.bk.irfftn3(q_clean[0], s3d)
        ru = self.bk.irfftn3(q_clean[1], s3d)
        rv = self.bk.irfftn3(q_clean[2], s3d)
        rw = self.bk.irfftn3(q_clean[3], s3d)
        re = self.bk.irfftn3(q_clean[4], s3d)
        bx = self.bk.irfftn3(bx_h, s3d)
        by = self.bk.irfftn3(by_h, s3d)
        bz = self.bk.irfftn3(bz_h, s3d)
        jx = self.bk.irfftn3(iky * bz_h - ikz * by_h, s3d)
        jy = self.bk.irfftn3(ikz * bx_h - ikx * bz_h, s3d)
        jz = self.bk.irfftn3(ikx * by_h - iky * bx_h, s3d)

        inv_rho = 1.0 / rho
        u, v, w = ru * inv_rho, rv * inv_rho, rw * inv_rho
        u2 = u * u + v * v + w * w
        b2 = bx * bx + by * by + bz * bz
        p_gas = (p.gamma - 1.0) * (re - 0.5 * rho * u2 - 0.5 * b2)
        temp = p_gas * inv_rho / p.r_gas
        mu = self._viscosity_xp(temp)

        u_h = self.bk.rfftn3(u) * self.mask
        v_h = self.bk.rfftn3(v) * self.mask
        w_h = self.bk.rfftn3(w) * self.mask

        wx = self.bk.irfftn3(iky * w_h - ikz * v_h, s3d)
        wy = self.bk.irfftn3(ikz * u_h - ikx * w_h, s3d)
        wz = self.bk.irfftn3(ikx * v_h - iky * u_h, s3d)
        ux = self.bk.irfftn3(ikx * u_h, s3d)
        vy = self.bk.irfftn3(iky * v_h, s3d)
        uz_z = self.bk.irfftn3(ikz * w_h, s3d)
        uy_vx = self.bk.irfftn3(iky * u_h + ikx * v_h, s3d)
        uz_wx = self.bk.irfftn3(ikz * u_h + ikx * w_h, s3d)
        vz_wy = self.bk.irfftn3(ikz * v_h + iky * w_h, s3d)

        theta = ux + vy + uz_z
        w_sq = wx * wx + wy * wy + wz * wz
        diag_shift = (p.zeta_bulk - (2.0 / 3.0) * mu) * theta
        eps_visc_tot = _pairwise_mean_fp64(
            (2.0 * mu * ux + diag_shift) * ux
            + (2.0 * mu * vy + diag_shift) * vy
            + (2.0 * mu * uz_z + diag_shift) * uz_z
            + mu * (uy_vx * uy_vx + uz_wx * uz_wx + vz_wy * vz_wy)
        )

        e_kin = _pairwise_mean_fp64(0.5 * rho * u2)
        e_mag = _pairwise_mean_fp64(0.5 * b2)
        e_int = _pairwise_mean_fp64(p_gas / (p.gamma - 1.0))
        e_tot = _pairwise_mean_fp64(re)
        eps_s = _pairwise_mean_fp64(mu * w_sq)
        eps_d = _pairwise_mean_fp64(((4.0 / 3.0) * mu + p.zeta_bulk) * (theta * theta))
        p_dil = _pairwise_mean_fp64(p_gas * theta)
        eps_eta = _pairwise_mean_fp64(p.eta_mhd * (jx * jx + jy * jy + jz * jz))

        sqrt_rho = xp.sqrt(rho)
        w0 = self.bk.to_numpy_complex(self.bk.rfftn3(sqrt_rho * u))
        w1 = self.bk.to_numpy_complex(self.bk.rfftn3(sqrt_rho * v))
        w2 = self.bk.to_numpy_complex(self.bk.rfftn3(sqrt_rho * w))
        b0 = self.bk.to_numpy_complex(bx_h)
        b1 = self.bk.to_numpy_complex(by_h)
        b2_h = self.bk.to_numpy_complex(bz_h)

        ek_mode = self._rfft_weights * (np.abs(w0) ** 2 + np.abs(w1) ** 2 + np.abs(w2) ** 2)
        em_mode = self._rfft_weights * (np.abs(b0) ** 2 + np.abs(b1) ** 2 + np.abs(b2_h) ** 2)

        flat_sh = self._shell_idx.ravel()
        valid = (flat_sh >= 1) & (flat_sh <= self._k_max_shell)
        spec_k = np.bincount(flat_sh[valid], weights=ek_mode.ravel()[valid], minlength=self._k_max_shell + 1)[1:]
        spec_m = np.bincount(flat_sh[valid], weights=em_mode.ravel()[valid], minlength=self._k_max_shell + 1)[1:]

        return Mhd3dBudgets(
            time=float(t),
            e_kin=e_kin,
            e_mag=e_mag,
            e_int=e_int,
            e_tot=e_tot,
            eps_s=eps_s,
            eps_d=eps_d,
            eps_visc_total=eps_visc_tot,
            p_dilatation=p_dil,
            eps_eta=eps_eta,
            max_k_dot_bhat=max_div,
            k_shells=self.k_shells.copy(),
            spectrum_kin=spec_k.astype(np.float64),
            spectrum_mag=spec_m.astype(np.float64),
        )

    def run(
        self,
        q0_phys: np.ndarray,
        t_end: float,
        dt: float,
        sample_stride: int = 1,
        source_phys_fn: Callable[[float, np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> Mhd3dHistory:
        """Advance `q0_phys` from `t = 0` to `t_end` by classical 4th-order Runge-Kutta with exact `k . B_hat = 0`."""
        xp = self.bk.xp
        n_steps = max(1, round(float(t_end) / float(dt)))
        dt_eff = float(t_end) / float(n_steps)
        stride = max(1, int(sample_stride))

        src_hat_fn: Callable[[float], Any] | None = None
        if source_phys_fn is not None:

            def _eval_src(t_now: float) -> Any:
                s_np = source_phys_fn(t_now, self.x_grid, self.y_grid, self.z_grid)
                s_h = xp.empty((8, *self.shape_hat), dtype=xp.complex128)
                for m in range(8):
                    s_h[m] = self.bk.rfftn3(self.bk.asarray(s_np[m])) * self.mask
                return s_h

            src_hat_fn = _eval_src

        q_hat = self.state_to_hat(q0_phys)
        cum_pdil = 0.0
        cum_diss = 0.0

        b0 = self.compute_budgets(0.0, q_hat)
        times = [0.0]
        ek_l = [b0.e_kin]
        em_l = [b0.e_mag]
        ei_l = [b0.e_int]
        et_l = [b0.e_tot]
        eeff_l = [b0.e_kin + b0.e_mag]
        es_l = [b0.eps_s]
        ed_l = [b0.eps_d]
        ev_l = [b0.eps_visc_total]
        pd_l = [b0.p_dilatation]
        eeta_l = [b0.eps_eta]
        cpdil_l = [0.0]
        cdiss_l = [0.0]
        max_div_all = b0.max_k_dot_bhat
        last_bud = b0

        for step in range(1, n_steps + 1):
            t0 = (step - 1) * dt_eff
            k1, p1, d1 = self._rhs_and_rates(t0, q_hat, src_hat_fn)
            k2, p2, d2 = self._rhs_and_rates(t0 + 0.5 * dt_eff, q_hat + 0.5 * dt_eff * k1, src_hat_fn)
            k3, p3, d3 = self._rhs_and_rates(t0 + 0.5 * dt_eff, q_hat + 0.5 * dt_eff * k2, src_hat_fn)
            k4, p4, d4 = self._rhs_and_rates(t0 + dt_eff, q_hat + dt_eff * k3, src_hat_fn)

            if not (np.isfinite(p4) and np.isfinite(d4)):
                msg = f"SpectralMhd3dSolver overflowed at step={step} (t={t0 + dt_eff:.4e}, dt={dt_eff:.4e})"
                raise AmosError(msg)

            q_hat = q_hat + (dt_eff / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not self._use_slab_threads:
                q_hat = q_hat * self.mask[None, ...]
            q_hat[5], q_hat[6], q_hat[7] = self.project_div_free_hat(q_hat[5], q_hat[6], q_hat[7])

            cum_pdil += (dt_eff / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)
            cum_diss += (dt_eff / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)

            if step % stride == 0 or step == n_steps:
                t_now = step * dt_eff
                bud = self.compute_budgets(t_now, q_hat)
                max_div_all = max(max_div_all, bud.max_k_dot_bhat)
                times.append(t_now)
                ek_l.append(bud.e_kin)
                em_l.append(bud.e_mag)
                ei_l.append(bud.e_int)
                et_l.append(bud.e_tot)
                eeff_l.append(bud.e_kin + bud.e_mag - cum_pdil)
                es_l.append(bud.eps_s)
                ed_l.append(bud.eps_d)
                ev_l.append(bud.eps_visc_total)
                pd_l.append(bud.p_dilatation)
                eeta_l.append(bud.eps_eta)
                cpdil_l.append(cum_pdil)
                cdiss_l.append(cum_diss)
                last_bud = bud

        et_arr = np.array(et_l, dtype=np.float64)
        eeff_arr = np.array(eeff_l, dtype=np.float64)
        cdiss_arr = np.array(cdiss_l, dtype=np.float64)

        e_tot_0 = max(abs(float(et_arr[0])), 1.0e-30)
        e_eff_0 = max(abs(float(eeff_arr[0])), 1.0e-30)
        tot_drift = float(np.max(np.abs(et_arr - et_arr[0]))) / e_tot_0
        mech_bal = float(np.max(np.abs((eeff_arr - eeff_arr[0]) + cdiss_arr))) / e_eff_0

        return Mhd3dHistory(
            times=np.array(times, dtype=np.float64),
            e_kin=np.array(ek_l, dtype=np.float64),
            e_mag=np.array(em_l, dtype=np.float64),
            e_int=np.array(ei_l, dtype=np.float64),
            e_tot=et_arr,
            e_eff_mech=eeff_arr,
            eps_s=np.array(es_l, dtype=np.float64),
            eps_d=np.array(ed_l, dtype=np.float64),
            eps_visc_total=np.array(ev_l, dtype=np.float64),
            p_dilatation=np.array(pd_l, dtype=np.float64),
            eps_eta=np.array(eeta_l, dtype=np.float64),
            cum_p_dilatation=np.array(cpdil_l, dtype=np.float64),
            cum_total_dissipation=cdiss_arr,
            max_k_dot_bhat=max_div_all,
            total_energy_rel_drift=tot_drift,
            mech_energy_balance_rel_err=mech_bal,
            k_shells=last_bud.k_shells,
            final_spectrum_kin=last_bud.spectrum_kin,
            final_spectrum_mag=last_bud.spectrum_mag,
            final_state=self.hat_to_state(q_hat),
        )


def compute_budget_discrepancy(hist_coarse: Mhd3dHistory, hist_fine: Mhd3dHistory) -> dict[str, float]:
    """Compute normalized maximum discrepancy across all 5 MHD budgets `(e_kin, e_mag, eps_s, eps_d, eps_eta)`."""
    if hist_coarse.times.shape != hist_fine.times.shape or not np.allclose(hist_coarse.times, hist_fine.times):
        msg = "Coarse and fine spectral histories must share identical sampling times"
        raise ValueError(msg)
    out: dict[str, float] = {}
    for key in _BUDGET_KEYS:
        arr_c = np.asarray(getattr(hist_coarse, key), dtype=np.float64)
        arr_f = np.asarray(getattr(hist_fine, key), dtype=np.float64)
        denom = max(float(np.max(np.abs(arr_f))), 1.0e-15)
        out[key] = float(np.max(np.abs(arr_c - arr_f))) / denom
    return out


def write_spectral_mhd_vault_pack(
    pack_dir: Path,
    pack_id: str,
    title: str,
    params: Mhd3dParams,
    mach_0: float,
    b0: float,
    hist_coarse: Mhd3dHistory,
    hist_fine: Mhd3dHistory,
    n_coarse: int,
    n_fine: int,
) -> tuple[float, dict[str, float]]:
    """Write orthogonal `< 500 KB` HDF5 + `manifest.toml` spectral MHD budget pack certified on `(n_coarse, n_fine)`."""
    pdir = pack_dir.resolve()
    pdir.mkdir(parents=True, exist_ok=True)
    h5_path = pdir / "data.h5"
    manifest_path = pdir / "manifest.toml"

    per_budget = compute_budget_discrepancy(hist_coarse, hist_fine)
    raw_u_ref = max(per_budget.values())
    certified_u_ref = max(float(f"{1.25 * raw_u_ref:.3e}"), 1.0e-14)
    if certified_u_ref > 5.0e-4:
        msg = f"Spectral MHD pack {pack_id!r} U_ref = {certified_u_ref:.3e} exceeds 5e-4 bound ({per_budget})"
        raise AmosError(msg)
    if hist_fine.max_k_dot_bhat > 1.0e-15:
        msg = f"Spectral MHD pack {pack_id!r} max|k . B_hat| = {hist_fine.max_k_dot_bhat:.3e} > 1e-15"
        raise AmosError(msg)
    if hist_fine.mech_energy_balance_rel_err > 1.0e-10:
        msg = (
            f"Spectral MHD pack {pack_id!r} mechanical energy balance error "
            f"{hist_fine.mech_energy_balance_rel_err:.3e} > 1e-10"
        )
        raise AmosError(msg)

    tot_diss_rate = np.asarray(hist_fine.eps_visc_total + hist_fine.eps_eta, dtype=np.float64)
    dt_arr = np.diff(hist_fine.times)
    trap_diss = np.concatenate(([0.0], np.cumsum(0.5 * (tot_diss_rate[:-1] + tot_diss_rate[1:]) * dt_arr)))
    e0 = max(abs(float(hist_fine.e_eff_mech[0])), 1.0e-30)
    trap_res = float(np.max(np.abs((hist_fine.e_eff_mech - hist_fine.e_eff_mech[0]) + trap_diss))) / e0
    trap_tol = max(float(f"{2.0 * trap_res:.2e}"), 1.0e-7)

    with h5py.File(h5_path, "w") as h5:
        h5.create_dataset("time", data=np.asarray(hist_fine.times, dtype=np.float64))
        h5.create_dataset("e_kin", data=np.asarray(hist_fine.e_kin, dtype=np.float64))
        h5.create_dataset("e_mag", data=np.asarray(hist_fine.e_mag, dtype=np.float64))
        h5.create_dataset("e_int", data=np.asarray(hist_fine.e_int, dtype=np.float64))
        h5.create_dataset("e_tot", data=np.asarray(hist_fine.e_tot, dtype=np.float64))
        h5.create_dataset("effective_mech_energy", data=np.asarray(hist_fine.e_eff_mech, dtype=np.float64))
        h5.create_dataset("eps_s", data=np.asarray(hist_fine.eps_s, dtype=np.float64))
        h5.create_dataset("eps_d", data=np.asarray(hist_fine.eps_d, dtype=np.float64))
        h5.create_dataset("eps_visc_total", data=np.asarray(hist_fine.eps_visc_total, dtype=np.float64))
        h5.create_dataset("p_dilatation", data=np.asarray(hist_fine.p_dilatation, dtype=np.float64))
        h5.create_dataset("eps_eta", data=np.asarray(hist_fine.eps_eta, dtype=np.float64))
        h5.create_dataset("total_dissipation_rate", data=tot_diss_rate)
        h5.create_dataset("cum_p_dilatation", data=np.asarray(hist_fine.cum_p_dilatation, dtype=np.float64))
        h5.create_dataset("cum_total_dissipation", data=np.asarray(hist_fine.cum_total_dissipation, dtype=np.float64))
        h5.create_dataset("k_shells", data=np.asarray(hist_fine.k_shells, dtype=np.float64))
        h5.create_dataset("spectrum_kin", data=np.asarray(hist_fine.final_spectrum_kin, dtype=np.float64))
        h5.create_dataset("spectrum_mag", data=np.asarray(hist_fine.final_spectrum_mag, dtype=np.float64))
        h5.create_dataset("final_e_kin", data=np.array([hist_fine.e_kin[-1]], dtype=np.float64))
        h5.create_dataset("final_e_mag", data=np.array([hist_fine.e_mag[-1]], dtype=np.float64))
        h5.create_dataset("final_eps_s", data=np.array([hist_fine.eps_s[-1]], dtype=np.float64))
        h5.create_dataset("final_eps_d", data=np.array([hist_fine.eps_d[-1]], dtype=np.float64))
        h5.create_dataset("final_eps_eta", data=np.array([hist_fine.eps_eta[-1]], dtype=np.float64))

        grp_c = h5.create_group("coarse_grid")
        grp_c.create_dataset("e_kin", data=np.asarray(hist_coarse.e_kin, dtype=np.float64))
        grp_c.create_dataset("e_mag", data=np.asarray(hist_coarse.e_mag, dtype=np.float64))
        grp_c.create_dataset("eps_s", data=np.asarray(hist_coarse.eps_s, dtype=np.float64))
        grp_c.create_dataset("eps_d", data=np.asarray(hist_coarse.eps_d, dtype=np.float64))
        grp_c.create_dataset("eps_eta", data=np.asarray(hist_coarse.eps_eta, dtype=np.float64))
        grp_c.create_dataset("k_shells", data=np.asarray(hist_coarse.k_shells, dtype=np.float64))
        grp_c.create_dataset("spectrum_kin", data=np.asarray(hist_coarse.final_spectrum_kin, dtype=np.float64))
        grp_c.create_dataset("spectrum_mag", data=np.asarray(hist_coarse.final_spectrum_mag, dtype=np.float64))

        grp_m = h5.create_group("certification")
        grp_m.create_dataset("resolutions", data=np.array([n_coarse, n_fine], dtype=np.int64))
        grp_m.create_dataset(
            "physical_params",
            data=np.array(
                [params.gamma, params.mu0_visc, params.eta_mhd, params.prandtl, mach_0, b0],
                dtype=np.float64,
            ),
        )
        grp_m.create_dataset(
            "budget_u_ref",
            data=np.array([per_budget[k] for k in _BUDGET_KEYS], dtype=np.float64),
        )
        grp_m.create_dataset(
            "invariants",
            data=np.array(
                [
                    hist_fine.max_k_dot_bhat,
                    hist_fine.total_energy_rel_drift,
                    hist_fine.mech_energy_balance_rel_err,
                    raw_u_ref,
                ],
                dtype=np.float64,
            ),
        )

    sha256_h5 = hashlib.sha256(h5_path.read_bytes()).hexdigest()
    manifest_text = "\n".join(
        [
            (
                "# Orthogonal 3-D pseudo-spectral visco-resistive MHD budget pack "
                f"({n_coarse}^3 vs {n_fine}^3, plan #1, step 3.3)"
            ),
            "",
            "[pack]",
            f'id = "{pack_id}"',
            'category = "orthogonal"',
            f'title = "{title}"',
            'generator = "amos_vv.spectral.mhd3d"',
            'llm_wiki = "turbulence-modelling/benchmarks/taylor-green-vortex"',
            f"u_ref = {certified_u_ref:.3e}",
            "max_size_kb = 250.0",
            f'sha256_h5 = "{sha256_h5}"',
            "",
            "[[physics_checks]]",
            'kind = "monotonic_increasing"',
            'dataset = "time"',
            "",
            "[[physics_checks]]",
            'kind = "monotonic_increasing"',
            'dataset = "k_shells"',
            "",
            "[[physics_checks]]",
            'kind = "positive_definite"',
            'dataset = "e_kin"',
            "min_value = 1.0e-6",
            "",
            "[[physics_checks]]",
            'kind = "positive_definite"',
            'dataset = "e_mag"',
            "min_value = 1.0e-6",
            "",
            "[[physics_checks]]",
            'kind = "positive_definite"',
            'dataset = "total_dissipation_rate"',
            "min_value = 1.0e-8",
            "",
            "[[physics_checks]]",
            'kind = "energy_balance"',
            'time = "time"',
            'total_energy = "effective_mech_energy"',
            'dissipation_rate = "total_dissipation_rate"',
            f"tolerance = {trap_tol:.2e}",
            "",
        ]
    )
    manifest_path.write_text(manifest_text, encoding="utf-8")
    return certified_u_ref, per_budget


def init_mhd_taylor_green_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mach_0: float = 0.5,
    b0: float = 0.5,
    rho0: float = 1.0,
    v0: float = 1.0,
    gamma: float = 5.0 / 3.0,
) -> np.ndarray:
    """Build FLUME-compatible 3-D compressible MHD Taylor-Green initial state `(8, nx, ny, nz)` on `[0, 2*pi)^3`."""
    p0 = rho0 * (v0 * v0) / (gamma * (mach_0 * mach_0))
    p = p0 + (rho0 * (v0 * v0) / 16.0) * (np.cos(2.0 * x) + np.cos(2.0 * y)) * (np.cos(2.0 * z) + 2.0)
    rho = rho0 * (p / p0)
    u = v0 * np.sin(x) * np.cos(y) * np.cos(z)
    v = -v0 * np.cos(x) * np.sin(y) * np.cos(z)
    w = np.zeros_like(x, dtype=np.float64)

    bx = b0 * np.cos(x) * np.sin(y) * np.sin(z)
    by = b0 * np.sin(x) * np.cos(y) * np.sin(z)
    bz = -2.0 * b0 * np.sin(x) * np.sin(y) * np.cos(z)

    re = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v) + 0.5 * (bx * bx + by * by + bz * bz)
    return np.stack([rho, rho * u, rho * v, rho * w, re, bx, by, bz], axis=0).astype(np.float64)


def init_mhd_orszag_tang_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mach_0: float = 1.0,
    b0: float = 0.5,
    eps_3d: float = 0.2,
    rho0: float = 1.0,
    v0: float = 1.0,
    gamma: float = 5.0 / 3.0,
) -> np.ndarray:
    """Build solenoidal 3-D compressible visco-resistive Orszag-Tang initial state `(8, nx, ny, nz)`."""
    rho = np.full_like(x, rho0, dtype=np.float64)
    p = np.full_like(x, rho0 * (v0 * v0) / (gamma * (mach_0 * mach_0)), dtype=np.float64)
    u = v0 * (-np.sin(y) + eps_3d * np.cos(z))
    v = v0 * (np.sin(x) + eps_3d * np.sin(z))
    w = v0 * eps_3d * (np.cos(x) + np.sin(y))

    bx = b0 * (-np.sin(y) + eps_3d * np.sin(z))
    by = b0 * (np.sin(2.0 * x) + eps_3d * np.cos(z))
    bz = b0 * eps_3d * (np.sin(x) + np.cos(y))

    re = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v + w * w) + 0.5 * (bx * bx + by * by + bz * bz)
    return np.stack([rho, rho * u, rho * v, rho * w, re, bx, by, bz], axis=0).astype(np.float64)
