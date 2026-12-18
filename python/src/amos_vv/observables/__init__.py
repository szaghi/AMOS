"""Self-tested quantitative AMR/forest observable operators for AMOS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from amos_vv.observables.em_spectral import (
        EmSpectralSelfTestReport,
        FresnelSpectralObservable,
        extract_amr_transverse_plane_average,
        extract_fresnel_rt_spectra,
        read_prism_probe_trace,
        run_em_spectral_self_test,
    )
    from amos_vv.observables.ib_wake import (
        IbWakeSelfTestReport,
        SphereSurfaceLoads,
        compute_recirculation_length,
        compute_shock_standoff,
        compute_sphere_surface_loads,
        compute_strouhal_number,
        run_ib_wake_self_test,
    )
    from amos_vv.observables.norms import (
        NormsSelfTestReport,
        ZoneNormResult,
        compute_zone_convergence,
        compute_zone_norms,
        neumaier_sum,
        observed_order,
        run_norms_self_test,
    )
    from amos_vv.observables.pic_kinetics import (
        AmrEmFieldObservables,
        ExponentialModeFit,
        PicKineticsSelfTestReport,
        PicParticleMoments,
        compute_pic_particle_moments,
        compute_vlasov_maxwell_energy_drift,
        extract_amr_pic_field_observables,
        fit_complex_exponential_mode,
        fit_energy_growth_rate,
        run_pic_kinetics_self_test,
    )
    from amos_vv.observables.turbulence_mhd import (
        MhdTurbulenceObservables,
        MhdTurbulenceTransport,
        TurbulenceMhdSelfTestReport,
        compute_mhd_shell_spectra,
        compute_mhd_turbulence_observables,
        run_turbulence_mhd_self_test,
    )

__all__ = [
    "AmrEmFieldObservables",
    "EmSpectralSelfTestReport",
    "ExponentialModeFit",
    "FresnelSpectralObservable",
    "IbWakeSelfTestReport",
    "MhdTurbulenceObservables",
    "MhdTurbulenceTransport",
    "NormsSelfTestReport",
    "PicKineticsSelfTestReport",
    "PicParticleMoments",
    "SphereSurfaceLoads",
    "TurbulenceMhdSelfTestReport",
    "ZoneNormResult",
    "compute_mhd_shell_spectra",
    "compute_mhd_turbulence_observables",
    "compute_pic_particle_moments",
    "compute_recirculation_length",
    "compute_shock_standoff",
    "compute_sphere_surface_loads",
    "compute_strouhal_number",
    "compute_vlasov_maxwell_energy_drift",
    "compute_zone_convergence",
    "compute_zone_norms",
    "extract_amr_pic_field_observables",
    "extract_amr_transverse_plane_average",
    "extract_fresnel_rt_spectra",
    "fit_complex_exponential_mode",
    "fit_energy_growth_rate",
    "neumaier_sum",
    "observed_order",
    "read_prism_probe_trace",
    "run_em_spectral_self_test",
    "run_ib_wake_self_test",
    "run_norms_self_test",
    "run_pic_kinetics_self_test",
    "run_turbulence_mhd_self_test",
]

_NORMS_EXPORTS = frozenset(
    {
        "NormsSelfTestReport",
        "ZoneNormResult",
        "compute_zone_convergence",
        "compute_zone_norms",
        "neumaier_sum",
        "observed_order",
        "run_norms_self_test",
    }
)
_IB_WAKE_EXPORTS = frozenset(
    {
        "IbWakeSelfTestReport",
        "SphereSurfaceLoads",
        "compute_recirculation_length",
        "compute_shock_standoff",
        "compute_sphere_surface_loads",
        "compute_strouhal_number",
        "run_ib_wake_self_test",
    }
)
_TURBULENCE_MHD_EXPORTS = frozenset(
    {
        "MhdTurbulenceObservables",
        "MhdTurbulenceTransport",
        "TurbulenceMhdSelfTestReport",
        "compute_mhd_shell_spectra",
        "compute_mhd_turbulence_observables",
        "run_turbulence_mhd_self_test",
    }
)
_EM_SPECTRAL_EXPORTS = frozenset(
    {
        "EmSpectralSelfTestReport",
        "FresnelSpectralObservable",
        "extract_amr_transverse_plane_average",
        "extract_fresnel_rt_spectra",
        "read_prism_probe_trace",
        "run_em_spectral_self_test",
    }
)
_PIC_KINETICS_EXPORTS = frozenset(
    {
        "AmrEmFieldObservables",
        "ExponentialModeFit",
        "PicKineticsSelfTestReport",
        "PicParticleMoments",
        "compute_pic_particle_moments",
        "compute_vlasov_maxwell_energy_drift",
        "extract_amr_pic_field_observables",
        "fit_complex_exponential_mode",
        "fit_energy_growth_rate",
        "run_pic_kinetics_self_test",
    }
)


def __getattr__(name: str) -> Any:
    """Lazy re-export of observable symbols so `python -m amos_vv.observables.<mod>` runs warning-free."""
    if name in _NORMS_EXPORTS:
        from amos_vv.observables import norms

        return getattr(norms, name)
    if name in _IB_WAKE_EXPORTS:
        from amos_vv.observables import ib_wake

        return getattr(ib_wake, name)
    if name in _TURBULENCE_MHD_EXPORTS:
        from amos_vv.observables import turbulence_mhd

        return getattr(turbulence_mhd, name)
    if name in _EM_SPECTRAL_EXPORTS:
        from amos_vv.observables import em_spectral

        return getattr(em_spectral, name)
    if name in _PIC_KINETICS_EXPORTS:
        from amos_vv.observables import pic_kinetics

        return getattr(pic_kinetics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
