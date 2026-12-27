"""End-to-end IEEE float64 CPU-vs-GPU (CuPy) parity tests for campari DECam SMP.

Tests that run on any machine (including CPU-only login nodes):
- ``fit_batch.effective_config`` produces the exact same ``config_digest`` for
  ``backend="cpu"``, ``"cupy"``, and ``"auto"``.
- Requesting ``backend="cupy"`` when CuPy/CUDA is unavailable fails clearly.
- Invalid backend values raise ``ValueError``.
- ``backend="auto"`` falls back to CPU when CuPy/CUDA is unavailable.
- Importing ``psf_gpu``, ``runner``, and ``fit_batch`` does not create a CUDA context.

Tests that require an actual CUDA GPU (skipped when ``not psf_gpu.is_cupy_available()``):
(a) Plain fit (``fit_position=False``, ``reject.enabled=False``, ``float64`` design matrix ``A``).
(b) Star fit (``object_type="star"``, ``grid_options.type="none"``, ``G=0``) with and without
    ``fit_position=True`` and ``reject.enabled=True``.
(c) Full ``smp-pilot-freeze-3`` mode: joint 4-band ``griz`` position fit (``light_curve_days=20``,
    ``gate_after_fit=True``), ``reject.enabled=True`` with injected artefacts triggering both
    robust and plain pixel/epoch rejection, and ``error_model.enabled=True``.
(d) Differential chromatic refraction (``dcr`` modes ``"colour"`` and ``"fit"``) jointly with
    ``fit_position=True``.
(e) Regularized (``smoothness=1e-3``), rank-cut (``rcond=1e-6``), and rank-deficient fine-grid
    (``spacing=0.5``) solves, verifying ``FLAG_WEAK`` / ``FLAG_UNIDENTIFIABLE`` parity.
(f) Multi-worker ``fit_batch`` (``workers=2``, ``gpu_max_concurrent=1``) fork-safety,
    ``config_digest`` identity, marker ``backend`` recording, and full file parity.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from astropy.io import fits

from campari.decam import dcr
from campari.decam import fit_batch as fb
from campari.decam import reject
from campari.decam.bundle import StampSet, write_stampset
from campari.decam.dcr import DCRSettings
from campari.decam.runner import fit_bands, fit_stampset, load_covariance
from campari.decam.simulate import PIXEL_SCALE, simulate_stampset, triangle_lightcurve
from campari.solver import FLAG_UNIDENTIFIABLE, FLAG_WEAK

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
POSITION = CAMPARI + "decam.position."
REJECT = CAMPARI + "decam.reject."
ERROR_MODEL = CAMPARI + "decam.error_model."
BACKEND = CAMPARI + "backend"

RA, DEC = 35.0, -6.0
WINDOW = (100.0, 200.0)
LIGHT = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)
MJDS = np.concatenate([np.linspace(0.0, 90.0, 14), np.linspace(103.0, 197.0, 16)])
MIDDLE = 20  # centre pixel of default 41 x 41 simulated stamps

SMALL = {
    CAMPARI + "cutout_size": 25,
    GRID + "subsize": 25,
    GRID + "cutoff": 10,
    GRID + "spacing": 1.5,
}
STAR = SMALL | {GRID + "type": "none"}

FREEZE3_YAML = pathlib.Path(__file__).resolve().parents[3] / "decam_runs" / "pilot_s1_c3" / "freeze3.yaml"


def _cupy_available() -> bool:
    try:
        from campari.decam import psf_gpu
    except ImportError:
        return False
    return bool(psf_gpu.is_cupy_available())


requires_gpu = pytest.mark.skipif(not _cupy_available(), reason="requires CUDA GPU and CuPy")


def _shifted(px: float, angle: float = 0.7) -> tuple[dict[str, float], np.ndarray]:
    """Input position shifted by ``px`` pixels and the (east, north) offset in arcsec that restores truth."""
    east = px * PIXEL_SCALE * np.cos(angle)
    north = px * PIXEL_SCALE * np.sin(angle)
    return {"ra": RA + east / 3600.0 / np.cos(np.radians(DEC)), "dec": DEC + north / 3600.0}, np.array([-east, -north])


def _flatten_freeze3_overrides() -> dict:
    """Load freeze3.yaml as flat dotted overrides for fit_stampset / fit_bands."""
    cfg = yaml.safe_load(FREEZE3_YAML.read_text())
    out: dict = {}

    def _walk(prefix: str, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict) and k not in ("registration_px", "host_scale", "registration_drift_px"):
                    _walk(key, v)
                else:
                    out[key] = v
        else:
            out[prefix] = obj

    _walk("photometry.campari", cfg["photometry"]["campari"])
    return out


def _refracted(amplitude_px: float, seed: int = 0, band: str = "g", peak: float = 300.0, **kwargs):
    """Simulate a light curve whose source is displaced by ``amplitude_px * tan(z)`` via WCS headers."""
    nights = 56900.0 + np.concatenate([np.linspace(0, 90, 10), np.linspace(103, 197, 20)]).round()
    mjds = nights + np.linspace(0.12, 0.37, len(nights))[np.random.default_rng(5 + seed).permutation(len(nights))]
    stampset, truth = simulate_stampset(
        ra=RA,
        dec=DEC,
        mjds=mjds,
        band=band,
        seed=seed,
        rotation_deg=40.0,
        lightcurve=lambda mjd: peak * (mjd > 57000.0),
        **kwargs,
    )
    vectors = amplitude_px * dcr.zenith_vectors(RA, DEC, stampset.epochs["mjd"], stampset.epochs["exptime"])
    for k, (east, north) in enumerate(vectors):
        header = fits.Header.fromstring(stampset.wcs[k], sep="\n")
        cd = np.array([[header["CD1_1"], header["CD1_2"]], [header["CD2_1"], header["CD2_2"]]])
        shift = np.linalg.solve(cd, np.array([east, north]) * PIXEL_SCALE / 3600.0)
        header["CRPIX1"] -= shift[0]
        header["CRPIX2"] -= shift[1]
        stampset.wcs[k] = header.tostring(sep="\n")
    return stampset, truth


def _assert_allclose_with_inf(actual, expected, rtol: float, atol: float, err_msg: str = "") -> None:
    """Compare arrays allowing matching +inf/-inf/NaN entries (e.g. rejected epoch covariance diagonals)."""
    a = np.asarray(actual, dtype=float)
    b = np.asarray(expected, dtype=float)
    assert a.shape == b.shape, f"{err_msg}: shape mismatch {a.shape} != {b.shape}"
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f"{err_msg}: NaN mask mismatch")
    np.testing.assert_array_equal(np.isposinf(a), np.isposinf(b), err_msg=f"{err_msg}: +inf mask mismatch")
    np.testing.assert_array_equal(np.isneginf(a), np.isneginf(b), err_msg=f"{err_msg}: -inf mask mismatch")
    finite = np.isfinite(a) & np.isfinite(b)
    if np.any(finite):
        np.testing.assert_allclose(a[finite], b[finite], rtol=rtol, atol=atol, err_msg=err_msg)


def _assert_table_parity(gpu_df: pd.DataFrame, cpu_df: pd.DataFrame, *, rtol: float, atol: float,
                         float_cols: tuple[str, ...], exact_cols: tuple[str, ...], label: str) -> None:
    assert list(gpu_df.columns) == list(cpu_df.columns), f"{label}: column mismatch"
    assert len(gpu_df) == len(cpu_df), f"{label}: row count mismatch"
    for col in exact_cols:
        if col in cpu_df.columns:
            np.testing.assert_array_equal(
                gpu_df[col].to_numpy(),
                cpu_df[col].to_numpy(),
                err_msg=f"{label}: exact mismatch in {col}",
            )
    for col in float_cols:
        if col in cpu_df.columns:
            _assert_allclose_with_inf(
                gpu_df[col].to_numpy(),
                cpu_df[col].to_numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"{label}: float mismatch in {col}",
            )


def _assert_position_parity(gpu_pos, cpu_pos, *, offset_atol: float = 1e-9, cov_rtol: float = 1e-6,
                            cov_atol: float = 1e-12, label: str = "") -> None:
    if cpu_pos is None:
        assert gpu_pos is None, f"{label}: expected position None"
        return
    assert gpu_pos is not None, f"{label}: expected PositionFit"
    assert gpu_pos.status == cpu_pos.status, f"{label}: pos_status {gpu_pos.status!r} != {cpu_pos.status!r}"
    assert gpu_pos.moved == cpu_pos.moved, f"{label}: moved mismatch"
    np.testing.assert_allclose(gpu_pos.offset, cpu_pos.offset, rtol=0.0, atol=offset_atol,
                               err_msg=f"{label}: pos.offset")
    if cpu_pos.fitted_offset is not None:
        np.testing.assert_allclose(gpu_pos.fitted_offset, cpu_pos.fitted_offset, rtol=0.0, atol=offset_atol,
                                   err_msg=f"{label}: pos.fitted_offset")
    assert gpu_pos.n_epochs == cpu_pos.n_epochs, f"{label}: pos.n_epochs"
    np.testing.assert_allclose(gpu_pos.total_snr, cpu_pos.total_snr, rtol=cov_rtol, atol=1e-8,
                               err_msg=f"{label}: pos.total_snr")
    if cpu_pos.cov is None:
        assert gpu_pos.cov is None
    else:
        _assert_allclose_with_inf(gpu_pos.cov, cpu_pos.cov, rtol=cov_rtol, atol=cov_atol, err_msg=f"{label}: pos.cov")
    if cpu_pos.amplitudes or gpu_pos.amplitudes:
        np.testing.assert_allclose(gpu_pos.amplitudes, cpu_pos.amplitudes, rtol=cov_rtol, atol=offset_atol,
                                   err_msg=f"{label}: pos.amplitudes")
    if cpu_pos.cov_full is not None:
        _assert_allclose_with_inf(gpu_pos.cov_full, cpu_pos.cov_full, rtol=cov_rtol, atol=cov_atol,
                                  err_msg=f"{label}: pos.cov_full")


def _make_multiband_freeze3_bundle(seed: int = 101) -> tuple[StampSet, dict[str, float]]:
    """Build a synthetic 4-band griz bundle with host galaxy and injected cosmic-ray / bad-epoch artefacts."""
    start, _ = _shifted(0.45, angle=0.55)
    bands = "griz"
    band_sets = []
    for k, band in enumerate(bands):
        mjds = np.concatenate([np.linspace(0.0, 90.0, 14), np.linspace(103.0, 197.0, 14)])
        scale = {"g": 1.15, "r": 1.0, "i": 0.9, "z": 0.8}[band]
        s, _ = simulate_stampset(
            ra=RA,
            dec=DEC,
            mjds=mjds,
            band=band,
            lightcurve=triangle_lightcurve(220.0 * scale, 100.0, 130.0, 200.0),
            host_flux=900.0 * scale,
            host_sigma_px=3.0,
            rotation_deg=25.0 + 10.0 * k,
            seed=seed + k,
        )
        s.epochs["expnum"] += 10000 * k
        # Inject artefacts into r and i so both pixel rejection (robust) and epoch rejection (plain) trigger.
        if band in ("r", "i"):
            # Bright bleed column 5 px from target in an anchor epoch -> pixel rejection (N_BAD > 0).
            s.image[5, :, MIDDLE + 5] += 3.0e4
            # Bright artefact on the transient core in a lit epoch -> REJECT_CORE, USED == False.
            s.image[20, MIDDLE - 1:MIDDLE + 2, MIDDLE + 1] += 5.0e3
            # Smooth coherent artefact in another anchor epoch -> REJECT_EPOCH, USED == False.
            yy, xx = np.indices(s.image.shape[1:])
            s.image[8] += 30.0 * np.sign(np.sin((xx + yy) / 3.0))
        band_sets.append(s)
    combined = StampSet.concatenate(band_sets, attrs=band_sets[0].attrs)
    return combined, start


# ===============================================================================================================
# Always-run tests (CPU-only safe, no CUDA required)
# ===============================================================================================================

def test_backend_config_digest_is_identical():
    """cpu, cupy, and auto must produce the exact same config_digest as omitting backend."""
    base_settings, base_digest = fb.effective_config(overrides=SMALL, fit_position="joint")
    for backend in ("cpu", "cupy", "auto"):
        settings, digest = fb.effective_config(overrides=SMALL | {BACKEND: backend}, fit_position="joint")
        assert digest == base_digest, f"backend={backend!r} changed config_digest: {digest} != {base_digest}"
        assert settings == base_settings, f"backend={backend!r} changed effective settings"


def test_freeze3_backend_config_digest_is_identical():
    """Freeze-3 config digest is invariant across cpu, cupy, and auto backends."""
    base = _flatten_freeze3_overrides()
    _, base_digest = fb.effective_config(config=str(FREEZE3_YAML), fit_position="joint")
    for backend in ("cpu", "cupy", "auto"):
        _, digest = fb.effective_config(config=str(FREEZE3_YAML), overrides={BACKEND: backend}, fit_position="joint")
        assert digest == base_digest
        _, flat_digest = fb.effective_config(overrides=base | {BACKEND: backend}, fit_position="joint")
        assert flat_digest == base_digest


def test_unavailable_gpu_raises_explicit_error(monkeypatch):
    """Explicit backend='cupy' fails loudly when CUDA/CuPy is unavailable."""
    from campari.decam import psf_gpu

    monkeypatch.setattr(psf_gpu, "is_cupy_available", lambda: False)
    stampset, _ = simulate_stampset(mjds=MJDS[:18], lightcurve=LIGHT, seed=1)
    with pytest.raises((RuntimeError, ImportError)):
        fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "cupy"})


def test_auto_backend_falls_back_to_cpu_when_unavailable(monkeypatch):
    """backend='auto' falls back cleanly to CPU when CUDA/CuPy is unavailable."""
    from campari.decam import psf_gpu

    monkeypatch.setattr(psf_gpu, "is_cupy_available", lambda: False)
    stampset, _ = simulate_stampset(mjds=MJDS[:18], lightcurve=LIGHT, seed=2)
    cpu = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "cpu"})
    auto = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "auto"})
    pd.testing.assert_frame_equal(auto.table, cpu.table, check_exact=True)
    np.testing.assert_array_equal(auto.flux_cov, cpu.flux_cov)


def test_invalid_backend_is_refused():
    """Unknown backend names raise ValueError."""
    stampset, _ = simulate_stampset(mjds=MJDS[:18], lightcurve=LIGHT, seed=3)
    with pytest.raises(ValueError, match="backend"):
        fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "invalid_gpu"})


def test_imports_do_not_initialize_cuda_context():
    """Importing psf_gpu, solver_gpu, runner, and fit_batch must leave CUDA uninitialized for fork-safety."""
    code = (
        "import ctypes, sys\n"
        "from campari import solver_gpu\n"
        "from campari.decam import psf_gpu, runner, fit_batch\n"
        "assert 'cupy' not in sys.modules, 'cupy imported eagerly at module import time'\n"
        "try:\n"
        "    libcuda = ctypes.CDLL('libcuda.so.1')\n"
        "    ctx = ctypes.c_void_p()\n"
        "    rc = libcuda.cuCtxGetCurrent(ctypes.byref(ctx))\n"
        "    assert rc != 0 or ctx.value is None, f'CUDA context initialized at import time: {ctx.value}'\n"
        "except OSError:\n"
        "    pass\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-s", "-P", "-c", code], capture_output=True, text=True, check=True,
                          cwd="/tmp")
    assert proc.stdout.strip().endswith("OK")


# ===============================================================================================================
# GPU Parity Tests (require CUDA GPU + CuPy)
# ===============================================================================================================

@requires_gpu
def test_gpu_parity_plain_fit():
    """(a) Plain fit (float64 A, no position fit, no rejection): tight 1e-10 parity everywhere."""
    stampset, _ = simulate_stampset(
        ra=RA, dec=DEC, mjds=MJDS, lightcurve=LIGHT, host_flux=800.0, host_sigma_px=3.5, rotation_deg=25.0, seed=11
    )
    cpu = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "cpu"})
    gpu = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {BACKEND: "cupy"})

    _assert_table_parity(
        gpu.table,
        cpu.table,
        rtol=1e-10,
        atol=1e-10,
        float_cols=("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_SRC", "FLUXERR_HOST", "CHI2"),
        exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG"),
        label="plain_fit",
    )
    # Unregularized galaxy+sky shares a constant gauge mode (cond(S) ~ 1e8), while total model & SN fluxes are invariant.
    _assert_allclose_with_inf(gpu.table["SKY_FIT"], cpu.table["SKY_FIT"], rtol=1e-7, atol=1e-7,
                              err_msg="plain_fit: SKY_FIT")
    _assert_allclose_with_inf(gpu.flux_cov, cpu.flux_cov, rtol=1e-10, atol=1e-10, err_msg="plain_fit: flux_cov")
    np.testing.assert_allclose(gpu.model.model_images, cpu.model.model_images, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        gpu.model.galaxy_only_model_images, cpu.model.galaxy_only_model_images, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        gpu.model.best_fit_model_values, cpu.model.best_fit_model_values, rtol=1e-6, atol=1e-6
    )


@requires_gpu
@pytest.mark.parametrize("fit_position", [False, True])
@pytest.mark.parametrize("use_reject", [False, True])
def test_gpu_parity_star_fit(fit_position, use_reject):
    """(b) Star fit (G=0, grid_options.type='none') across position and rejection combinations."""
    stampset, _ = simulate_stampset(
        ra=RA, dec=DEC, mjds=MJDS, lightcurve=lambda mjd: 2500.0, host_flux=0.0, rotation_deg=35.0, seed=17
    )
    if use_reject:
        stampset.image[3, :, MIDDLE - 6] -= 2500.0
    start, _ = _shifted(0.35, angle=0.9) if fit_position else ({"ra": RA, "dec": DEC}, np.zeros(2))
    overrides = STAR | ({REJECT + "enabled": True} if use_reject else {})
    rtol, atol = (1e-6, 1e-7) if use_reject else (1e-10, 1e-10)

    cpu = fit_stampset(
        stampset, "r", -1.0, 500.0, overrides=overrides | {BACKEND: "cpu"},
        object_type="star", fit_position=fit_position, **start
    )
    gpu = fit_stampset(
        stampset, "r", -1.0, 500.0, overrides=overrides | {BACKEND: "cupy"},
        object_type="star", fit_position=fit_position, **start
    )

    exact_cols = ("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG") + (("USED", "REJECT", "N_BAD") if use_reject else ())
    float_cols = ("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_SRC", "FLUXERR_HOST", "SKY_FIT", "CHI2")
    if fit_position:
        float_cols += ("FLUXERR_POS",)
    _assert_table_parity(gpu.table, cpu.table, rtol=rtol, atol=atol, float_cols=float_cols, exact_cols=exact_cols,
                         label=f"star(pos={fit_position},rej={use_reject})")
    _assert_allclose_with_inf(gpu.flux_cov, cpu.flux_cov, rtol=rtol, atol=atol, err_msg="star: flux_cov")
    if fit_position:
        _assert_position_parity(gpu.position, cpu.position, label=f"star(pos={fit_position},rej={use_reject})")
        _assert_allclose_with_inf(gpu.flux_cov_position, cpu.flux_cov_position, rtol=rtol, atol=atol,
                                  err_msg="star: flux_cov_position")
    if use_reject:
        assert gpu.rejection.status == cpu.rejection.status
        assert gpu.rejection.iterations == cpu.rejection.iterations
        assert (cpu.table["N_BAD"] > 0).any()


@requires_gpu
def test_gpu_parity_full_freeze3_joint_4band():
    """(c) Full freeze-3: joint griz position fit (light_curve_days=20, gate_after_fit), rejection & error model."""
    stampset, start = _make_multiband_freeze3_bundle(seed=101)
    base = _flatten_freeze3_overrides()

    cpu = fit_bands(stampset, "griz", *WINDOW, overrides=base | {BACKEND: "cpu"}, fit_position=True, **start)
    gpu = fit_bands(stampset, "griz", *WINDOW, overrides=base | {BACKEND: "cupy"}, fit_position=True, **start)

    # Confirm the synthetic scenario actually exercises joint position convergence, robust+plain rejection, etc.
    assert cpu["r"].position.status == "converged"
    assert cpu["r"].rejection.iterations[0] > 0 and cpu["r"].rejection.iterations[1] > 0
    assert (cpu["r"].table["N_BAD"] > 0).any()
    assert (~cpu["r"].table["USED"]).any()
    assert (cpu["r"].table["REJECT"] & reject.REJECT_CORE).any()
    assert (cpu["r"].table["REJECT"] & reject.REJECT_EPOCH).any()

    # Shared joint position must agree tightly across CPU and GPU.
    _assert_position_parity(gpu["g"].position, cpu["g"].position, offset_atol=1e-9, cov_rtol=1e-6, cov_atol=1e-11,
                            label="freeze3_joint")
    for band in "griz":
        assert gpu[band].position is gpu["g"].position
        _assert_table_parity(
            gpu[band].table,
            cpu[band].table,
            rtol=1e-6,
            atol=1e-7,
            float_cols=(
                "FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_POS", "FLUXERR_SRC", "FLUXERR_HOST",
                "FLUXERR_REG", "FLUXERR_SCALE", "FLUXERR_SCENE", "FLUXERR_DRIFT", "FLUXCALERR_RAW",
                "SKY_FIT", "CHI2", "HOST_FLUX", "HOST_GRAD", "HOST_PHOTERR", "DARK_FLUX",
            ),
            exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG", "USED", "REJECT", "N_BAD"),
            label=f"freeze3[{band}]",
        )
        assert gpu[band].rejection.status == cpu[band].rejection.status
        assert gpu[band].rejection.iterations == cpu[band].rejection.iterations
        _assert_allclose_with_inf(gpu[band].flux_cov, cpu[band].flux_cov, rtol=1e-6, atol=1e-7,
                                  err_msg=f"freeze3[{band}]: flux_cov")
        _assert_allclose_with_inf(gpu[band].flux_cov_position, cpu[band].flux_cov_position, rtol=1e-6, atol=1e-7,
                                  err_msg=f"freeze3[{band}]: flux_cov_position")
        _assert_allclose_with_inf(gpu[band].flux_cov_total, cpu[band].flux_cov_total, rtol=1e-6, atol=1e-7,
                                  err_msg=f"freeze3[{band}]: flux_cov_total")


@requires_gpu
@pytest.mark.parametrize("dcr_mode", ["colour", "fit"])
def test_gpu_parity_dcr_with_joint_position(dcr_mode):
    """(d) DCR modes 'colour' and 'fit' jointly with fit_position=True."""
    truth_amp = {"g": 0.25, "r": -0.08}
    sets = [_refracted(a, seed=40 + k, band=b)[0] for k, (b, a) in enumerate(truth_amp.items())]
    sets[1].epochs["expnum"] += 1000
    stampset = StampSet.concatenate(sets, attrs=sets[0].attrs)
    dcr_cfg = (
        DCRSettings("colour", gi=0.1)
        if dcr_mode == "colour"
        else DCRSettings("fit", prior_sigma_px={"g": 1.0, "r": 1.0})
    )
    window = (57000.0, 57100.0)

    cpu = fit_bands(stampset, "gr", *window, overrides=SMALL | {BACKEND: "cpu"}, fit_position=True, dcr=dcr_cfg)
    gpu = fit_bands(stampset, "gr", *window, overrides=SMALL | {BACKEND: "cupy"}, fit_position=True, dcr=dcr_cfg)

    _assert_position_parity(gpu["g"].position, cpu["g"].position, offset_atol=1e-9, cov_rtol=1e-6, cov_atol=1e-11,
                            label=f"dcr_{dcr_mode}")
    for band in "gr":
        _assert_table_parity(
            gpu[band].table,
            cpu[band].table,
            rtol=1e-6,
            atol=1e-7,
            float_cols=("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_POS", "SKY_FIT", "CHI2", "DCR_PX"),
            exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG"),
            label=f"dcr_{dcr_mode}[{band}]",
        )
        _assert_allclose_with_inf(gpu[band].flux_cov, cpu[band].flux_cov, rtol=1e-6, atol=1e-7,
                                  err_msg=f"dcr_{dcr_mode}[{band}]: flux_cov")
        _assert_allclose_with_inf(gpu[band].flux_cov_position, cpu[band].flux_cov_position, rtol=1e-6, atol=1e-7,
                                  err_msg=f"dcr_{dcr_mode}[{band}]: flux_cov_position")


@requires_gpu
@pytest.mark.parametrize(
    "extra",
    [
        {CAMPARI + "solver_options.smoothness": 1e-3},
        {CAMPARI + "solver_options.rcond": 1e-6},
        {CAMPARI + "solver_options.smoothness": 1e-3, CAMPARI + "solver_options.rcond": 1e-6},
    ],
)
def test_gpu_parity_regularised_and_rank_cut(extra):
    """(e1) Regularized (smoothness=1e-3) and rank-cut (rcond=1e-6) solves match CPU."""
    stampset, _ = simulate_stampset(
        ra=RA, dec=DEC, mjds=MJDS[:18], lightcurve=LIGHT, host_flux=600.0, host_sigma_px=3.0, seed=21
    )
    base = SMALL | {GRID + "spacing": 1.0} | extra
    cpu = fit_stampset(stampset, "r", *WINDOW, overrides=base | {BACKEND: "cpu"})
    gpu = fit_stampset(stampset, "r", *WINDOW, overrides=base | {BACKEND: "cupy"})

    assert gpu.model.solver_diagnostics["regularised"] == cpu.model.solver_diagnostics["regularised"]
    assert gpu.model.solver_diagnostics["rank"] == cpu.model.solver_diagnostics["rank"]
    assert gpu.model.solver_diagnostics["rcond"] == cpu.model.solver_diagnostics["rcond"]
    _assert_table_parity(
        gpu.table,
        cpu.table,
        rtol=1e-9,
        atol=1e-9,
        float_cols=("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "CHI2"),
        exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG"),
        label=f"solver_opts({extra})",
    )
    has_smooth = (CAMPARI + "solver_options.smoothness") in extra
    sky_tol = 1e-9 if has_smooth else 1e-7
    grid_tol = 1e-9 if has_smooth else 1e-4
    _assert_allclose_with_inf(gpu.table["SKY_FIT"], cpu.table["SKY_FIT"], rtol=sky_tol, atol=sky_tol,
                              err_msg=f"solver_opts({extra}): SKY_FIT")
    _assert_allclose_with_inf(gpu.flux_cov, cpu.flux_cov, rtol=1e-9, atol=1e-9, err_msg="solver_opts: flux_cov")
    np.testing.assert_allclose(
        gpu.model.best_fit_model_values, cpu.model.best_fit_model_values, rtol=grid_tol, atol=grid_tol
    )


@requires_gpu
def test_gpu_parity_rank_deficient_fine_grid_flags():
    """(e2) Fine grid (spacing=0.5) with very few anchors exercises FLAG_WEAK / FLAG_UNIDENTIFIABLE parity."""
    sparse_mjds = np.array([10.0, 120.0, 140.0, 160.0])
    stampset, _ = simulate_stampset(
        ra=RA, dec=DEC, mjds=sparse_mjds, lightcurve=LIGHT, host_flux=500.0, host_sigma_px=2.5, seed=31
    )
    fine = {CAMPARI + "cutout_size": 17, GRID + "subsize": 17, GRID + "cutoff": 7, GRID + "spacing": 0.5}
    cpu = fit_stampset(stampset, "r", *WINDOW, overrides=fine | {BACKEND: "cpu"})
    gpu = fit_stampset(stampset, "r", *WINDOW, overrides=fine | {BACKEND: "cupy"})

    flags = cpu.table.loc[cpu.table["IN_WINDOW"], "FLUX_FLAG"].to_numpy()
    assert np.any((flags & (FLAG_WEAK | FLAG_UNIDENTIFIABLE)) != 0), (
        f"Expected FLAG_WEAK or FLAG_UNIDENTIFIABLE on rank-deficient fine grid, got {flags}"
    )
    _assert_table_parity(
        gpu.table,
        cpu.table,
        rtol=1e-7,
        atol=1e-5,
        float_cols=("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "CHI2"),
        exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG"),
        label="rank_deficient_fine_grid",
    )
    _assert_allclose_with_inf(gpu.table["SKY_FIT"], cpu.table["SKY_FIT"], rtol=1e-5, atol=1e-3,
                              err_msg="rank_deficient_fine_grid: SKY_FIT")
    _assert_allclose_with_inf(gpu.flux_cov, cpu.flux_cov, rtol=1e-7, atol=1e-5, err_msg="fine_grid: flux_cov")


@requires_gpu
def test_gpu_parity_fit_batch_multiworker(tmp_path):
    """(f) Multi-worker fit_batch (workers=2, gpu_max_concurrent=1) fork-safety, digest, marker & file parity."""
    bundles = tmp_path / "bundles"
    for name, light, seed in (
        ("sn1", LIGHT, 41),
        ("blank1", None, 42),
        ("star1", lambda mjd: 4000.0, 43),
    ):
        sets = []
        for k, band in enumerate("gr"):
            s, _ = simulate_stampset(name=name, ra=RA, dec=DEC, mjds=MJDS, band=band, lightcurve=light,
                                     host_flux=0.0 if name == "star1" else 500.0, seed=seed + k)
            s.epochs["expnum"] += 1000 * k
            if name == "sn1" and band == "r":
                s.image[4, :, MIDDLE + 5] += 2.5e4
            sets.append(s)
        write_stampset(bundles / f"{name}.h5", StampSet.concatenate(sets, attrs=sets[0].attrs), "bundle")

    windows = pd.DataFrame([
        {"name": "sn1", "kind": "sn", "mjd_start": 100.0, "mjd_end": 200.0, "source": "test"},
        {"name": "blank1", "kind": "blank", "mjd_start": 100.0, "mjd_end": 200.0, "source": "test"},
        {"name": "star1", "kind": "star", "mjd_start": 0.0, "mjd_end": 500.0, "source": "test"},
    ])
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / "gpu"
    common = dict(
        bundles=bundles,
        windows=windows,
        overrides=SMALL,
        bands="gr",
        fit_position="joint",
        reject=True,
        error_model=True,
        workers=2,
    )
    cpu_res = fb.fit_batch(**common, out_dir=cpu_dir, backend="cpu")
    gpu_res = fb.fit_batch(**common, out_dir=gpu_dir, backend="cupy", gpu_max_concurrent=1)

    assert (cpu_res["action"] == "done").all()
    assert (gpu_res["action"] == "done").all()

    cpu_cfg = json.loads((cpu_dir / fb.CONFIG_FILE).read_text())
    gpu_cfg = json.loads((gpu_dir / fb.CONFIG_FILE).read_text())
    assert gpu_cfg["config_digest"] == cpu_cfg["config_digest"]

    for name in ("sn1", "blank1", "star1"):
        for band in "gr":
            cm = json.loads((cpu_dir / f"{name}_{band}.json").read_text())
            gm = json.loads((gpu_dir / f"{name}_{band}.json").read_text())
            assert gm["backend"] == "cupy"
            assert cm["backend"] == "cpu"
            assert gm["config_digest"] == cm["config_digest"]
            assert gm["pos_status"] == cm["pos_status"]
            assert gm["reject_status"] == cm["reject_status"]
            assert gm["n_bad_pixels"] == cm["n_bad_pixels"]
            assert gm["n_rejected_window"] == cm["n_rejected_window"]
            assert gm["n_rejected_anchor"] == cm["n_rejected_anchor"]
            if gm.get("pos_east_arcsec") is not None:
                np.testing.assert_allclose(gm["pos_east_arcsec"], cm["pos_east_arcsec"], rtol=0.0, atol=1e-9)
                np.testing.assert_allclose(gm["pos_north_arcsec"], cm["pos_north_arcsec"], rtol=0.0, atol=1e-9)

            ct = pd.read_parquet(cpu_dir / f"{name}_{band}.parquet")
            gt = pd.read_parquet(gpu_dir / f"{name}_{band}.parquet")
            _assert_table_parity(
                gt,
                ct,
                rtol=1e-6,
                atol=1e-7,
                float_cols=("FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_POS", "SKY_FIT", "CHI2"),
                exact_cols=("EXPNUM", "IN_WINDOW", "NPIX", "FLUX_FLAG", "USED", "REJECT", "N_BAD"),
                label=f"batch[{name}_{band}]",
            )
            cc = load_covariance(cpu_dir / f"{name}_{band}_cov.npz")
            gc = load_covariance(gpu_dir / f"{name}_{band}_cov.npz")
            for key in ("flux_cov", "flux_cov_position", "flux_cov_total"):
                if key in cc:
                    _assert_allclose_with_inf(gc[key], cc[key], rtol=1e-6, atol=1e-7,
                                              err_msg=f"batch[{name}_{band}]: {key}")
