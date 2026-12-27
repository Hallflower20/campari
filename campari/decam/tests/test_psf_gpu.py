"""Tests for campari.decam.psf_gpu: fork safety, eligibility checks, and GPU Lanczos-3 parity."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from campari.decam.psf import PSFExGridPSF, PSFHandle
from campari.decam import psf_gpu
from campari.decam.psf_gpu import (
    can_use_gpu_psf,
    has_cupy_package,
    is_cupy_available,
    render_static_scene_gpu,
    render_transient_batch_gpu,
)
from campari.decam.simulate import moffat_grid


class _AffineWCS:
    """Minimal linear sky-to-pixel WCS supporting rotated / flipped orientations."""

    def __init__(self, ra0, dec0, x0, y0, cd_inv):
        self.ra0 = float(ra0)
        self.dec0 = float(dec0)
        self.cos_dec = float(np.cos(np.radians(self.dec0)))
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.cd_inv = np.asarray(cd_inv, dtype=np.float64)

    def world_to_pixel(self, ra, dec):
        ra_a = np.asarray(ra, dtype=np.float64)
        dec_a = np.asarray(dec, dtype=np.float64)
        dra = (ra_a - self.ra0) * self.cos_dec * 3600.0
        ddec = (dec_a - self.dec0) * 3600.0
        x = self.x0 + self.cd_inv[0, 0] * dra + self.cd_inv[0, 1] * ddec
        y = self.y0 + self.cd_inv[1, 0] * dra + self.cd_inv[1, 1] * ddec
        if ra_a.ndim == 0 and dec_a.ndim == 0:
            return float(x), float(y)
        return x, y


def _skewed_handle(fwhm=4.2, size=25, samp=None, mode="trunc2.5"):
    """Asymmetric PSFEx grid so transposed or mirrored implementations fail."""
    grid, default_samp = moffat_grid(fwhm, size=size)
    if samp is None:
        samp = default_samp
    y, x = np.indices(grid.shape)
    c = size // 2
    asym = grid * np.clip(1.0 + 0.04 * (x - c) + 0.025 * (y - c) - 0.002 * (x - c) * (y - c), 0.0, None)
    return PSFHandle(asym / asym.sum(), samp, fwhm, mode=mode)


def _make_images_and_wcs(handles, seed=42):
    rng = np.random.default_rng(seed)
    ra0, dec0 = 53.125, -27.81
    images = []
    wcs_list = []
    scale = 1.0 / 0.263  # px / arcsec
    for k, h in enumerate(handles):
        theta = rng.uniform(0.0, 2.0 * np.pi)
        flip = -1.0 if (k % 2 == 0) else 1.0
        c, s = np.cos(theta), np.sin(theta)
        cd_inv = scale * np.array([[flip * c, -flip * s], [s, c]])
        x_cen = 32.0 + rng.uniform(-3.0, 3.0)
        y_cen = 32.0 + rng.uniform(-3.0, 3.0)
        images.append(SimpleNamespace(psf_handle=h, band="r", observation_id=str(1000 + k), sca=k + 1))
        wcs_list.append(_AffineWCS(ra0, dec0, x_cen, y_cen, cd_inv))
    return ra0, dec0, images, wcs_list


def _cpu_static_scene(images, wcs_list, ra_obj, dec_obj, ra_grid, dec_grid, stamp_size, rows_list, galaxy_stamp_mode=None):
    ra_g = np.atleast_1d(np.asarray(ra_grid, dtype=np.float64)).ravel()
    dec_g = np.atleast_1d(np.asarray(dec_grid, dtype=np.float64)).ravel()
    out = []
    for im, wcs, sel in zip(images, wcs_list, rows_list):
        x_loc, y_loc = wcs.world_to_pixel(ra_obj, dec_obj)
        x0 = int(np.floor(float(x_loc) + 0.5))
        y0 = int(np.floor(float(y_loc) + 0.5))
        xs, ys = wcs.world_to_pixel(ra_g, dec_g)
        psf = PSFExGridPSF(
            image=im,
            stamp_size=stamp_size,
            stamp_mode=galaxy_stamp_mode,
            sed=None,
            _called_from_get_psf_object=True,
        )
        mat = psf.get_stamps(xs, ys, x0=x0, y0=y0)
        if isinstance(sel, slice) and sel == slice(None):
            out.append(mat)
        else:
            out.append(mat[np.asarray(sel, dtype=bool).ravel()])
    return out


# ---------------------------------------------------------------------------
# CPU-only tests (always run, never initialize CUDA)
# ---------------------------------------------------------------------------
def test_import_is_fork_safe():
    code = (
        "import sys; "
        "from types import SimpleNamespace; "
        "import campari.decam.psf_gpu as pg; "
        "pg.has_cupy_package(); "
        "pg.can_use_gpu_psf([SimpleNamespace(psf_handle=object())], 'PSFExGridPSF', 'PSFExGridPSF'); "
        "assert 'cupy' not in sys.modules, 'cupy was imported eagerly!'"
    )
    res = subprocess.run([sys.executable, "-s", "-P", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_has_cupy_package_matches_find_spec():
    expected = importlib.util.find_spec("cupy") is not None
    assert has_cupy_package() is expected


def test_can_use_gpu_psf_conditions():
    img_ok = SimpleNamespace(psf_handle=object())
    img_no = SimpleNamespace()
    img_none = SimpleNamespace(psf_handle=None)

    assert can_use_gpu_psf([img_ok], "PSFExGridPSF", "PSFExGridPSF") is True
    assert (
        can_use_gpu_psf(
            [img_ok, img_ok],
            "PSFExGridPSF",
            "PSFExGridPSF",
            galaxy_kwargs={"stamp_size": 33, "stamp_mode": "trunc2.5", "sed": None},
            transient_kwargs={"stamp_mode": "clip"},
        )
        is True
    )
    assert can_use_gpu_psf([], "PSFExGridPSF", "PSFExGridPSF") is False
    assert can_use_gpu_psf(None, "PSFExGridPSF", "PSFExGridPSF") is False
    assert can_use_gpu_psf([img_ok, img_no], "PSFExGridPSF", "PSFExGridPSF") is False
    assert can_use_gpu_psf([img_ok, img_none], "PSFExGridPSF", "PSFExGridPSF") is False
    assert can_use_gpu_psf([img_ok], "gaussian", "PSFExGridPSF") is False
    assert can_use_gpu_psf([img_ok], "PSFExGridPSF", "gaussian") is False
    assert can_use_gpu_psf([img_ok], "PSFExGridPSF", "PSFExGridPSF", prebuilt_psf=np.zeros((1, 1))) is False
    assert can_use_gpu_psf([img_ok], "PSFExGridPSF", "PSFExGridPSF", prebuilt_sn=[np.zeros(1)]) is False
    assert (
        can_use_gpu_psf([img_ok], "PSFExGridPSF", "PSFExGridPSF", galaxy_kwargs={"unknown": 1})
        is False
    )
    assert (
        can_use_gpu_psf([img_ok], "PSFExGridPSF", "PSFExGridPSF", transient_kwargs={"sigmax": 1.0})
        is False
    )


# ---------------------------------------------------------------------------
# GPU tests (skipped gracefully when no CUDA GPU is attached)
# ---------------------------------------------------------------------------
gpu_required = pytest.mark.skipif(not is_cupy_available(), reason="CUDA GPU not available")


@gpu_required
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("override_mode", [None, "trunc2.5", "clip"])
def test_static_scene_exact_parity_mixed_groups(dtype, override_mode):
    handles = [
        _skewed_handle(fwhm=3.5, size=25, samp=0.5, mode="trunc2.5"),
        _skewed_handle(fwhm=5.8, size=25, samp=0.5, mode="trunc3.0"),
        _skewed_handle(fwhm=4.2, size=65, samp=0.5, mode="trunc2.5"),
        _skewed_handle(fwhm=7.1, size=65, samp=1.0, mode="trunc2.5"),
        _skewed_handle(fwhm=4.9, size=41, samp=0.75, mode="clip"),
        _skewed_handle(fwhm=6.3, size=65, samp=1.0, mode="clip"),
    ]
    ra0, dec0, images, wcs_list = _make_images_and_wcs(handles, seed=101)
    rng = np.random.default_rng(7)
    offsets_arcsec = rng.uniform(-5.5, 5.5, size=(2, 48))
    ra_grid = ra0 + offsets_arcsec[0] / (3600.0 * np.cos(np.radians(dec0)))
    dec_grid = dec0 + offsets_arcsec[1] / 3600.0

    stamp_size = 25
    rows_list = [slice(None)] * len(images)

    A_gpu, row_counts = render_static_scene_gpu(
        images,
        wcs_list,
        ra0,
        dec0,
        ra_grid,
        dec_grid,
        stamp_size,
        rows_list,
        galaxy_stamp_mode=override_mode,
        dtype=dtype,
    )
    assert A_gpu.shape == (len(images), stamp_size * stamp_size, 48)
    assert A_gpu.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(row_counts, np.full(len(images), stamp_size * stamp_size, dtype=np.int64))

    ref_list = _cpu_static_scene(
        images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list, galaxy_stamp_mode=override_mode
    )
    A_host = A_gpu.get()
    for i, ref in enumerate(ref_list):
        if dtype == "float32":
            ref_cmp = ref.astype(np.float32)
            max_diff = float(np.max(np.abs(A_host[i] - ref_cmp)))
            assert max_diff <= np.finfo(np.float32).eps, f"Epoch {i}: float32 max|diff|={max_diff}"
        else:
            max_diff = float(np.max(np.abs(A_host[i] - ref)))
            assert max_diff < 5e-16, f"Epoch {i}: float64 max|diff|={max_diff}"


@gpu_required
def test_static_scene_rows_masks_and_padding():
    handles = [
        _skewed_handle(fwhm=4.1, size=25, samp=0.5, mode="trunc2.5"),
        _skewed_handle(fwhm=4.8, size=25, samp=0.5, mode="trunc2.5"),
        _skewed_handle(fwhm=5.2, size=65, samp=1.0, mode="clip"),
        _skewed_handle(fwhm=3.9, size=25, samp=0.5, mode="trunc2.5"),
    ]
    ra0, dec0, images, wcs_list = _make_images_and_wcs(handles, seed=202)
    rng = np.random.default_rng(11)
    stamp_size = 19
    npix = stamp_size * stamp_size
    rows_list = [
        slice(None),
        rng.random(npix) > 0.45,
        (rng.random((stamp_size, stamp_size)) > 0.7),
        np.zeros(npix, dtype=bool),
    ]
    ra_grid = ra0 + rng.uniform(-3.0, 3.0, 20) / (3600.0 * np.cos(np.radians(dec0)))
    dec_grid = dec0 + rng.uniform(-3.0, 3.0, 20) / 3600.0

    A_gpu, row_counts = render_static_scene_gpu(
        images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list, dtype="float64"
    )
    expected_counts = np.array([npix, int(rows_list[1].sum()), int(rows_list[2].sum()), 0], dtype=np.int64)
    np.testing.assert_array_equal(row_counts, expected_counts)
    assert A_gpu.shape == (4, npix, 20)

    ref_list = _cpu_static_scene(images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list)
    A_host = A_gpu.get()
    for i, ref in enumerate(ref_list):
        rc = int(row_counts[i])
        if rc > 0:
            assert float(np.max(np.abs(A_host[i, :rc, :] - ref))) < 5e-16
        if rc < npix:
            assert np.all(A_host[i, rc:, :] == 0.0)


@gpu_required
def test_static_scene_edge_cases():
    handles = [_skewed_handle(fwhm=4.0, size=25, samp=0.5, mode="trunc2.5")]
    ra0, dec0, images, wcs_list = _make_images_and_wcs(handles, seed=303)

    # N == 0
    A0, rc0 = render_static_scene_gpu([], [], ra0, dec0, [ra0], [dec0], 15, [], dtype="float32")
    assert A0.shape == (0, 0, 1)
    assert A0.dtype == np.float32
    assert rc0.shape == (0,) and rc0.dtype == np.int64

    # G == 0
    Ag0, rcg0 = render_static_scene_gpu(images, wcs_list, ra0, dec0, [], [], 15, [slice(None)], dtype="float64")
    assert Ag0.shape == (1, 225, 0)
    assert Ag0.dtype == np.float64
    np.testing.assert_array_equal(rcg0, np.array([225], dtype=np.int64))

    # G == 1 (scalar ra_grid/dec_grid)
    A1, rc1 = render_static_scene_gpu(images, wcs_list, ra0, dec0, ra0, dec0, 15, [slice(None)], dtype="float64")
    ref1 = _cpu_static_scene(images, wcs_list, ra0, dec0, [ra0], [dec0], 15, [slice(None)])[0]
    assert A1.shape == (1, 225, 1)
    assert float(np.max(np.abs(A1.get()[0] - ref1))) < 5e-16

    # R_max == 0 (all masks False)
    A_empty, rc_empty = render_static_scene_gpu(
        images, wcs_list, ra0, dec0, [ra0], [dec0], 15, [np.zeros(225, dtype=bool)], dtype="float32"
    )
    assert A_empty.shape == (1, 0, 1)
    np.testing.assert_array_equal(rc_empty, np.array([0], dtype=np.int64))

    # Far-away grid point outside cutout -> all zeros
    A_far, _ = render_static_scene_gpu(
        images, wcs_list, ra0, dec0, [ra0 + 0.05], [dec0], 11, [slice(None)], dtype="float64"
    )
    assert np.all(A_far.get() == 0.0)


@gpu_required
def test_static_scene_chunking_and_dense_fallback(monkeypatch):
    handles = [_skewed_handle(fwhm=4.0 + 0.3 * k, size=25, samp=0.5, mode="trunc2.5") for k in range(5)]
    ra0, dec0, images, wcs_list = _make_images_and_wcs(handles, seed=404)
    rng = np.random.default_rng(19)
    ra_grid = ra0 + rng.uniform(-3.0, 3.0, 15) / (3600.0 * np.cos(np.radians(dec0)))
    dec_grid = dec0 + rng.uniform(-3.0, 3.0, 15) / 3600.0
    stamp_size = 17
    rows_list = [slice(None) if k % 2 == 0 else (rng.random(stamp_size**2) > 0.3) for k in range(5)]

    ref_list = _cpu_static_scene(images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list)

    # Force multi-chunk fused kernel path
    monkeypatch.setattr(psf_gpu, "_MAX_STAMPS_PER_CHUNK", 20)
    A_chunk, rc_chunk = render_static_scene_gpu(
        images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list, dtype="float64"
    )
    A_chunk_h = A_chunk.get()
    for i, ref in enumerate(ref_list):
        assert float(np.max(np.abs(A_chunk_h[i, : rc_chunk[i], :] - ref))) < 5e-16

    # Force dense CuPy fallback path
    monkeypatch.setattr(psf_gpu, "_MAX_SMEM_SDIM", 0)
    A_dense, rc_dense = render_static_scene_gpu(
        images, wcs_list, ra0, dec0, ra_grid, dec_grid, stamp_size, rows_list, dtype="float64"
    )
    A_dense_h = A_dense.get()
    np.testing.assert_array_equal(rc_dense, rc_chunk)
    for i, ref in enumerate(ref_list):
        assert float(np.max(np.abs(A_dense_h[i, : rc_dense[i], :] - ref))) < 5e-16


@gpu_required
@pytest.mark.parametrize("override_mode", [None, "clip", "trunc2.0"])
def test_transient_batch_exact_parity(override_mode, monkeypatch):
    handles = [
        _skewed_handle(fwhm=3.6, size=25, samp=0.5, mode="trunc2.5"),
        _skewed_handle(fwhm=5.1, size=65, samp=1.0, mode="trunc2.5"),
        _skewed_handle(fwhm=4.4, size=41, samp=0.75, mode="clip"),
        _skewed_handle(fwhm=6.2, size=65, samp=0.5, mode="trunc3.0"),
    ]
    ra0, dec0, images, wcs_list = _make_images_and_wcs(handles, seed=505)
    step = 0.01  # arcsec
    offset = (0.12, -0.07)
    east = offset[0] + step * np.array([0.0, 1.0, -1.0, 0.0, 0.0])
    north = offset[1] + step * np.array([0.0, 0.0, 0.0, 1.0, -1.0])
    ra_5 = ra0 + (east / 3600.0) / np.cos(np.radians(dec0))
    dec_5 = dec0 + north / 3600.0

    n_det = len(images)
    stamp_size = 27
    x0_det = np.empty(n_det, dtype=np.int64)
    y0_det = np.empty(n_det, dtype=np.int64)
    xs_5 = np.empty((n_det, 5), dtype=np.float64)
    ys_5 = np.empty((n_det, 5), dtype=np.float64)
    ref_t = np.empty((n_det, stamp_size * stamp_size), dtype=np.float64)
    ref_d = np.empty((n_det, stamp_size * stamp_size, 2), dtype=np.float64)

    for i, (im, wcs) in enumerate(zip(images, wcs_list)):
        xc, yc = wcs.world_to_pixel(ra0, dec0)
        x0_det[i] = int(np.floor(float(xc) + 0.5))
        y0_det[i] = int(np.floor(float(yc) + 0.5))
        xs_5[i], ys_5[i] = wcs.world_to_pixel(ra_5, dec_5)
        psf = PSFExGridPSF(
            image=im,
            stamp_size=stamp_size,
            stamp_mode=override_mode,
            sed=None,
            _called_from_get_psf_object=True,
        )
        stamps = psf.get_stamps(xs_5[i], ys_5[i], x0=int(x0_det[i]), y0=int(y0_det[i]))
        ref_t[i] = stamps[:, 0]
        ref_d[i] = (stamps[:, [1, 3]] - stamps[:, [2, 4]]) / (2.0 * step)

    t_gpu, d_gpu = render_transient_batch_gpu(
        images, x0_det, y0_det, xs_5, ys_5, stamp_size, step=step, transient_stamp_mode=override_mode
    )
    assert t_gpu.shape == (n_det, stamp_size * stamp_size)
    assert d_gpu.shape == (n_det, stamp_size * stamp_size, 2)
    assert t_gpu.dtype == np.float64 and d_gpu.dtype == np.float64
    assert float(np.max(np.abs(t_gpu.get() - ref_t))) < 5e-16
    assert float(np.max(np.abs(d_gpu.get() - ref_d))) < 5e-14

    # Also test dense fallback path for transient batch
    monkeypatch.setattr(psf_gpu, "_MAX_SMEM_SDIM", 0)
    t_dense, d_dense = render_transient_batch_gpu(
        images, x0_det, y0_det, xs_5, ys_5, stamp_size, step=step, transient_stamp_mode=override_mode
    )
    assert float(np.max(np.abs(t_dense.get() - ref_t))) < 5e-16
    assert float(np.max(np.abs(d_dense.get() - ref_d))) < 5e-14


@gpu_required
def test_transient_batch_empty():
    t_gpu, d_gpu = render_transient_batch_gpu([], [], [], np.empty((0, 5)), np.empty((0, 5)), 21, step=0.01)
    assert t_gpu.shape == (0, 441) and t_gpu.dtype == np.float64
    assert d_gpu.shape == (0, 441, 2) and d_gpu.dtype == np.float64


@gpu_required
def test_error_handling():
    h_ok = _skewed_handle()
    ra0, dec0, images, wcs_list = _make_images_and_wcs([h_ok], seed=606)

    with pytest.raises(ValueError, match="odd"):
        render_static_scene_gpu(images, wcs_list, ra0, dec0, [ra0], [dec0], 10, [slice(None)])

    with pytest.raises(ValueError, match="Unsupported dtype"):
        render_static_scene_gpu(images, wcs_list, ra0, dec0, [ra0], [dec0], 11, [slice(None)], dtype="float16")

    with pytest.raises(ValueError, match="psf_handle"):
        render_static_scene_gpu([SimpleNamespace()], wcs_list, ra0, dec0, [ra0], [dec0], 11, [slice(None)])

    # Zero-sum PSF grid -> valid_stamp is False -> ValueError matching PSFExGridPSF
    zero_handle = PSFHandle(np.zeros((11, 11)), 0.5, 4.0, mode="trunc2.5")
    zero_img = [SimpleNamespace(psf_handle=zero_handle)]
    with pytest.raises(ValueError, match="PSF rendering failed"):
        render_static_scene_gpu(zero_img, wcs_list, ra0, dec0, [ra0], [dec0], 11, [slice(None)])

    # Non-positive FWHM in trunc mode -> ValueError
    bad_fwhm = PSFHandle(h_ok.psf_grid, h_ok.psf_samp, 0.0, mode="trunc2.5")
    with pytest.raises(ValueError, match="PSF_FWHM"):
        render_static_scene_gpu([SimpleNamespace(psf_handle=bad_fwhm)], wcs_list, ra0, dec0, [ra0], [dec0], 11, [slice(None)])

    # NaN coordinates in transient batch -> ValueError
    xs_nan = np.full((1, 5), np.nan)
    ys_nan = np.full((1, 5), 32.0)
    with pytest.raises(ValueError, match="PSF rendering failed"):
        render_transient_batch_gpu(images, [32], [32], xs_nan, ys_nan, 11, step=0.01)

    # Zero step -> ValueError
    with pytest.raises(ValueError, match="step"):
        render_transient_batch_gpu(images, [32], [32], np.full((1, 5), 32.0), np.full((1, 5), 32.0), 11, step=0.0)
