"""PSFExGridPSF: geometry, normalisation and agreement with the package renderer."""

from types import SimpleNamespace

import numpy as np
import pytest
from decam_cosmology.calibration.psf import psf_stamp
from snappl.psf import PSF

from campari.decam.psf import PSFExGridPSF, PSFHandle, register_psf_class
from campari.decam.simulate import moffat_grid


def gaussian_handle(sigma=1.7, samp=0.9, size=25, **kwargs):
    r = (np.arange(size) - size // 2) * samp
    grid = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma ** 2))
    return PSFHandle(grid / grid.sum(), samp, 2.3548 * sigma, **kwargs)


def skewed_handle(**kwargs):
    """An asymmetric model, so that transposed or mirrored stamps cannot pass."""
    grid, samp = moffat_grid(4.2)
    y, x = np.indices(grid.shape)
    return PSFHandle(grid * (1 + 0.04 * (x - 12) + 0.02 * (y - 12)).clip(0), samp, 4.2, **kwargs)


def make_psf(handle, stamp_size=41, **kwargs):
    image = SimpleNamespace(psf_handle=handle, band="r")
    return PSF.get_psf_object("PSFExGridPSF", image=image, stamp_size=stamp_size, sed=None, **kwargs)


def test_registration():
    assert isinstance(make_psf(gaussian_handle()), PSFExGridPSF)
    register_psf_class("PSFExGridPSF", PSFExGridPSF)  # a second call must not wrap again
    gaussian = PSF.get_psf_object("gaussian", sigmax=1.0, sigmay=1.0, stamp_size=5)
    assert type(gaussian).__name__ == "GaussianPSF"
    with pytest.raises(KeyError):
        PSF.get_psf_object("no_such_psf")


def worst_centroid_error(psf):
    """Largest |centroid - requested position| in x or y over a grid of sub-pixel phases."""
    offsets = np.arange(41) - 20
    worst = 0.0
    for fx in np.linspace(-0.5, 0.5, 9):
        for fy in np.linspace(-0.5, 0.5, 9):
            stamp = psf.get_stamp(x=100 + fx, y=200 + fy, x0=100, y0=200)
            assert stamp.shape == (41, 41)
            worst = max(worst, abs(stamp.sum(axis=0) @ offsets / stamp.sum() - fx),
                        abs(stamp.sum(axis=1) @ offsets / stamp.sum() - fy))
    return worst


# The package's Lanczos-3 kernel has a nonzero first moment, so its centroids wander by up to 0.02 grid steps with
# sub-pixel phase. At 0.75 native pixels per grid step the wander averages out over the stamp, which leaves the
# coordinate conversions as the only thing tested. At 1.0 every pixel has the same phase and the wander is largest.
@pytest.mark.parametrize("mode", ["trunc2.5", "clip"])
@pytest.mark.parametrize("samp, tolerance", [(0.75, 1e-3), (1.0, 0.021)])
def test_centroid_follows_position(mode, samp, tolerance):
    assert worst_centroid_error(make_psf(gaussian_handle(samp=samp, mode=mode))) < tolerance


@pytest.mark.parametrize("mode", ["trunc2.5", "clip"])
def test_unit_sum_and_flux(mode):
    psf = make_psf(skewed_handle(mode=mode))
    assert psf.get_stamp(x=10.3, y=-4.2).sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(psf.get_stamp(x=10.3, y=-4.2, flux=250.0), 250 * psf.get_stamp(x=10.3, y=-4.2))


@pytest.mark.parametrize("mode, parsed", [("trunc2.5", 2.5), ("clip", None)])
@pytest.mark.parametrize("x, y", [(1000.3, 2000.8), (1000.5, 1999.5), (999.0, 2001.0)])
def test_matches_package_stamp(mode, parsed, x, y):
    handle = skewed_handle(mode=mode)
    got = make_psf(handle).get_stamp(x=x, y=y, x0=1000, y0=2000)
    ref, ix0, iy0 = psf_stamp(handle.model(), x + 1.0, y + 1.0, mode=parsed)
    ox, oy = ix0 - (1000 - 20), iy0 - (2000 - 20)
    expected = np.zeros((41, 41))
    expected[oy:oy + ref.shape[0], ox:ox + ref.shape[1]] = ref
    np.testing.assert_allclose(got, expected, atol=1e-15)


def test_batch_equals_loop():
    psf = make_psf(skewed_handle(), stamp_size=21)
    rng = np.random.default_rng(1)
    xs, ys = 50 + rng.uniform(-14, 14, 40), 60 + rng.uniform(-14, 14, 40)
    batch = psf.get_stamps(xs, ys, x0=50, y0=60)
    assert batch.shape == (441, 40)
    for k in range(40):
        np.testing.assert_allclose(batch[:, k], psf.get_stamp(x=xs[k], y=ys[k], x0=50, y0=60).ravel(), atol=1e-15)


def test_truncation_at_edges():
    """A small stamp is the matching part of a large one, and a far-away source gives an empty stamp."""
    big = make_psf(skewed_handle(), stamp_size=61)
    small = make_psf(skewed_handle(), stamp_size=11)
    for x, y in [(30.2, 40.1), (35.4, 40.0), (24.0, 47.3), (37.0, 33.0)]:
        full = big.get_stamp(x=x, y=y, x0=30, y0=40)
        part = small.get_stamp(x=x, y=y, x0=30, y0=40)
        np.testing.assert_array_equal(part, full[25:36, 25:36])
        assert part.sum() < 1
    assert not small.get_stamp(x=100.0, y=40.0, x0=30, y0=40).any()


def test_stamp_mode_argument_overrides_handle():
    clip = make_psf(skewed_handle(mode="trunc2.5"), stamp_mode="clip").get_stamp(x=0.2, y=0.1)
    np.testing.assert_array_equal(clip, make_psf(skewed_handle(mode="clip")).get_stamp(x=0.2, y=0.1))


def test_bad_arguments():
    with pytest.raises(ValueError, match="psf_handle"):
        PSF.get_psf_object("PSFExGridPSF", image=SimpleNamespace(band="r"), stamp_size=5)
    with pytest.raises(ValueError, match="odd"):
        make_psf(gaussian_handle(), stamp_size=10)
    with pytest.raises(TypeError, match="integers"):
        make_psf(gaussian_handle()).get_stamp(x=1.0, y=1.0, x0=1.0, y0=1)
    with pytest.raises(ValueError, match="non-finite"):
        PSFHandle(np.full((5, 5), np.nan), 1.0, 4.0)
