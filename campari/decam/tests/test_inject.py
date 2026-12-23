import types

import numpy as np
import pandas as pd
import pytest
from scipy.special import erf

from campari.decam import inject as ij
from campari.decam import zeropoint as zpt
from campari.decam.tests.test_zeropoint import inject as add_sources
from campari.decam.tests.test_zeropoint import write_psf

ZP, SIGMA, GAIN, SIZE = 30.5, 10.0, 4.0, 900


class FlatZeropoint:
    def at(self, x, y):
        return np.full(np.shape(x), ZP), np.full(np.shape(x), 0.003)


@pytest.fixture
def ccd(tmp_path):
    """A synthetic CCD: bright stars on a grid at x < 450, blank sky elsewhere."""
    rng = np.random.default_rng(5)
    model = write_psf(tmp_path / "t.psf")
    gx, gy = np.meshgrid(np.arange(60, 400, 80), np.arange(60, 860, 80))
    x, y = gx.ravel() + rng.uniform(-0.5, 0.5, gx.size), gy.ravel() + rng.uniform(-0.5, 0.5, gx.size)
    mag = rng.uniform(16.5, 18.0, x.size)
    signal = np.zeros((SIZE, SIZE))
    add_sources(signal, model, x, y, 10 ** (-0.4 * (mag - ZP)))
    image = rng.poisson(signal * GAIN) / GAIN + rng.normal(0, SIGMA, signal.shape)
    stars = pd.DataFrame({"row": np.arange(x.size), "x_fit": x, "y_fit": y, "ref_mag": mag + 0.01, "gray_term": 0.01,
                          "ref_id": [f"s{i}" for i in range(x.size)], "survives_clip": True, "pos_source": "GAIA"})
    detections = {"X_IMAGE": x + 1, "Y_IMAGE": y + 1, "FLUX_AUTO": 10 ** (-0.4 * (mag - ZP)),
                  "FLUX_MAX": np.full(x.size, 2e4)}
    return types.SimpleNamespace(image=image, mask=np.zeros(image.shape, np.int16), model=model, stars=stars,
                                 detections=detections)


def fakes(x, y, mag, inject="model", **columns):
    x = np.atleast_1d(x)
    return pd.DataFrame({"name": [f"F{i}" for i in range(len(x))], "x": x, "y": y, "mag": mag, "inject": inject,
                         **columns})


def run(ccd, table, zeropoint=FlatZeropoint(), image=None, **kwargs):
    options = dict(sigma=SIGMA, gain=GAIN, expnum=1, ccdnum=2, stars=ccd.stars, detections=ccd.detections,
                   saturation=6e4, seed=3) | kwargs
    return ij.inject_fakes(ccd.image if image is None else image, ccd.mask, ccd.model, zeropoint, table, **options)


def blank_grid(rng, step=70):
    gx, gy = np.meshgrid(np.arange(490, 860, step), np.arange(50, 860, step))
    return gx.ravel() + rng.uniform(-0.5, 0.5, gx.size), gy.ravel() + rng.uniform(-0.5, 0.5, gx.size)


@pytest.mark.parametrize("fwhm", [3.0, 4.5, 8.0])
@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.5, -0.5), (0.13, 0.37), (-0.29, 0.44)])
def test_shift_is_accurate_for_a_pixel_integrated_star(fwhm, shift):
    s = fwhm / 2.3548 * np.sqrt(2)

    def star(cx, cy, n=101):
        edges = np.arange(n + 1) - 0.5
        px, py = (np.diff(erf((edges - c) / s)) / 2 for c in (cx, cy))
        return np.outer(py, px)

    x, y = 50.21, 49.68
    moved = ij.sample_shifted(star(x, y), x - 0.21 + shift[0], y + 0.32 + shift[1], 20)
    truth = star(x - shift[0], y - shift[1])[30:71, 30:71]
    # A 3 px star is slightly undersampled for the kernel; its integrated flux is still good to 1e-4.
    np.testing.assert_allclose(moved, truth, atol=(6e-4 if fwhm < 4 else 1e-4) * truth.max())
    assert abs(moved.sum() - truth.sum()) < 1e-4
    assert abs((moved * truth).sum() / (truth**2).sum() - 1) < 2e-4


def test_integer_shift_copies_pixels_and_edges_are_refused():
    image = np.random.default_rng(0).normal(size=(60, 70))
    np.testing.assert_allclose(ij.sample_shifted(image, 33, 30, 10), image[20:41, 23:44], atol=1e-12)
    assert ij.sample_shifted(image, 15, 30, 10) is None


@pytest.mark.parametrize("kind", ij.KINDS)
def test_flux_is_conserved(ccd, kind):
    """Without photon noise the estimator returns the requested flux in the difference image."""
    x, y = blank_grid(np.random.default_rng(1))
    out, truth = run(ccd, fakes(x, y, 19.5, kind), gain=1e12)
    assert (truth["status"] == "injected").all()
    got = zpt.measure_stars(out - ccd.image, None, ccd.model, x, y, SIGMA, GAIN)
    ratio = got["flux"] / truth["flux_adu"] - 1
    assert np.abs(ratio).max() < (1e-7 if kind == "model" else 6e-3)     # 1e-7: photon noise at this gain
    assert abs(ratio.mean()) < 1e-3
    np.testing.assert_allclose(truth["fluxcal"], 10 ** (-0.4 * (19.5 - 27.5)), rtol=1e-9)
    if kind == "model":
        assert out[:, :400].tobytes() == ccd.image[:, :400].tobytes()
    else:
        assert truth["donor_id"].nunique() > 5
        # Catalogue and measured donor fluxes agree within the donors' photon noise.
        scatter = truth["flux_cat_adu"] / truth["flux_adu"] - 1
        assert 0 < scatter.std() < 0.01 and abs(scatter.mean()) < 0.003


@pytest.mark.parametrize("kind", ij.KINDS)
def test_photon_noise(ccd, kind):
    """Pulls of the recovered flux have unit scatter when the source dominates the noise."""
    x, y = blank_grid(np.random.default_rng(2), step=60)
    residuals = []
    for seed in range(4):
        out, truth = run(ccd, fakes(x, y, 19.2, kind), seed=seed)
        got = zpt.measure_stars(out - ccd.image, None, ccd.model, x, y, 1e-6, GAIN)
        residuals.append((got["flux"] - truth["flux_adu"]) / got["flux_err"])
    pull = np.concatenate(residuals)
    assert abs(pull.mean()) < 4 / np.sqrt(len(pull))
    # A transplant takes part of its shot noise from the donor, where it is already inside the truth.
    low = 0.9 if kind == "model" else np.sqrt(1 - ij.DONOR_MAX_SCALE) - 0.1
    assert low < pull.std() < 1.1


def test_noise_is_reproducible_and_independent_of_other_fakes(ccd):
    table = fakes([500.0, 600.0, 700.0], [300.0, 300.0, 300.0], 21.0, jitter_px=0.1)
    whole, t1 = run(ccd, table)
    part, t2 = run(ccd, table.iloc[[1]])
    box = np.s_[270:331, 570:631]
    np.testing.assert_array_equal(whole[box], part[box])
    assert t1["dx"][1] == t2["dx"][0] != 0
    other, _ = run(ccd, table, expnum=9)
    assert not np.array_equal(whole[box], other[box])


def test_inputs_are_not_modified(ccd):
    image, mask = ccd.image.copy(), ccd.mask.copy()
    ccd.mask[300, 505] = mask[300, 505] = 1
    for kind in ij.KINDS:
        out, truth = run(ccd, fakes([500.0, 700.0], [300.0, 300.0], 19.0, kind))
        assert out is not ccd.image and not np.array_equal(out, image)
        assert list(truth["status"]) == ["injected", "injected"]     # the bad pixel is outside the core
    np.testing.assert_array_equal(ccd.image, image)
    np.testing.assert_array_equal(ccd.mask, mask)


def test_statuses(ccd):
    ccd.mask[401, 500] = 5
    table = pd.concat([fakes([500.0, 600.0, -3.0, 899.2], [400.0, 400.0, 50.0, 500.0], [20.0, np.inf, 20.0, 20.0]),
                       fakes([700.0, 800.0], [400.0, 400.0], [14.0, 20.0], "transplant")], ignore_index=True)
    out, truth = run(ccd, table)
    assert list(truth["status"]) == ["masked", "zero_flux", "off_ccd", "injected", "no_donor", "injected"]
    assert list(truth.columns) == list(ij.TRUTH_COLUMNS)
    assert truth["flux_adu"][1] == 0 and truth["core_masked"][0]
    assert np.isnan(truth["flux_adu"][[2, 4]]).all()
    np.testing.assert_array_equal(out[370:431, 570:731], ccd.image[370:431, 570:731])

    out, truth = run(ccd, table, stars=None)
    assert list(truth["status"][4:]) == ["no_donor", "no_donor"]
    out, truth = run(ccd, table, zeropoint=None)
    assert set(truth["status"]) == {"off_ccd", "no_zeropoint"}
    np.testing.assert_array_equal(out, ccd.image)
    out, truth = run(ccd, table.iloc[:0])
    assert len(truth) == 0 and list(truth.columns) == list(ij.TRUTH_COLUMNS)


def test_bad_requests_are_refused(ccd):
    with pytest.raises(ValueError, match="unknown kind"):
        run(ccd, fakes([500.0], [300.0], 20.0, "psf"))
    with pytest.raises(ValueError, match="finite"):
        run(ccd, fakes([500.0], [300.0], np.nan))
    with pytest.raises(ValueError, match="model fakes only"):
        run(ccd, fakes([500.0], [300.0], 20.0, "transplant", psf_broaden=0.03))


def test_donor_selection(ccd):
    kwargs = dict(sigma=SIGMA, gain=GAIN, saturation=6e4)

    def ids():
        return set(ij.find_donors(ccd.image, ccd.mask, ccd.model, FlatZeropoint(), ccd.stars, ccd.detections,
                                  **kwargs)["id"])

    assert ids() == set(ccd.stars["ref_id"])
    ccd.detections["FLUX_MAX"][0] = 5e4                                      # near saturation
    ccd.stars.loc[1, "survives_clip"] = False                                # rejected as a standard
    ccd.mask[int(ccd.stars["y_fit"][2]) + 18, int(ccd.stars["x_fit"][2])] = 1    # bad pixel in the copied disc
    for name, value in (("X_IMAGE", ccd.stars["x_fit"][3] + 11), ("Y_IMAGE", ccd.stars["y_fit"][3] + 1),
                        ("FLUX_AUTO", 0.05 * ccd.detections["FLUX_AUTO"][3]), ("FLUX_MAX", 10.0)):
        ccd.detections[name] = np.append(ccd.detections[name], value)        # a neighbour
    assert set(ccd.stars["ref_id"]) - ids() == {"s0", "s1", "s2", "s3"}


def test_deliberate_errors(ccd):
    x, y = blank_grid(np.random.default_rng(4))

    def bias(**columns):
        out, truth = run(ccd, fakes(x, y, 19.5, **columns), gain=1e12)
        got = zpt.measure_stars(out - ccd.image, None, ccd.model, x, y, SIGMA, GAIN)
        return got["flux"] / truth["flux_adu"] - 1, truth

    shifted, truth = bias(jitter_px=0.1)
    assert 0.07 < np.std(np.append(truth["dx"], truth["dy"])) < 0.13
    assert -5e-3 < shifted.mean() < -3e-4 and shifted.max() < 1e-3
    broad, _ = bias(psf_broaden=0.03)
    assert -0.05 < broad.mean() < -0.02
    sharp, _ = bias(psf_broaden=-0.03)
    assert 0.02 < sharp.mean() < 0.05


def test_host_surface_brightness(ccd):
    flat = np.full(ccd.image.shape, 50.0)
    flat[300, 500] = 1e6
    good = np.ones(flat.shape, bool)
    good[300, 500] = False
    expected = 50.0 * 10 ** (-0.4 * (ZP - 27.5)) / ij.PIXEL_SCALE**2
    got = ij.host_surface_brightness(flat, good, ccd.model, 501.3, 299.6, ZP, "trunc2.5")
    np.testing.assert_allclose(got, expected, rtol=1e-9)
    _, truth = run(ccd, fakes([500.0], [600.0], 19.0), image=np.full(ccd.image.shape, 50.0))
    np.testing.assert_allclose(truth["host_sb_mag"], 27.5 - 2.5 * np.log10(expected), rtol=1e-9)
