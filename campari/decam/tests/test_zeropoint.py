import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import zeropoint as zpt
from campari.decam.tests.test_targets import ccd_header

from decam_cosmology.calibration.psf import PSFExModel, add_stamp, psf_stamp

NX, NY = 2046, 4094
ZP = 30.5


def write_psf(path, fwhm=4.5, size=51, wing=0.02):
    """A PSFEx file with a spatially varying Moffat-like core and faint extended wings."""
    yy, xx = np.mgrid[:size, :size] - size // 2
    r2 = xx**2 + yy**2
    alpha = fwhm / 2 / np.sqrt(2 ** (1 / 3) - 1)
    core = (1 + r2 / alpha**2) ** -3.0
    core /= core.sum()
    halo = np.exp(-np.sqrt(r2) / 8.0)
    halo /= halo.sum()
    base = (1 - wing) * core + wing * halo
    # Degree-1 polynomial basis: constant, x, y. The gradient terms make the PSF broader along x and y.
    wide = np.exp(-r2 / 2 / 3.0**2)
    wide = wide / wide.sum() - core
    cube = np.array([base, 0.05 * wide, 0.03 * wide], dtype=np.float32)
    hdu = fits.BinTableHDU.from_columns([fits.Column(name="PSF_MASK", format=f"{cube.size}E",
                                                     dim=f"({size},{size},3)", array=cube[None])])
    h = hdu.header
    h["POLNAXIS"], h["POLNGRP"], h["POLDEG1"] = 2, 1, 1
    h["POLZERO1"], h["POLSCAL1"], h["POLZERO2"], h["POLSCAL2"] = NX / 2, NX, NY / 2, NY
    h["PSF_SAMP"], h["PSF_FWHM"] = 1.0, fwhm
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return PSFExModel(path)


@pytest.fixture
def model(tmp_path):
    return write_psf(tmp_path / "t.psf")


def inject(image, model, x, y, flux, mode=2.5):
    for xi, yi, f in zip(x, y, flux):
        stamp, ix, iy = psf_stamp(model, xi + 1, yi + 1, mode=mode)
        add_stamp(image, stamp, ix, iy, f)


def star_grid(rng, step=150):
    x, y = np.meshgrid(np.arange(100, NX - 60, step), np.arange(100, NY - 60, step))
    return x.ravel() + rng.uniform(-3, 3, x.size), y.ravel() + rng.uniform(-3, 3, x.size)


def test_noiseless_fluxes_and_sky_are_exact(model):
    x, y = np.array([100.2, 300.7, 500.5]), np.array([150.9, 3000.1, 222.5])
    flux = np.array([1e4, 3e5, 50.0])
    image = np.full((NY, NX), 7.5)
    inject(image, model, x, y, flux)
    out = zpt.measure_stars(image, None, model, x, y, sigma=10.0, gain=4.0)
    np.testing.assert_allclose(out["flux"], flux, rtol=1e-9)
    np.testing.assert_allclose(out["sky"], 7.5, rtol=1e-8)
    np.testing.assert_allclose(out["coverage"], 1.0)
    assert (out["flag"] == 0).all()


def test_estimator_matches_a_direct_least_squares_fit(model):
    rng = np.random.default_rng(1)
    x, y, r_fit = 60.3, 70.8, 9.0
    image = rng.normal(0, 10, (140, 130))
    inject(image, model, [x], [y], [5000.0])
    mask = np.zeros(image.shape, int)
    mask[70, 63], mask[74, 58] = 5, 1
    out = zpt.measure_stars(image, mask, model, [x], [y], 10.0, None, r_fit=r_fit)

    yy, xx = np.mgrid[:140, :130]
    use = (np.hypot(xx - x, yy - y) <= r_fit) & (mask == 0)
    psf = np.zeros(image.shape)
    inject(psf, model, [x], [y], [1.0])
    design = np.column_stack([psf[use], np.ones(use.sum())])
    coef, *_ = np.linalg.lstsq(design, image[use], rcond=None)
    err = 10.0 * np.sqrt(np.linalg.inv(design.T @ design)[0, 0])
    np.testing.assert_allclose([out["flux"][0], out["sky"][0], out["flux_err"][0]], [*coef, err], rtol=1e-9)


def test_errors_describe_the_scatter(model):
    rng = np.random.default_rng(2)
    x, y = star_grid(rng, step=90)
    gain, sigma = 4.0, 12.0
    signal = np.zeros((NY, NX))
    inject(signal, model, x, y, np.full(len(x), 2e4))
    image = rng.poisson(np.maximum(signal, 0) * gain) / gain + rng.normal(0, sigma, signal.shape)
    out = zpt.measure_stars(image, None, model, x, y, sigma, gain)
    pull = (out["flux"] - 2e4) / out["flux_err"]
    assert abs(pull.mean()) < 4 / np.sqrt(len(x))
    assert abs(pull.std() - 1) < 4 / np.sqrt(2 * len(x))


def test_mask_handling(model):
    x, y = np.array([100.0, 200.0, 300.0]), np.array([100.0, 100.0, 100.0])
    image = np.zeros((200, 400))
    inject(image, model, x, y, np.full(3, 1e4))
    mask = np.zeros(image.shape, int)
    mask[99:102, 200] = 7          # ignored code: pixel is used
    mask[99:102, 299:302] = 3      # saturated core: excluded and flagged
    image[99:102, 299:302] = 1e6
    out = zpt.measure_stars(image, mask, model, x, y, 10.0, 4.0)
    assert list(out["flag"]) == [0, 0, 1]
    np.testing.assert_allclose(out["flux"], 1e4, rtol=1e-6)


def test_positions_off_the_ccd_are_not_measured(model):
    out = zpt.measure_stars(np.zeros((100, 100)), None, model, [np.nan, 500.0, 50.0], [50.0, 50.0, -40.0], 1.0, 4.0)
    assert (out["flag"] == 2).all() and np.isnan(out["flux"]).all()


def test_catalogue_positions_prefer_gaia_then_ladder():
    ra, dec = np.array([10.0, 10.01, 10.02]), np.zeros(3)
    shift = 0.1 / 3600
    gaia = pd.DataFrame({"ra": [10.0 + shift], "dec": [0.0]})
    refs = {"DES_Y6": pd.DataFrame({"ra": [10.0, 10.01 + shift], "dec": [0.0, 0.0]})}
    new_ra, _, source = zpt.catalogue_positions(ra, dec, gaia, refs)
    assert list(source) == ["GAIA", "DES_Y6", "CENTROID"]
    np.testing.assert_allclose(new_ra, [10.0 + shift, 10.01 + shift, 10.02], rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------------------------------
# The package's driver fed with scene-model fluxes
# ----------------------------------------------------------------------------------------------------
@pytest.fixture
def synthetic_ccd(model, tmp_path, monkeypatch):
    """Factory: a CCD of injected standards, solved through the package driver with a mock catalogue."""
    from decam_cosmology.calibration import recalibrate
    from decam_cosmology.calibration.passbands import passband_keys
    from decam_cosmology.calibration.zeropoint import fgcm_term
    from decam_cosmology.config import PipelineConfig

    def solve(plane=0.0, n_max=None, seed=3):
        rng = np.random.default_rng(seed)
        header = ccd_header()
        header["CCDNUM"], header["DETPOS"], header["AIRMASS"] = 41, "N10", 1.4
        header["EXPTIME"], header["ESATUR"] = 150.0, 40000.0
        x, y = star_grid(rng)
        if n_max:
            pick = rng.choice(len(x), n_max, replace=False)
            x, y = x[pick], y[pick]
        n = len(x)
        mag = rng.uniform(17.0, 20.5, n)
        fnu = rng.normal(1.5e-4, 1e-4, n)
        band = passband_keys("r", 41, airmass=1.4)
        natural = mag - fgcm_term(fnu, band["I10OBS"], band["I10STD"])
        zp_true = ZP + plane * (x + 1 - (NX + 1) / 2) / (NX / 2)
        flux = 10 ** (-0.4 * (natural - zp_true))
        sigma, gain = 12.0, 4.0
        signal = np.zeros((NY, NX))
        inject(signal, model, x, y, flux)
        image = rng.poisson(np.maximum(signal, 0) * gain) / gain + rng.normal(0, sigma, signal.shape)
        smp = zpt.measure_stars(image, None, model, x, y, sigma, gain)

        from astropy.wcs import WCS
        ra, dec = WCS(header).all_pix2world(x, y, 0)
        refs = {"DES_Y6": pd.DataFrame({"id": [str(i) for i in range(n)], "ra": ra, "dec": dec, "mag": mag,
                                        "emag": 0.003, "survey": "DES_Y6", "color": 0.5, "gi": 1.0, "fnu": fnu})}
        monkeypatch.setattr(recalibrate, "references", lambda *a, **k: refs)
        table = {"X_IMAGE": x + 1, "Y_IMAGE": y + 1, "XWIN_IMAGE": x + 1, "YWIN_IMAGE": y + 1, "XWIN_WORLD": ra,
                 "YWIN_WORLD": dec, "SNR_WIN": smp["flux"] / smp["flux_err"], "FWHM_IMAGE": np.full(n, 4.5),
                 "ELLIPTICITY": np.full(n, 0.05), "FLUX_MAX": smp["flux"] * 0.04, "FLAGS": np.zeros(n, int),
                 "MASKED": np.zeros(n, bool)}
        path = zpt.write_phot_table(tmp_path / f"p{plane}.phot.fits", table, header, smp, smp, "r", model.path,
                                    "trunc2.5", 4.5)
        return zpt.solve_zeropoint(path, "r", PipelineConfig(), refs)

    return solve


def test_zeropoint_recovered(synthetic_ccd):
    solved = synthetic_ccd()
    zp, err = solved.at(1000.0, 2000.0)
    assert abs(zp - ZP) < 4 * err and err < 0.005
    assert solved.ladder == "DES_Y6" and solved.nstar >= 20
    used = solved.stars[solved.stars["below_snr_cap"]]
    assert used["snr_win"].max() <= 250          # the package's cap for a 150 s exposure
    assert abs(np.average(used["residual"], weights=1 / (used["inst_err"]**2 + 1e-4))) < 0.002


def test_spatial_plane_recovered(synthetic_ccd):
    solved = synthetic_ccd(plane=0.03)
    assert solved.cards["ZPSPAT"]
    zp, _ = solved.at(np.array([0.0, NX - 1.0]), np.array([2000.0, 2000.0]))
    np.testing.assert_allclose(zp, [ZP - 0.03, ZP + 0.03], atol=0.006)


def test_too_few_standards(synthetic_ccd):
    with pytest.raises(zpt.ZeropointFailed):
        synthetic_ccd(n_max=6)


def test_psf_model_error_cancels(model, tmp_path):
    """Fluxes from a wrong PSF model are biased, but calibrated magnitudes of faint sources are not."""
    rng = np.random.default_rng(5)
    wrong = write_psf(tmp_path / "wrong.psf", fwhm=5.0, wing=0.0)
    x, y = star_grid(rng, step=200)
    flux = 10 ** rng.uniform(2.5, 5, len(x))
    image = np.zeros((NY, NX))
    inject(image, model, x, y, flux)
    out = zpt.measure_stars(image, None, wrong, x, y, 1.0, None)
    ratio = out["flux"] / flux
    assert abs(ratio.mean() - 1) > 0.02
    bright = flux > 1e4
    assert abs(ratio[~bright].mean() / ratio[bright].mean() - 1) < 0.002


def test_gaia_zeropoint_offset():
    stars = pd.DataFrame({
        "pos_source": ["GAIA", "GAIA", "DES_Y6", "DES_Y6"],
        "residual": [0.001, 0.001, -0.003, -0.003],
        "inst_err": [0.002, 0.002, 0.002, 0.002],
        "ref_err": [0.002, 0.002, 0.002, 0.002],
        "below_snr_cap": [True, True, True, True],
    })
    delta, n_all, n_gaia = zpt.gaia_zeropoint_offset(stars)
    assert (n_all, n_gaia) == (4, 2)
    assert delta == pytest.approx(-0.002, abs=1e-9)
    assert np.isnan(zpt.gaia_zeropoint_offset(pd.DataFrame())[0])
