"""Differential chromatic refraction: geometry, the switch, and recovery of known displacements."""

import json

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import dcr
from campari.decam import fit_batch as fb
from campari.decam.bundle import StampSet, write_stampset
from campari.decam.dcr import DCRSettings
from campari.decam.runner import fit_bands, fit_stampset
from campari.decam.simulate import PIXEL_SCALE, simulate_stampset

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
SMALL = {CAMPARI + "cutout_size": 25, GRID + "subsize": 25, GRID + "cutoff": 10, GRID + "spacing": 1.5}
REJECT = {CAMPARI + "decam.reject.enabled": True}
RA, DEC = 35.0, -6.0
NIGHTS = 56900.0 + np.concatenate([np.linspace(0, 90, 10), np.linspace(103, 197, 24)]).round()
# From early evening to morning, so that hour angles of both signs and tan(z) up to about 1.5 occur.
MJDS = NIGHTS + np.linspace(0.12, 0.37, len(NIGHTS))[np.random.default_rng(5).permutation(len(NIGHTS))]
WINDOW = (57000.0, 57100.0)
WIDE = {"g": 1.0, "r": 1.0}


def refracted(amplitude_px, seed=0, band="g", peak=300.0, **kwargs):
    """A light curve whose source is displaced by amplitude_px * tan(z) towards the zenith, by way of the WCS headers.

    The WCS is moved, so a host would be displaced as well: simulate without one.
    """
    stampset, truth = simulate_stampset(ra=RA, dec=DEC, mjds=MJDS, band=band, seed=seed, rotation_deg=40.0,
                                        lightcurve=lambda mjd: peak * (mjd > WINDOW[0]), **kwargs)
    vectors = amplitude_px * dcr.zenith_vectors(RA, DEC, stampset.epochs["mjd"], stampset.epochs["exptime"])
    for k, (east, north) in enumerate(vectors):
        header = fits.Header.fromstring(stampset.wcs[k], sep="\n")
        cd = np.array([[header["CD1_1"], header["CD1_2"]], [header["CD2_1"], header["CD2_2"]]])
        # Degrees on the tangent plane, east positive, to pixels.
        shift = np.linalg.solve(cd, np.array([east, north]) * PIXEL_SCALE / 3600)
        header["CRPIX1"] -= shift[0]
        header["CRPIX2"] -= shift[1]
        stampset.wcs[k] = header.tostring(sep="\n")
    return stampset, truth


def scale_error(fit, truth):
    table = fit.table[fit.table["IN_WINDOW"]]
    flux = dict(zip(truth["expnum"], truth["fluxcal"]))
    true = np.array([flux[e] for e in table["EXPNUM"]])
    weight = true / table["FLUXERR_FIT"] ** 2
    return np.sum(weight * table["FLUXCAL"]) / np.sum(weight * true) - 1


# Geometry ------------------------------------------------------------------------------------------------------

def test_direction_to_known_cases():
    tan, east, north = dcr.direction_to(10.0, 0.0, [10.0, 11.0, 9.0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(tan, np.tan(np.radians(1.0)))
    np.testing.assert_allclose(east, [0, 1, -1], atol=1e-12)
    np.testing.assert_allclose(north, [1, 0, 0], atol=1e-12)
    assert dcr.direction_to(10.0, 20.0, 10.0, 20.0)[0] == pytest.approx(0, abs=1e-12)


def test_zenith_of_the_blanco():
    from astropy.time import Time
    mjd = 57000.2
    ra, dec = dcr.zenith_radec(mjd)
    # Declination of the zenith is the latitude, right ascension the sidereal time, up to precession since 2000.
    sidereal = Time(mjd, format="mjd").sidereal_time("mean", longitude=dcr.CTIO["lon"]).deg
    assert dec[0] == pytest.approx(dcr.CTIO["lat"], abs=0.12)
    assert (ra[0] - sidereal + 180) % 360 - 180 == pytest.approx(0, abs=0.25)
    # An equatorial field on the meridian is north of the zenith: refraction moves a blue star south.
    vector = dcr.zenith_vectors(ra[0], 0.0, mjd, 0.0)[0]
    assert vector[1] == pytest.approx(-np.tan(np.radians(30.17)), abs=0.01) and abs(vector[0]) < 0.01
    # East of the meridian (rising) the zenith is to the west.
    assert dcr.zenith_vectors(ra[0] + 45, 0.0, mjd, 0.0)[0, 0] < -0.5


def test_airmass_of_a_real_exposure():
    """DES exposure 229390 of field C3: its header has AIRMASS 1.38."""
    vector = dcr.zenith_vectors(53.20801696, -28.69032912, 56536.25712423, 200.0)[0]
    assert np.sqrt(1 + vector @ vector) == pytest.approx(1.38, abs=0.01)
    assert vector[0] < 0  # the field is rising
    assert dcr.mid_exposure(1.0, 86400.0) == 1.5


def test_settings():
    assert not DCRSettings().enabled and DCRSettings(validation_px=0.1).enabled
    assert DCRSettings("fit").amplitude("g") == 0 and DCRSettings("fit", gi=np.nan).amplitude("g") == 0
    for band in "griz":
        values = [DCRSettings("colour", gi=c).amplitude(band) for c in (-1, 0.0, 1.0, 3.0, 9)]
        assert values[0] > values[2] > values[3] >= values[4] and values[0] > 0 > values[3]
    assert dcr.amplitude_of_colour("g", 0.52) == dcr.AMPLITUDE_PX["g"][3]
    for bad in (dict(mode="on"), dict(mode="colour"), dict(mode="colour", gi=np.nan),
                dict(prior_sigma_px={"g": 0.0})):
        with pytest.raises(ValueError):
            DCRSettings(**bad)


# The fit -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [{}, REJECT])
@pytest.mark.parametrize("fit_position", [False, True])
def test_off_is_bit_identical(extra, fit_position):
    stampset, _ = refracted(0.2, seed=1)
    run = dict(overrides=SMALL | extra, fit_position=fit_position)
    plain = fit_stampset(stampset, "g", *WINDOW, **run)
    off = fit_stampset(stampset, "g", *WINDOW, dcr=DCRSettings(), **run)
    pd.testing.assert_frame_equal(plain.table, off.table, check_exact=True)
    np.testing.assert_array_equal(plain.flux_cov, off.flux_cov)
    assert "DCR_PX" not in off.table


@pytest.mark.parametrize("extra", [{}, REJECT])
@pytest.mark.parametrize("amplitude", [-0.25, 0.25])
def test_known_amplitude_is_recovered(amplitude, extra):
    stampset, truth = refracted(amplitude, noiseless=True)
    settings = DCRSettings("fit", prior_sigma_px=WIDE)
    run = dict(overrides=SMALL | extra, fit_position=True)
    fit = fit_stampset(stampset, "g", *WINDOW, dcr=settings, **run)
    assert fit.position.status == "converged"
    assert fit.position.amplitudes[0] / PIXEL_SCALE == pytest.approx(amplitude, abs=0.01)
    np.testing.assert_allclose(fit.position.offset, 0, atol=0.01 * PIXEL_SCALE)
    without = fit_stampset(stampset, "g", *WINDOW, **run)
    assert abs(scale_error(fit, truth)) < 3e-4 and scale_error(without, truth) < -6e-4

    used = fit.table["IN_WINDOW"]
    tan = np.hypot(*dcr.zenith_vectors(RA, DEC, fit.table["MJD"], 90.0).T)
    np.testing.assert_allclose(fit.table["DCR_PX"][used], (amplitude * tan)[used], atol=0.02)
    assert fit.table["DCR_PX"][~used].isna().all()


def test_uncertainty_of_the_amplitude():
    settings, pulls = DCRSettings("fit", prior_sigma_px=WIDE), []
    for seed in range(8):
        fit = fit_stampset(refracted(0.2, seed=20 + seed, peak=100.0)[0], "g", *WINDOW, overrides=SMALL,
                           fit_position=True, dcr=settings)
        position = fit.position
        pulls.append((position.amplitudes[0] / PIXEL_SCALE - 0.2) / (np.sqrt(position.cov_full[2, 2]) / PIXEL_SCALE))
        rows = fit.table[fit.table["IN_WINDOW"]]
        np.testing.assert_allclose(np.sqrt(np.diag(fit.flux_cov_position)), rows["FLUXERR_POS"], rtol=1e-9)
    assert np.sum(np.square(pulls)) < 26.1  # 0.1% tail for 8 degrees of freedom


def test_colour_fixes_the_amplitude():
    gi = 0.0
    amplitude = dcr.amplitude_of_colour("g", gi)
    stampset, truth = refracted(amplitude, noiseless=True)
    fits_ = [fit_stampset(stampset, "g", *WINDOW, overrides=SMALL, fit_position=moving,
                          dcr=DCRSettings("colour", gi=gi)) for moving in (False, True)]
    for fit in fits_:
        assert abs(scale_error(fit, truth)) < 3e-4
    assert fits_[0].position is None and fits_[1].position.amplitudes == ()
    np.testing.assert_allclose(fits_[1].position.offset, 0, atol=0.01 * PIXEL_SCALE)
    # On a faint source the amplitude stays at the value of its colour.
    faint, _ = refracted(amplitude, peak=2.0, seed=3)
    fit = fit_stampset(faint, "g", *WINDOW, overrides=SMALL, fit_position=True, dcr=DCRSettings("fit", gi=gi))
    assert fit.position.status == "low_snr"
    assert fit.position.amplitudes[0] / PIXEL_SCALE == pytest.approx(amplitude)


@pytest.mark.parametrize("extra", [{}, {CAMPARI + "decam.position.light_curve_days": 20}])
def test_bands_share_the_position_but_not_the_amplitude(extra):
    truth = {"g": 0.25, "r": -0.1}
    sets = [refracted(a, seed=40 + k, band=b)[0] for k, (b, a) in enumerate(truth.items())]
    sets[1].epochs["expnum"] += 1000
    stampset = StampSet.concatenate(sets, attrs=sets[0].attrs)
    fits_ = fit_bands(stampset, "gr", *WINDOW, overrides=SMALL | extra, fit_position=True,
                      dcr=DCRSettings("fit", prior_sigma_px=WIDE))
    position = fits_["g"].position
    assert fits_["r"].position is position and position.cov_full.shape == (4, 4)
    for k, amplitude in enumerate(truth.values()):
        assert position.amplitudes[k] / PIXEL_SCALE == pytest.approx(amplitude, abs=0.05)
    np.testing.assert_array_equal(position.cov, position.cov_full[:2, :2])


def test_validation_displacement_on_a_host():
    """A source without refraction, displaced on purpose, shows just that amplitude, also on a host."""
    stampset, truth = simulate_stampset(ra=RA, dec=DEC, mjds=MJDS, band="g", noiseless=True, host_flux=1200.0,
                                        lightcurve=lambda mjd: 300.0 * (mjd > WINDOW[0]))
    fit = fit_stampset(stampset, "g", *WINDOW, overrides=SMALL, fit_position=True,
                       dcr=DCRSettings("fit", validation_px=0.2, prior_sigma_px=WIDE))
    assert fit.position.amplitudes[0] / PIXEL_SCALE == pytest.approx(0.2, abs=0.01)
    assert abs(scale_error(fit, truth)) < 5e-4
    wrong = fit_stampset(stampset, "g", *WINDOW, overrides=SMALL, dcr=DCRSettings(validation_px=0.2))
    assert scale_error(wrong, truth) < -1e-3


def test_validation_displacement_in_two_bands_with_the_default_priors():
    """The bands share the position, so the displacement must be in the proportions that the priors expect."""
    sets = [simulate_stampset(ra=RA, dec=DEC, mjds=MJDS, band=band, noiseless=True, seed=k,
                              lightcurve=lambda mjd: 3000.0 * (mjd > WINDOW[0]))[0] for k, band in enumerate("gr")]
    sets[1].epochs["expnum"] += 1000
    fits_ = fit_bands(StampSet.concatenate(sets, attrs=sets[0].attrs), "gr", *WINDOW, overrides=SMALL,
                      fit_position=True, dcr=DCRSettings("fit", validation_px=0.2))
    for amplitude, expected in zip(fits_["g"].position.amplitudes, (0.2, 0.05)):
        assert amplitude / PIXEL_SCALE == pytest.approx(expected, abs=0.01)
    assert DCRSettings(validation_px=0.2).validation("z") == pytest.approx(0.008)


def test_the_amplitude_needs_a_fitted_position():
    with pytest.raises(ValueError, match="together with the position"):
        fit_stampset(refracted(0.0)[0], "g", *WINDOW, overrides=SMALL, dcr=DCRSettings("fit"))


# fit_batch -----------------------------------------------------------------------------------------------------

def test_batch(tmp_path):
    for name, seed in (("blue", 50), ("other", 60)):
        stampset, _ = refracted(0.2, seed=seed)
        write_stampset(tmp_path / "bundles" / f"{name}.h5", stampset, "bundle", name=name)
    windows = pd.DataFrame({"name": ["blue", "other"], "mjd_start": WINDOW[0], "mjd_end": WINDOW[1], "source": "x"})
    colours = tmp_path / "colours.csv"
    colours.write_text("name,gi\nblue,0.1\nother,\n")
    run = dict(bundles=tmp_path / "bundles", windows=windows, overrides=SMALL, bands="g")

    fb.fit_batch(**run, out_dir=tmp_path / "off", fit_position="joint")
    assert "dcr" not in json.loads((tmp_path / "off" / fb.CONFIG_FILE).read_text())["photometry.campari"]
    marker = json.loads((tmp_path / "off" / "blue_g.json").read_text())
    assert not any(key.startswith("dcr") for key in marker)

    table = fb.fit_batch(**run, out_dir=tmp_path / "fit", fit_position="joint", dcr="fit",
                         dcr_colours=colours).set_index("name")
    assert (table["action"] == "done").all() and (table["dcr_mode"] == "fit").all()
    assert (np.abs(table["dcr_px"] - 0.2) < 4 * table["dcr_px_err"]).all()
    table = fb.fit_batch(**run, out_dir=tmp_path / "colour", dcr="colour", dcr_colours=colours).set_index("name")
    assert table.loc["blue", "dcr_px"] == pytest.approx(dcr.amplitude_of_colour("g", 0.1))
    assert table.loc["other", "action"] == "failed" and "no g-i" in table.loc["other", "message"]

    for bad, message in ((dict(dcr="fit"), "needs fit_position"), (dict(dcr="colour"), "needs dcr_colours"),
                         (dict(dcr="yes"), "dcr must be")):
        with pytest.raises(ValueError, match=message):
            fb.fit_batch(**run, out_dir=tmp_path / "bad", **bad)
