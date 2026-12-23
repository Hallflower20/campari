"""DECamStampImage: WCS, masks, noise, cutouts and pickling."""

import multiprocessing
import pickle

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from campari.decam.bundle import MASK_NOCOVER
from campari.decam.image import DECamStampImage, bad_pixel_mask, shifted_header
from campari.decam.simulate import simulate_stampset, triangle_lightcurve

RA, DEC = 35.0, -6.0


@pytest.fixture
def stampset():
    return simulate_stampset(ra=RA, dec=DEC, mjds=[10.0, 20.0, 30.0], lightcurve=triangle_lightcurve(100, 5, 20, 40),
                             rotation_deg=5.0, seed=4)[0]


def tpv_header():
    """A DECam-like TPV header: 0.263 arcsec pixels, x along declination, and real distortion terms."""
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TPV", "DEC--TPV"
    header["CUNIT1"], header["CUNIT2"] = "deg", "deg"
    header["CRVAL1"], header["CRVAL2"] = RA, DEC
    header["CRPIX1"], header["CRPIX2"] = 5300.25, -4100.75
    header["CD1_1"], header["CD1_2"] = 1e-8, 7.2858e-5
    header["CD2_1"], header["CD2_2"] = -7.2858e-5, 2e-8
    for axis in (1, 2):
        for term, value in {0: -1.2e-3, 1: 1.007, 2: 2e-3, 4: -6e-3, 5: 4e-3, 6: -5e-3, 7: 8e-3, 8: 1e-3,
                            9: 7e-3, 10: -2e-3}.items():
            header[f"PV{axis}_{term}"] = value * (1 if axis == 1 or term else 0.7)
    header["RADESYS"] = "ICRS"
    return header


def test_target_lands_at_stamp_position(stampset):
    for k in range(len(stampset)):
        e = stampset.epochs[k]
        x, y = DECamStampImage.from_stampset(stampset, k).get_wcs().world_to_pixel(RA, DEC)
        assert x == pytest.approx(e["xc"] - e["x0"], abs=1e-6)
        assert y == pytest.approx(e["yc"] - e["y0"], abs=1e-6)


@pytest.mark.parametrize("sep", ["", "\n"])
def test_tpv_wcs_shift_is_exact(stampset, sep):
    header = tpv_header()
    full = WCS(header)
    ra, dec = (float(v) for v in full.pixel_to_world_values(812.37, 1507.81))
    stampset.wcs[0] = header.tostring(sep=sep)
    stampset.epochs["x0"][0], stampset.epochs["y0"][0] = 792, 1488
    image = DECamStampImage.from_stampset(stampset, 0)
    x, y = image.get_wcs().world_to_pixel(ra, dec)
    assert (x, y) == pytest.approx((812.37 - 792, 1507.81 - 1488), abs=1e-6)
    # Across the stamp, sky positions agree with the full-CCD WCS to a microarcsecond.
    yy, xx = np.mgrid[0:41:10, 0:41:10]
    got = np.array(image.get_wcs().pixel_to_world(xx.ravel(), yy.ravel()))
    expected = np.array(full.pixel_to_world_values(xx.ravel() + 792, yy.ravel() + 1488))
    np.testing.assert_allclose(got, expected, atol=1e-6 / 3600, rtol=0)


def test_header_shift_does_not_modify_the_original():
    header = tpv_header()
    shifted_header(header, 10, 20)
    assert (header["CRPIX1"], header["CRPIX2"]) == (5300.25, -4100.75)


def test_missing_radesys_defaults_to_icrs(stampset):
    header = fits.Header.fromstring(stampset.wcs[0], sep="\n")
    del header["RADESYS"]
    stampset.wcs[0] = header.tostring(sep="\n")
    x, _ = DECamStampImage.from_stampset(stampset, 0).get_wcs().world_to_pixel(RA, DEC)
    assert np.isfinite(x)


def test_bad_pixel_rule():
    data = np.zeros((3, 4))
    data[2] = [np.nan, np.inf, 1.0, 1.0]
    mask = np.array([[0, 1, 2, 3], [7, 8, 63, MASK_NOCOVER], [0, 0, 0, 7 + MASK_NOCOVER]])
    expected = np.array([[0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1]], dtype=bool)
    np.testing.assert_array_equal(bad_pixel_mask(data, mask), expected)
    # Ignoring more codes frees them, but never a pixel off the CCD.
    loose = bad_pixel_mask(data, mask, ignored_dq_codes=(1, 7, MASK_NOCOVER, 7 + MASK_NOCOVER))
    assert not loose[0, 1] and loose[1, 3] and loose[2, 3]


def test_noise_flags_and_metadata(stampset):
    stampset.image[0, 3, 5] = np.nan
    stampset.mask[0, 8, 9] = 7
    image = DECamStampImage.from_stampset(stampset, 0)
    bad = bad_pixel_mask(stampset.image[0], stampset.mask[0])
    assert bad[3, 5] and not bad[8, 9]
    assert np.all(image.noise[~bad] == 10.0) and np.all(np.isposinf(image.noise[bad]))
    np.testing.assert_array_equal(image.flags != 0, bad)
    assert np.all(np.isfinite(image.data))
    assert image.image_shape == (41, 41)
    assert (image.band, image.mjd, image.observation_id, image.sca) == ("r", 10.0, "100000", 35)
    assert image.get_zeropoint() == stampset.epochs["zp"][0]


@pytest.mark.parametrize("column, value", [("sky_sigma", 0.0), ("sky_sigma", np.nan), ("zp", np.nan)])
def test_unusable_epoch_raises(stampset, column, value):
    stampset.epochs[column][0] = value
    with pytest.raises(ValueError):
        DECamStampImage.from_stampset(stampset, 0)


def test_cutout(stampset):
    image = DECamStampImage.from_stampset(stampset, 1)
    cutout = image.get_ra_dec_cutout(RA, DEC, 21, mode="partial", fill_value=np.nan)
    assert type(cutout) is DECamStampImage
    assert cutout.image_shape == (21, 21)
    np.testing.assert_array_equal(cutout.data, image.data[10:31, 10:31])
    x, y = image.get_wcs().world_to_pixel(RA, DEC)
    assert cutout.get_wcs().world_to_pixel(RA, DEC) == pytest.approx((x - 10, y - 10), abs=1e-8)
    assert cutout.psf_handle is image.psf_handle
    assert (cutout.band, cutout.mjd, cutout.sca) == (image.band, image.mjd, image.sca)
    # campari rescales the cutout and frees the original.
    before = image.data.copy()
    cutout.data *= 2
    np.testing.assert_array_equal(image.data, before)
    image.free()
    assert np.isfinite(cutout.data).all()
    with pytest.raises(RuntimeError, match="freed"):
        image.data


def test_partial_cutout(stampset):
    image = DECamStampImage.from_stampset(stampset, 0)
    cutout = image.get_cutout(2, 20, 11, mode="partial", fill_value=np.nan)
    assert np.isnan(cutout.data[:, :3]).all() and np.isfinite(cutout.data[:, 3:]).all()
    assert np.isposinf(cutout.noise[:, :3]).all() and (cutout.flags[:, :3] == 1).all()
    x, y = image.get_wcs().world_to_pixel(RA, DEC)
    assert cutout.get_wcs().world_to_pixel(RA, DEC) == pytest.approx((x + 3, y - 15), abs=1e-8)
    with pytest.raises(ValueError):
        image.get_cutout(20, 20, 10)


def test_pickle_and_fork_pool(stampset):
    image = DECamStampImage.from_stampset(stampset, 0)
    position = image.get_wcs().world_to_pixel(RA, DEC)  # also fills the cached WCS
    copy = pickle.loads(pickle.dumps(image))
    np.testing.assert_array_equal(copy.data, image.data)
    assert copy.get_wcs().world_to_pixel(RA, DEC) == position
    with multiprocessing.get_context("fork").Pool(1) as pool:
        cutout = pool.apply(image.get_ra_dec_cutout, (RA, DEC, 21))
    np.testing.assert_array_equal(cutout.data, image.data[10:31, 10:31])
