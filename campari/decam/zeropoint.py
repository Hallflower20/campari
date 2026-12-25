"""Per-CCD zeropoint tied to the scene-model PSF estimator.

Calibration stars are measured with exactly the estimator the supernova fit applies to an isolated point
source (Brout et al. 2019, Sec. 3.1): PSFEx PSF rendered in the scene-model stamp mode, pixels within `r_fit`
of the star, uniform sky-only weights, and a constant local sky fitted together with the flux, at the
catalogue position (not at the measured centroid). Errors of the PSF model then cancel between the zeropoint
and the supernova.

The zeropoint itself is solved by `decam_cosmology.calibration.recalibrate.recalibrate_phot_catalog`,
unchanged. That driver reads star magnitudes from a `.phot.fits` table, so the scene-model fluxes are written
to a temporary table of that shape, in the PSF and forced-PSF columns alike. Star selection, reference ladder,
gray passband term, spatial plane, signal-to-noise cap, error floor and fallbacks are all the package's.

Pixel coordinates in this module's public functions are 0-based; the package functions and the `.phot.fits`
columns are 1-based.
"""

import dataclasses
import pathlib

import numpy as np
import pandas as pd

MAG_ERR = 2.5 / np.log(10.0)
MATCH_ARCSEC = 0.7            # the driver's own star-to-standard matching radius
IGNORED_CODES = (7,)          # mask codes that do not remove a pixel (package FLUX_MASK_IGNORE)
MIN_COVERAGE = 0.9            # smallest PSF fraction on good pixels for an unflagged star (package value)


class ZeropointFailed(RuntimeError):
    """No zeropoint could be solved for a CCD (for example, too few standards)."""


def good_pixels(mask, ignore=IGNORED_CODES):
    """True where a pixel enters a flux fit: mask 0 or an ignored code."""
    mask = np.asarray(mask)
    return (mask == 0) | np.isin(mask, ignore)


def measure_stars(image, mask, model, x, y, sigma, gain, r_fit=13.0, mode="trunc2.5", chunk=256):
    """Scene-model flux of isolated point sources at fixed positions.

    For each star, the two-parameter linear least squares fit  image = flux * PSF + sky  over the good pixels
    whose centres lie within `r_fit` of (x, y), all with the same weight.

    Parameters
    ----------
    image : 2-d array, sky-subtracted CCD in ADU
    mask : 2-d array of data-quality codes, or None
    model : decam_cosmology PSFExModel
    x, y : 0-based positions
    sigma : sky noise per pixel, ADU
    gain : e-/ADU, for the source Poisson term of the error (None leaves it out)
    r_fit : fit radius in pixels
    mode : stamp mode of the package's PSF renderer

    Returns
    -------
    dict of arrays: flux, flux_err, sky, coverage (PSF fraction on good pixels inside r_fit) and flag
    (0 good, 1 coverage below 0.9, 2 not measured).
    """
    from decam_cosmology.calibration.psf import psf_stamps_batch

    image = np.asarray(image)
    ny, nx = image.shape
    good = np.isfinite(image)
    if mask is not None:
        good &= good_pixels(mask)
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    n = len(x)
    out = {k: np.full(n, np.nan) for k in ("flux", "flux_err", "sky", "coverage")}
    out["flag"] = np.full(n, 2, dtype=np.int16)

    # The fit region: every pixel that can lie within r_fit of a position inside the central pixel.
    half = int(np.ceil(r_fit)) + 1
    off = np.arange(-half, half + 1)
    inside = np.isfinite(x) & np.isfinite(y) & (x > -1) & (x < nx) & (y > -1) & (y < ny)
    idx = np.flatnonzero(inside)
    for start in range(0, len(idx), chunk):
        sel = idx[start:start + chunk]
        stamps, sx0, sy0, ok = psf_stamps_batch(model, x[sel] + 1.0, y[sel] + 1.0, mode=mode, backend="numpy")
        size = stamps.shape[1]
        px = np.rint(x[sel]).astype(int)[:, None] + off
        py = np.rint(y[sel]).astype(int)[:, None] + off
        gx, gy = np.broadcast_arrays(px[:, None, :], py[:, :, None])

        # PSF on the fit region; zero outside the rendered stamp.
        kx, ky = gx - sx0[:, None, None], gy - sy0[:, None, None]
        on_stamp = (kx >= 0) & (kx < size) & (ky >= 0) & (ky < size)
        star = np.arange(len(sel))[:, None, None]
        psf = np.where(on_stamp, stamps[star, np.clip(ky, 0, size - 1), np.clip(kx, 0, size - 1)], 0.0)

        in_r = np.hypot(gx - x[sel][:, None, None], gy - y[sel][:, None, None]) <= r_fit
        on_ccd = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
        cx, cy = np.clip(gx, 0, nx - 1), np.clip(gy, 0, ny - 1)
        use = in_r & on_ccd & good[cy, cx]
        w = use.astype(float)
        data = np.where(use, image[cy, cx], 0.0)

        npix = w.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            pmean = (w * psf).sum(axis=(1, 2)) / npix
            dmean = (w * data).sum(axis=(1, 2)) / npix
            dp = w * (psf - pmean[:, None, None])
            s2 = (dp**2).sum(axis=(1, 2))
            flux = (dp * data).sum(axis=(1, 2)) / s2
            var = np.asarray(sigma, float)**2 / s2
            if gain is not None and gain > 0:
                shot = (dp**2 * psf).sum(axis=(1, 2)) / s2**2
                var = var + np.maximum(flux, 0) * np.maximum(shot, 0) / gain
            cover = (w * psf).sum(axis=(1, 2)) / (in_r * psf).sum(axis=(1, 2))
        fitted = ok & (npix > 3) & (s2 > 0) & np.isfinite(flux)
        out["flux"][sel] = np.where(fitted, flux, np.nan)
        out["flux_err"][sel] = np.where(fitted, np.sqrt(var), np.nan)
        out["sky"][sel] = np.where(fitted, dmean - flux * pmean, np.nan)
        out["coverage"][sel] = np.where(fitted, cover, np.nan)
        out["flag"][sel] = np.where(~fitted, 2, np.where(cover >= MIN_COVERAGE, 0, 1))
    return out


def to_mag(flux, flux_err):
    """Instrumental magnitude and error, NaN for non-positive fluxes."""
    flux, flux_err = np.asarray(flux, float), np.asarray(flux_err, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = flux > 0
        mag = np.where(pos, -2.5 * np.log10(np.where(pos, flux, 1.0)), np.nan)
        err = np.where(pos, MAG_ERR * flux_err / np.where(pos, flux, 1.0), np.nan)
    return mag, err


def catalogue_positions(ra, dec, gaia, refs_by_survey):
    """Sky position at which each detection is measured.

    Order of preference: Gaia position at the exposure epoch; position in the first reference catalogue of
    the ladder that holds the star; the detection's own centroid. The last case never concerns a standard.

    Parameters
    ----------
    ra, dec : detection centroids through the registered WCS, degrees
    gaia : DataFrame with ra, dec already propagated to the exposure epoch
    refs_by_survey : mapping of survey name to its table of standards (ra, dec in degrees)

    Returns
    -------
    ra, dec and an array naming the source of each position ("GAIA", a survey name, or "CENTROID")
    """
    from decam_cosmology.calibration.catalogs import symmetric_match

    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out_ra, out_dec = ra.copy(), dec.copy()
    source = np.full(len(ra), "CENTROID", dtype=object)
    for name, table in [("GAIA", gaia), *refs_by_survey.items()]:
        if table is None or not len(table):
            continue
        det, cat = symmetric_match(ra, dec, table, tolerance=MATCH_ARCSEC)
        new = source[det] == "CENTROID"
        det, cat = det[new], cat[new]
        out_ra[det] = table["ra"].to_numpy(float)[cat]
        out_dec[det] = table["dec"].to_numpy(float)[cat]
        source[det] = name
    return out_ra, out_dec, source


@dataclasses.dataclass
class CCDZeropoint:
    """Solved zeropoint of one CCD.

    Attributes
    ----------
    cards : the driver's result (ZPFC0, plane coefficients, errors, ladder entry, ...)
    stars : one row per candidate standard, for diagnostics
    """

    cards: dict
    stars: pd.DataFrame

    def at(self, x, y):
        """Zeropoint and its error at 0-based pixel positions, spatial plane included when adopted."""
        from decam_cosmology.calibration.recalibrate import evaluate_ccd_zp_and_err

        zp, err = evaluate_ccd_zp_and_err(self.cards, np.asarray(x, float) + 1.0, np.asarray(y, float) + 1.0)
        return zp, err

    @property
    def nstar(self):
        return int(self.cards["NZPFC"])

    @property
    def ladder(self):
        """Survey that supplied the standards."""
        return str(self.cards["CALSRC"])


def write_phot_table(path, detections, header, smp, forced, band, psf_path, mode, fwhm, adapted_ellip=None):
    """Write the `.phot.fits`-shaped table the package's zeropoint driver reads.

    `smp` supplies the PSF and aperture columns, `forced` the forced-PSF columns (each a dict with flux,
    flux_err and flag). Feeding the scene-model flux to the PSF columns makes the driver's outlier rejection
    and spatial plane refer to the same estimator as its final zeropoint. The aperture columns only feed the
    driver's aperture zeropoint, which is not used here; they repeat the PSF flux so that they can never make
    the driver reject a CCD.
    """
    from astropy.io import fits
    from decam_cosmology.calibration.psf import parse_stamp_mode, stamp_tag

    mag, mag_err = to_mag(smp["flux"], smp["flux_err"])
    fmag, fmag_err = to_mag(forced["flux"], forced["flux_err"])
    n = len(mag)
    cols = []
    for name in ("X_IMAGE", "Y_IMAGE", "XWIN_IMAGE", "YWIN_IMAGE", "XWIN_WORLD", "YWIN_WORLD", "SNR_WIN",
                 "FWHM_IMAGE", "ELLIPTICITY", "FLUX_MAX"):
        cols.append(fits.Column(name=name, format="D", array=np.asarray(detections[name], float)))
    cols.append(fits.Column(name="FLAGS", format="J", array=np.asarray(detections["FLAGS"], int)))
    cols.append(fits.Column(name="MASKED", format="L", array=np.asarray(detections["MASKED"], bool)))
    for suffix in ("PSF", "APER"):
        for name, arr in (("FLUX_", smp["flux"]), ("FLUXERR_", smp["flux_err"]), ("MAG_", mag),
                          ("MAGERR_", mag_err)):
            cols.append(fits.Column(name=name + suffix, format="D", array=arr))
    for name, arr in (("FLUX_FPSF", forced["flux"]), ("FLUXERR_FPSF", forced["flux_err"]), ("MAG_FPSF", fmag),
                      ("MAGERR_FPSF", fmag_err)):
        cols.append(fits.Column(name=name, format="D", array=arr))
    cols.append(fits.Column(name="FLAGS_FPSF", format="I", array=np.asarray(forced["flag"], np.int16)))

    hdu = fits.BinTableHDU.from_columns(cols, nrows=n)
    h = hdu.header
    h["PBBAND"] = band
    h["ZPNX"], h["ZPNY"] = int(header["NAXIS1"]), int(header["NAXIS2"])
    for src, dst in (("CCDNUM", "CCDNUM"), ("DETPOS", "DETPOS"), ("AIRMASS", "AIRMASS"), ("PWV", "PWV"),
                     ("PRESSURE", "ATMPRES"), ("EXPTIME", "EXPTIME"), ("ESATUR", "ESATUR")):
        value = header.get(src)
        if value is not None and value != "":
            h[dst] = value
    h["ZPERRKND"] = "single"
    h["FWHM"] = float(fwhm)
    h["FPSFRST"] = stamp_tag(parse_stamp_mode(mode))
    h["PSFMODE"] = str(psf_path)
    if adapted_ellip is not None:
        h["TRMODE"], h["TRELL"] = "ADAPTED", float(adapted_ellip)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return pathlib.Path(path)


def standards_used(phot_path, refs_by_survey, cards, config, minimum=20):
    """Diagnostic table of the standards behind a zeropoint.

    Repeats the driver's own star selection (its private `_fit_standards`, same arguments) because the driver
    returns only the solution. Residual = catalogue magnitude in the natural system - (instrumental magnitude
    + zeropoint at the star).
    """
    from decam_cosmology.calibration import recalibrate as rc
    from decam_cosmology.calibration.zeropoint import fgcm_term, snr_cap_for, standard_slopes

    _, header, table = rc._read_phot_table_and_headers(pathlib.Path(phot_path))
    adapted = str(header.get("TRMODE", "")).strip() == "ADAPTED"
    survey, (psf, _, source, ref), _ = rc._fit_standards(
        table, refs_by_survey, minimum=minimum, adapted=adapted,
        max_ellip=float(header.get("TRELL", 0.3)) if adapted else 0.3, guard=config.ref_select_guard,
        tier_major=config.adapted_tier_major,
        neighbour_dist=rc._neighbour_distance(table["X_IMAGE"], table["Y_IMAGE"]))
    slope, _ = standard_slopes(ref["fnu"].to_numpy(float))
    term = fgcm_term(slope, cards["I10OBS"], cards["I10STD"])
    x, y = table["XWIN_IMAGE"][source], table["YWIN_IMAGE"][source]
    zp, _ = rc.evaluate_ccd_zp_and_err(cards, x, y)
    mag, natural = table["MAG_FPSF"][source], ref["mag"].to_numpy(float) - term
    cap = snr_cap_for(config.zp_snr_cap, "single", header.get("EXPTIME"))
    clipped_in = np.asarray(psf["used"], bool)
    return pd.DataFrame({
        "row": source, "survey": survey, "ref_id": ref["id"].astype(str).to_numpy(),
        "ra": ref["ra"].to_numpy(float), "dec": ref["dec"].to_numpy(float),
        "x": x - 1.0, "y": y - 1.0, "ref_mag": ref["mag"].to_numpy(float),
        "ref_err": ref["emag"].to_numpy(float), "gi": ref["gi"].to_numpy(float), "gray_term": term,
        "inst_mag": mag, "inst_err": table["MAGERR_FPSF"][source], "snr_win": table["SNR_WIN"][source],
        "residual": natural - mag - zp, "survives_clip": clipped_in,
        "below_snr_cap": clipped_in & (table["FLAGS_FPSF"][source] == 0) & (table["SNR_WIN"][source] <= cap)})


def solve_zeropoint(phot_path, band, config, refs_by_survey=None, cache=None):
    """Run the package's zeropoint driver on a table written by `write_phot_table`.

    Raises ZeropointFailed when the driver finds no solution. With `refs_by_survey` the diagnostic star table
    is filled in as well.
    """
    from decam_cosmology.calibration.catalogs import CalibrationUnavailable
    from decam_cosmology.calibration.recalibrate import recalibrate_phot_catalog

    try:
        cards = recalibrate_phot_catalog(phot_path, config, cache=cache, band=band)
        if not cards["FPSF"] or not np.isfinite(cards["ZPFC0"]):
            raise ZeropointFailed("the forced-PSF zeropoint did not converge")
        cards = {k: v for k, v in cards.items() if not k.startswith("OLD_")}
        stars = (standards_used(phot_path, refs_by_survey, cards, config) if refs_by_survey is not None
                 else pd.DataFrame())
    except CalibrationUnavailable as exc:
        raise ZeropointFailed(str(exc)) from exc
    return CCDZeropoint(cards, stars)


def gaia_zeropoint_offset(stars, error_floor=0.01):
    """Diagnostic difference `zp_all - zp_gaia` (mag) on a `CCDZeropoint.stars` / `zpstars` table.

    Non-Gaia (`pos_source != "GAIA"`) standards lack proper-motion propagation and have larger coordinate errors,
    pulling forced-position zeropoints slightly fainter (~0.4-0.6 mmag). Returns `(delta_mag, n_all, n_gaia)`, or
    `(nan, n_all, n_gaia)` when either set is empty.
    """
    if stars.empty or "pos_source" not in stars.columns:
        return np.nan, 0, 0
    keep = stars["below_snr_cap"].to_numpy(bool) & np.isfinite(stars["residual"].to_numpy(float))
    sub = stars.loc[keep]
    if sub.empty:
        return np.nan, 0, 0
    var = sub["inst_err"].to_numpy(float) ** 2 + sub["ref_err"].to_numpy(float) ** 2 + float(error_floor) ** 2
    w = np.where(np.isfinite(var) & (var > 0), 1.0 / var, 0.0)
    res = sub["residual"].to_numpy(float)
    gaia = (sub["pos_source"].astype(str) == "GAIA").to_numpy()
    n_all, n_gaia = int((w > 0).sum()), int((w[gaia] > 0).sum())
    if n_all == 0 or n_gaia == 0:
        return np.nan, n_all, n_gaia
    mean_all = float(np.sum(w * res) / np.sum(w))
    mean_gaia = float(np.sum(w[gaia] * res[gaia]) / np.sum(w[gaia]))
    return mean_all - mean_gaia, n_all, n_gaia
