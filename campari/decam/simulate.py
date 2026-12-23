"""Synthetic stamp bundles with known fluxes, for testing the fit without survey data.

Images are rendered with the same PSF code the fit uses, so these bundles test the fitting machinery (geometry,
scaling, weights, solver, errors). They do not test whether the PSF model describes real stars.

All fluxes are in FLUXCAL units (zeropoint 27.5).
"""

import numpy as np
from astropy.io import fits
from decam_cosmology.calibration.psf import DEFAULT_PHOT_STAMP, psf_stamps_batch

from campari.decam.bundle import EPOCH_DTYPE, StampSet, write_stampset
from campari.decam.psf import PSFHandle

FLUXCAL_ZP = 27.5
PIXEL_SCALE = 0.263


def moffat_grid(fwhm, beta=3.5, size=25, steps_per_fwhm=4.5):
    """Round Moffat profile on a PSFEx-like oversampled grid. Returns (grid, native pixels per grid step)."""
    samp = fwhm / steps_per_fwhm
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    offset = (np.arange(size) - size // 2) * samp
    r2 = offset[:, None] ** 2 + offset[None, :] ** 2
    grid = (1 + r2 / alpha ** 2) ** (-beta)
    return grid / grid.sum(), samp


def tan_header_text(ra, dec, xc, yc, angle_deg, pixel_scale=PIXEL_SCALE):
    """TAN WCS header text that puts (ra, dec) at 0-based pixel (xc, yc), rotated by angle_deg."""
    scale = pixel_scale / 3600.0
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CUNIT1"], header["CUNIT2"] = "deg", "deg"
    header["CRVAL1"], header["CRVAL2"] = float(ra), float(dec)
    header["CRPIX1"], header["CRPIX2"] = float(xc) + 1.0, float(yc) + 1.0
    header["CD1_1"], header["CD1_2"] = float(-scale * c), float(scale * s)
    header["CD2_1"], header["CD2_2"] = float(scale * s), float(scale * c)
    header["RADESYS"] = "ICRS"
    return header.tostring(sep="\n")


def render_sources(handle, xs, ys, fluxes, size):
    """Sum of PSF-convolved point sources on a (size, size) image, in its own 0-based pixel frame."""
    image = np.zeros((size, size))
    stamps, ix0, iy0, _ = psf_stamps_batch(handle.model(), np.asarray(xs) + 1.0, np.asarray(ys) + 1.0,
                                           mode=handle.mode, backend="numpy")
    width = stamps.shape[1]
    for stamp, ox, oy, flux in zip(stamps, ix0, iy0, fluxes):
        left, right = max(ox, 0), min(ox + width, size)
        bottom, top = max(oy, 0), min(oy + width, size)
        if left < right and bottom < top:
            image[bottom:top, left:right] += flux * stamp[bottom - oy:top - oy, left - ox:right - ox]
    return image


def triangle_lightcurve(peak, start, tmax, end):
    """FLUXCAL light curve that rises linearly from start to tmax and falls linearly to end."""
    return lambda mjd: peak * np.interp(mjd, [start, tmax, end], [0.0, 1.0, 0.0], left=0.0, right=0.0)


def simulate_stampset(name="SIM0001", ra=35.0, dec=-6.0, band="r", mjds=None, lightcurve=None, host_flux=0.0,
                      host_sigma_px=3.0, host_offset_px=(1.5, -1.0), host_step_px=None, stamp_size=41,
                      fwhm_range=(3.2, 5.0), zp_mean=31.0, zp_spread=0.5, zp_err=0.003, rotation_deg=0.5,
                      sky_sigma=10.0, sky_level=1000.0, gain=4.0, poisson=False, n_masked=5, mask_core_px=4.0,
                      stamp_mode=DEFAULT_PHOT_STAMP, noiseless=False, seed=0):
    """Simulate one target in one band.

    Parameters
    ----------
    mjds : epochs to simulate
    lightcurve : callable MJD -> FLUXCAL of a point source at (ra, dec), or None for no source
    host_flux : total FLUXCAL of a round Gaussian host of width host_sigma_px (native pixels on the sky, before
        seeing), centred host_offset_px from the target. Drawn as point sources every host_step_px on the sky
        (default host_sigma_px / 4, fine enough to be smooth even before seeing).
    fwhm_range, zp_mean, zp_spread : seeing in pixels and zeropoint, uniform; zp_spread is the full range
    poisson : add source and host photon noise with `gain` e-/ADU, on top of the Gaussian sky noise
    n_masked : randomly placed bad pixels per epoch (CP codes 1, 3 or 5, with corrupted values), kept further
        than mask_core_px from the target

    Returns
    -------
    (StampSet, truth) where truth is a structured array with expnum, mjd and fluxcal
    """
    rng = np.random.default_rng(seed)
    mjds = np.atleast_1d(np.asarray(mjds, dtype=float))
    n = len(mjds)
    epochs = np.zeros(n, dtype=EPOCH_DTYPE)
    images = np.zeros((n, stamp_size, stamp_size))
    masks = np.zeros((n, stamp_size, stamp_size), dtype=np.int16)
    grids, headers = [], []
    truth = np.zeros(n, dtype=[("expnum", "i8"), ("mjd", "f8"), ("fluxcal", "f8")])

    # Host on a fixed sky grid: (east, north) offsets from the target in native pixels.
    host_step_px = host_sigma_px / 4 if host_step_px is None else host_step_px
    half = np.ceil(4 * host_sigma_px / host_step_px) * host_step_px
    axis = np.arange(-half, half + host_step_px / 2, host_step_px)
    east, north = (a.ravel() for a in np.meshgrid(axis, axis))
    host = np.exp(-(east ** 2 + north ** 2) / (2 * host_sigma_px ** 2))
    host *= host_flux / host.sum()
    east, north = east + host_offset_px[0], north + host_offset_px[1]

    for k, mjd in enumerate(mjds):
        fwhm = rng.uniform(*fwhm_range)
        zp = zp_mean + zp_spread * rng.uniform(-0.5, 0.5)
        angle = rng.uniform(-rotation_deg, rotation_deg)
        xc, yc = 1000.0 + rng.uniform(-20, 20), 2000.0 + rng.uniform(-20, 20)
        x0 = int(np.floor(xc + 0.5)) - stamp_size // 2
        y0 = int(np.floor(yc + 0.5)) - stamp_size // 2
        adu_per_fluxcal = 10 ** (0.4 * (zp - FLUXCAL_ZP))
        grid, samp = moffat_grid(fwhm)
        handle = PSFHandle(grid, samp, fwhm, mode=stamp_mode)

        flux = float(lightcurve(mjd)) if lightcurve is not None else 0.0
        signal = np.zeros((stamp_size, stamp_size))
        if flux != 0:
            signal += render_sources(handle, [xc - x0], [yc - y0], [flux * adu_per_fluxcal], stamp_size)
        if host_flux != 0:
            # Inverse of the CD matrix in tan_header_text. Over a few arcsec the TAN projection is linear.
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            signal += render_sources(handle, xc - x0 - c * east + s * north, yc - y0 + s * east + c * north,
                                     host * adu_per_fluxcal, stamp_size)
        image = signal.copy()
        if not noiseless:
            image += rng.normal(0, sky_sigma, signal.shape)
            if poisson:
                electrons = np.clip(signal, 0, None) * gain
                image += (rng.poisson(electrons) - electrons) / gain

        yy, xx = np.mgrid[:stamp_size, :stamp_size]
        allowed = np.flatnonzero(np.hypot(xx - (xc - x0), yy - (yc - y0)) > mask_core_px)
        hit = np.unravel_index(rng.choice(allowed, n_masked, replace=False), signal.shape)
        masks[k][hit] = rng.choice([1, 3, 5], n_masked)
        image[hit] = 5e4

        images[k] = image
        grids.append(grid)
        headers.append(tan_header_text(ra, dec, xc, yc, angle))
        row = epochs[k]
        row["name"], row["band"], row["detpos"], row["plver"] = name, band, "N4", "SIM"
        row["expnum"], row["ccdnum"], row["mjd"], row["night"] = 100000 + k, 35, mjd, int(np.floor(mjd - 0.5))
        row["exptime"], row["airmass"], row["gain"], row["rdnoise"] = 90.0, 1.2, gain, 7.0
        row["x0"], row["y0"], row["xc"], row["yc"] = x0, y0, xc, yc
        row["sky_level"], row["sky_sigma"] = sky_level, sky_sigma
        row["fwhm_px"], row["psf_fwhm"], row["psf_samp"] = fwhm, fwhm, samp
        row["zp"], row["zp_err"], row["zp_nstar"], row["zp_pipe"] = zp, zp_err, 50, zp
        row["zp_ladder"], row["astrms"] = "SIM", 0.05
        row["i10obs"], row["i10std"] = 1.0, 1.0
        truth[k] = (row["expnum"], mjd, flux)

    attrs = {"name": name, "ra": float(ra), "dec": float(dec), "target_kind": "fake", "recipe": "SIMULATED"}
    return StampSet(epochs, images, masks, np.array(grids), headers, attrs=attrs), truth


def write_simulated_bundle(path, **kwargs):
    """Simulate a target with simulate_stampset(**kwargs) and write it as a bundle. Returns (path, truth)."""
    stampset, truth = simulate_stampset(**kwargs)
    return write_stampset(path, stampset, "bundle"), truth
