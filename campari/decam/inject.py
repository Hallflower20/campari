"""Injection of fake point sources into one calibrated CCD, during staging.

`inject_fakes` is called once per CCD, after the zeropoint is solved and before stamps are cut. It returns a copy
of the sky-subtracted image with the fakes added, and one truth row per fake. Stamps of fake targets are cut from
the copy, stamps of real targets from the original image. The mask is only read.

Two kinds of fake (column `inject` of the input rows):

``model``
    The PSFEx model rendered at the fake's position. Tests the fit, not the PSF model. Two deliberate errors can
    be switched on per fake: `jitter_px`, a Gaussian position error per axis drawn anew for every exposure, and
    `psf_broaden`, a fractional change of the PSF width (the whole profile is dilated).

``transplant``
    A scaled copy of a real bright star of the same CCD (Astier et al. 2013, Sec. 7.2), so that the PSF, its wings
    and the astrometric residual of the donor are real. The donor is anchored at its *catalogue* position through
    the registered WCS, the position a forced fit would use, not at its centroid.

Flux of a transplant. The copy is scaled so that its flux *in the scene-model estimator* (campari.decam.zeropoint)
is the requested flux: scale = requested / (measured donor flux * psf_transfer). The donor's own noise then drops out
of the truth. `psf_transfer` corrects to first order for the change of the PSF between donor and fake: it is
the flux that the PSF model of the fake's position assigns to a unit source with the model PSF of the donor's position.
A second truth, `flux_cat_adu`, replaces the measured donor flux by the one expected from the donor's catalogue
magnitude and the CCD zeropoint. It tests the calibration chain, and carries the donor's catalogue error,
variability and photon noise, so average it over donors. Both truths refer to the same injected pixels.

Conventions are those of campari.decam.bundle: 0-based pixels with centres at integers,
mag = -2.5 log10(flux_adu) + zp in the natural system of the exposure, FLUXCAL at zeropoint 27.5.
"""

import copy
import zlib

import numpy as np
import pandas as pd

from campari.decam import zeropoint as zpt

FLUXCAL_ZP = 27.5
PIXEL_SCALE = 0.263            # arcsec
HOST_APERTURE_ARCSEC = 1.3     # radius of the local surface-brightness aperture (Brout et al. 2019, DES)

SHIFT_A = 8                    # half-width of the windowed-sinc kernel for sub-pixel shifts
SHIFT_BETA = 8.0               # Kaiser window parameter
DONOR_RADIUS = 20.0            # radius of the copied disc, pixels; must exceed the fit radius
DONOR_TAPER = 2.0              # the disc fades to zero over this many outer pixels
DONOR_SKY_ANNULUS = (24.0, 32.0)
DONOR_MIN_SNR = 200.0
DONOR_MAX_SCALE = 0.5          # a donor is at least twice as bright as the fake
DONOR_NEAREST = 5              # the donor is drawn from this many nearest suitable stars
DONOR_MAX_PEAK = 0.7           # of the saturation level
NEIGHBOUR_LIMITS = ((16.0, 0.002), (28.0, 0.01))   # (radius px, largest summed neighbour flux / donor flux)

KINDS = ("model", "transplant")
FAKE_COLUMNS = ("name", "x", "y", "mag", "inject")
# Truth columns that are worth repeating inside a shard, next to /epochs.
ESSENTIAL_COLUMNS = ("name", "expnum", "ccdnum", "status", "flux_adu", "fluxcal", "flux_cat_adu", "dx", "dy")

# (column, default); the order is that of the truth table.
_TRUTH = (
    ("name", ""), ("expnum", -1), ("ccdnum", -1), ("inject", ""), ("status", ""), ("core_masked", False),
    ("x", np.nan), ("y", np.nan), ("mag", np.nan), ("zp", np.nan), ("flux_adu", 0.0), ("fluxcal", 0.0),
    ("flux_cat_adu", np.nan), ("fluxcal_cat", np.nan),
    ("jitter_px", 0.0), ("dx", 0.0), ("dy", 0.0), ("psf_broaden", 0.0),
    ("donor_id", ""), ("donor_x", np.nan), ("donor_y", np.nan), ("donor_ref_mag", np.nan),
    ("donor_nat_mag", np.nan), ("donor_flux", np.nan), ("donor_flux_err", np.nan), ("donor_scale", np.nan),
    ("psf_transfer", np.nan), ("n_donors", 0),
    ("host_sb_fluxcal", np.nan), ("host_sb_mag", np.nan), ("host_sb_psf_fluxcal", np.nan))
TRUTH_COLUMNS = tuple(name for name, _ in _TRUTH)


# ----------------------------------------------------------------------------------------------------
# Sub-pixel shift
# ----------------------------------------------------------------------------------------------------
def shift_weights(frac, a=SHIFT_A, beta=SHIFT_BETA):
    """Kaiser-windowed sinc weights of samples -a..a for interpolating at offset `frac` (|frac| <= 0.5).

    The Kaiser window keeps the response flat to about 1e-4 over the band a DECam PSF occupies. A Lanczos window of
    the same width ripples at the 1e-3 level, which would show up as a flux error of about 1 mmag.
    """
    t = frac - np.arange(-a, a + 1)
    inside = np.clip(1 - (t / a) ** 2, 0, None)
    w = np.where(np.abs(t) < a, np.sinc(t) * np.i0(beta * np.sqrt(inside)), 0.0)
    return w / w.sum()


def sample_shifted(image, x, y, half, a=SHIFT_A):
    """Image values on the unit grid (x + i, y + j), i and j from -half to half, for any real x and y.

    Integer offsets are pure array offsets; the rest is band-limited interpolation. Returns None when the kernel
    would reach over the image edge.
    """
    ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    pad = half + a
    if ix - pad < 0 or iy - pad < 0 or ix + pad >= image.shape[1] or iy + pad >= image.shape[0]:
        return None
    cut = np.asarray(image[iy - pad:iy + pad + 1, ix - pad:ix + pad + 1], float)
    window = np.arange(2 * half + 1)[:, None] + np.arange(2 * a + 1)
    rows = np.einsum("jki,k->ji", cut[window], shift_weights(y - iy, a))
    return np.einsum("jik,k->ji", rows[:, window], shift_weights(x - ix, a))


# ----------------------------------------------------------------------------------------------------
# PSF model helpers
# ----------------------------------------------------------------------------------------------------
def broadened(model, fraction):
    """The PSF model with its profile dilated by (1 + fraction)."""
    if fraction == 0:
        return model
    out = copy.copy(model)
    out.sampling = model.sampling * (1.0 + fraction)
    out.fwhm = model.fwhm * (1.0 + fraction)
    return out


def frozen_at(model, x, y):
    """Position-independent model equal to `model` at 0-based (x, y)."""
    out = copy.copy(model)
    out.cube = np.asarray(model.model(x + 1.0, y + 1.0), float)[None]
    out.degree = 0
    return out


def render(model, x, y, mode):
    """Unit-flux stamp at 0-based (x, y): (stamp, ix0, iy0)."""
    from decam_cosmology.calibration.psf import psf_stamps_batch

    stamps, ix0, iy0, ok = psf_stamps_batch(model, [x + 1.0], [y + 1.0], mode=mode, backend="numpy")
    if not ok[0]:
        raise RuntimeError(f"PSF rendering failed at ({x:.1f}, {y:.1f})")
    return stamps[0], int(ix0[0]), int(iy0[0])


def psf_transfer(model, donor_xy, x, y, r_fit, mode):
    """Flux that the scene-model fit at (x, y) assigns to a unit source with the model PSF of `donor_xy`."""
    local, ix0, iy0 = render(model, x, y, mode)
    donor, _, _ = render(frozen_at(model, *donor_xy), x, y, mode)     # same grid: same model size and position
    # The renderer's stamp can be smaller than the fit region, which then continues with zeros.
    pad = max(0, int(np.ceil(r_fit)) + 2 - local.shape[0] // 2)
    local, donor = np.pad(local, pad), np.pad(donor, pad)
    jj, ii = np.mgrid[:local.shape[0], :local.shape[1]]
    use = np.hypot(ii + ix0 - pad - x, jj + iy0 - pad - y) <= r_fit
    dp = local[use] - local[use].mean()
    return float((dp * donor[use]).sum() / (dp**2).sum())


# ----------------------------------------------------------------------------------------------------
# Donor stars
# ----------------------------------------------------------------------------------------------------
def find_donors(image, mask, model, zeropoint, stars, detections, *, sigma, gain, saturation, r_fit=13.0,
                mode="trunc2.5", min_snr=DONOR_MIN_SNR):
    """Bright, isolated, unmasked, unsaturated calibration stars of one CCD that can be transplanted.

    Parameters
    ----------
    stars : the calibration-star table of campari.decam.zeropoint.standards_used, with two more columns, x_fit and
        y_fit: the 0-based pixel position at which each star was measured (catalogue position through the WCS)
    detections : SExtractor columns X_IMAGE, Y_IMAGE (1-based), FLUX_AUTO, FLUX_MAX of every detection on the CCD
    saturation : saturation level of the sky-subtracted image, ADU

    Returns a DataFrame with id, x, y, ref_mag, nat_mag, flux, flux_err, sky and flux_cat (flux expected from the
    catalogue magnitude).
    """
    columns = ["id", "x", "y", "ref_mag", "nat_mag", "flux", "flux_err", "sky", "flux_cat"]
    if stars is None or detections is None or not len(stars):
        return pd.DataFrame(columns=columns)
    good = zpt.good_pixels(mask) & np.isfinite(image)
    keep = stars["survives_clip"].to_numpy(bool, copy=True)
    if "pos_source" in stars:
        keep &= (stars["pos_source"] != "CENTROID").to_numpy()
    keep &= np.asarray(detections["FLUX_MAX"], float)[stars["row"].to_numpy(int)] < DONOR_MAX_PEAK * saturation
    stars = stars[keep]
    x, y = stars["x_fit"].to_numpy(float), stars["y_fit"].to_numpy(float)
    fit = zpt.measure_stars(image, mask, model, x, y, sigma, gain, r_fit, mode)
    with np.errstate(invalid="ignore"):
        bright = np.flatnonzero((fit["flag"] == 0) & (fit["flux"] > min_snr * fit["flux_err"]))

    det_x, det_y = np.asarray(detections["X_IMAGE"], float) - 1.0, np.asarray(detections["Y_IMAGE"], float) - 1.0
    det_flux = np.clip(np.nan_to_num(np.asarray(detections["FLUX_AUTO"], float)), 0, None)
    own = stars["row"].to_numpy(int)
    outer = int(np.ceil(DONOR_SKY_ANNULUS[1]))
    jj, ii = np.mgrid[-outer:outer + 1, -outer:outer + 1]
    rows = []
    for k in bright:
        flux = fit["flux"][k]
        dist = np.hypot(det_x - x[k], det_y - y[k])
        dist[own[k]] = np.inf
        if any(det_flux[dist < radius].sum() > limit * flux for radius, limit in NEIGHBOUR_LIMITS):
            continue
        ix, iy = int(np.floor(x[k] + 0.5)), int(np.floor(y[k] + 0.5))
        if min(ix, iy) < outer or ix + outer >= image.shape[1] or iy + outer >= image.shape[0]:
            continue
        box = np.s_[iy - outer:iy + outer + 1, ix - outer:ix + outer + 1]
        r = np.hypot(ii + ix - x[k], jj + iy - y[k])
        # Every pixel the interpolation kernel can reach must be good.
        if not good[box][r <= DONOR_RADIUS + 1.42 * SHIFT_A].all():
            continue
        ring = good[box] & (r >= DONOR_SKY_ANNULUS[0]) & (r <= DONOR_SKY_ANNULUS[1])
        if ring.sum() < 200:
            continue
        rows.append((k, float(np.median(image[box][ring]))))
    if not rows:
        return pd.DataFrame(columns=columns)
    k = np.array([r[0] for r in rows])
    ref = stars["ref_mag"].to_numpy(float)[k]
    natural = ref - stars["gray_term"].to_numpy(float)[k]
    zp = np.asarray(zeropoint.at(x[k], y[k])[0], float)
    return pd.DataFrame({
        "id": stars["ref_id"].astype(str).to_numpy()[k], "x": x[k], "y": y[k], "ref_mag": ref, "nat_mag": natural,
        "flux": fit["flux"][k], "flux_err": fit["flux_err"][k], "sky": [r[1] for r in rows],
        "flux_cat": 10 ** (-0.4 * (natural - zp))})


def donor_stamp(image, donor, x, y, a=SHIFT_A):
    """The donor star minus its sky, moved to 0-based (x, y): (stamp, ix0, iy0). Not scaled."""
    half = int(np.ceil(DONOR_RADIUS)) + 1
    ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    stamp = sample_shifted(image, donor.x + ix - x, donor.y + iy - y, half, a)
    if stamp is None:
        raise RuntimeError("donor star too close to the CCD edge")
    jj, ii = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(ii + ix - x, jj + iy - y)
    fade = 0.5 * (1 + np.cos(np.pi * np.clip((r - DONOR_RADIUS + DONOR_TAPER) / DONOR_TAPER, 0, 1)))
    return (stamp - donor.sky) * fade, ix - half, iy - half


# ----------------------------------------------------------------------------------------------------
# Host surface brightness
# ----------------------------------------------------------------------------------------------------
def host_surface_brightness(image, good, model, x, y, zp, mode, radius_arcsec=HOST_APERTURE_ARCSEC, oversample=5):
    """Local surface brightness at 0-based (x, y), FLUXCAL per square arcsec.

    Returns the mean inside the aperture and the PSF-weighted mean, over good pixels only (NaN without any).
    """
    ny, nx = image.shape
    to_sb = 10 ** (-0.4 * (zp - FLUXCAL_ZP)) / PIXEL_SCALE**2

    def mean(weight, ix0, iy0):
        y1, y2 = max(iy0, 0), min(iy0 + weight.shape[0], ny)
        x1, x2 = max(ix0, 0), min(ix0 + weight.shape[1], nx)
        if y2 <= y1 or x2 <= x1:
            return np.nan
        w = weight[y1 - iy0:y2 - iy0, x1 - ix0:x2 - ix0] * good[y1:y2, x1:x2]
        total = w.sum()
        if not total > 0.5 * weight.sum():
            return np.nan
        return float((w * np.where(good[y1:y2, x1:x2], image[y1:y2, x1:x2], 0.0)).sum() / total) * to_sb

    radius = radius_arcsec / PIXEL_SCALE
    half = int(np.ceil(radius)) + 1
    ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    fine = (np.arange((2 * half + 1) * oversample) + 0.5) / oversample - 0.5 - half
    inside = np.hypot(fine[None, :] + ix - x, fine[:, None] + iy - y) <= radius
    side = 2 * half + 1
    aperture = inside.reshape(side, oversample, side, oversample).mean(axis=(1, 3))
    stamp, sx, sy = render(model, x, y, mode)
    return mean(aperture, ix - half, iy - half), mean(np.clip(stamp, 0, None), sx, sy)


# ----------------------------------------------------------------------------------------------------
# The staging hook
# ----------------------------------------------------------------------------------------------------
def fake_rng(seed, name, expnum, ccdnum):
    """Random generator of one (fake, exposure, CCD), independent of which other fakes are injected."""
    return np.random.default_rng([int(seed), int(expnum), int(ccdnum), zlib.crc32(str(name).encode())])


def inject_fakes(image, mask, model, zeropoint, fakes, *, sigma, gain, expnum, ccdnum, stars=None, detections=None,
                 saturation=np.inf, seed=0, r_fit=13.0, mode="trunc2.5", core_radius=None):
    """Add fakes to a copy of a calibrated CCD.

    Parameters
    ----------
    image : sky-subtracted CCD, ADU
    mask : data-quality codes (0 good); never changed
    model : PSFExModel of the CCD
    zeropoint : object with at(x, y) -> (zp, err), or None when the CCD has no zeropoint (nothing is injected)
    fakes : DataFrame with name, x, y (0-based true position), mag (natural magnitude in this exposure, inf for zero
        flux), inject ("model" or "transplant") and optionally jitter_px and psf_broaden
    sigma, gain : sky noise per pixel (ADU) and e-/ADU
    stars, detections, saturation : see find_donors; only used by transplants
    seed : seed of the plan; the noise of a fake depends on (seed, name, expnum, ccdnum) only
    core_radius : pixels; a fake with a bad pixel this close to its centre gets status "masked"; default 1 FWHM

    Returns
    -------
    (injected image, truth table). Status of a truth row:

    injected      flux added
    masked        flux added, but bad pixels in the core
    zero_flux     outside the fake's window: nothing added, true flux exactly 0
    off_ccd       centre off the CCD: nothing added
    no_donor      transplant without a suitable donor: nothing added, do not use this epoch
    no_zeropoint  nothing added, do not use this epoch
    """
    from decam_cosmology.calibration.psf import add_stamp

    missing = [c for c in FAKE_COLUMNS if c not in fakes.columns]
    if missing:
        raise ValueError(f"fakes: missing columns {missing}")
    unknown = sorted(set(fakes["inject"]) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kind of injection {unknown}")
    mags = fakes["mag"].to_numpy(float)
    if np.isnan(mags).any() or np.isneginf(mags).any():
        raise ValueError("fake magnitudes must be finite, or +inf for zero flux")
    jitter = fakes["jitter_px"].to_numpy(float) if "jitter_px" in fakes else np.zeros(len(fakes))
    broaden = fakes["psf_broaden"].to_numpy(float) if "psf_broaden" in fakes else np.zeros(len(fakes))
    if ((broaden != 0) & (fakes["inject"] == "transplant").to_numpy()).any():
        raise ValueError("psf_broaden applies to model fakes only")
    if not (gain > 0 and sigma > 0):
        raise ValueError("gain and sigma must be positive")

    source = np.asarray(image)
    ny, nx = source.shape
    out = np.array(source, dtype=np.float32 if source.dtype != np.float64 else np.float64)
    good = np.isfinite(source) if mask is None else np.isfinite(source) & zpt.good_pixels(mask)
    core_radius = model.fwhm if core_radius is None else core_radius
    donors = None

    truth = []
    for k, (name, x, y, kind) in enumerate(zip(fakes["name"], fakes["x"].astype(float), fakes["y"].astype(float),
                                               fakes["inject"])):
        row = dict(_TRUTH)
        row.update(name=str(name), expnum=int(expnum), ccdnum=int(ccdnum), inject=kind, x=x, y=y, mag=mags[k],
                   jitter_px=jitter[k], psf_broaden=broaden[k])
        truth.append(row)
        if not (-0.5 <= x < nx - 0.5 and -0.5 <= y < ny - 0.5):
            row.update(status="off_ccd", flux_adu=np.nan, fluxcal=np.nan)
            continue
        zp = np.nan if zeropoint is None else float(zeropoint.at(x, y)[0])
        if not np.isfinite(zp):
            row.update(status="no_zeropoint", flux_adu=np.nan, fluxcal=np.nan)
            continue
        row["zp"] = zp
        sb, sb_psf = host_surface_brightness(source, good, model, x, y, zp, mode)
        row.update(host_sb_fluxcal=sb, host_sb_psf_fluxcal=sb_psf,
                   host_sb_mag=FLUXCAL_ZP - 2.5 * np.log10(sb) if sb > 0 else np.nan)
        reach = int(np.ceil(core_radius)) + 1
        ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        jj, ii = np.mgrid[max(iy - reach, 0):min(iy + reach + 1, ny), max(ix - reach, 0):min(ix + reach + 1, nx)]
        row["core_masked"] = bool((~good[jj, ii] & (np.hypot(ii - x, jj - y) <= core_radius)).any())

        flux = 10 ** (-0.4 * (mags[k] - zp))          # 0 for mag = inf
        if flux == 0:
            row["status"] = "zero_flux"
            continue
        rng = fake_rng(seed, name, expnum, ccdnum)
        dx, dy = rng.normal(0.0, 1.0, 2) * jitter[k]
        pick = rng.random()                         # drawn for both kinds, so that the noise stream is the same
        shot = 1.0
        if kind == "transplant":
            if donors is None:
                donors = find_donors(source, mask, model, zeropoint, stars, detections, sigma=sigma, gain=gain,
                                     saturation=saturation, r_fit=r_fit, mode=mode)
            usable = donors[flux <= DONOR_MAX_SCALE * donors["flux"].astype(float)]
            row["n_donors"] = len(usable)
            if not len(usable):
                row.update(status="no_donor", flux_adu=np.nan, fluxcal=np.nan)
                continue
            order = np.argsort(np.hypot(usable["x"] - x, usable["y"] - y).to_numpy())[:DONOR_NEAREST]
            donor = usable.iloc[order[int(pick * len(order))]]
            transfer = psf_transfer(model, (donor.x, donor.y), x, y, r_fit, mode)
            scale = flux / (donor.flux * transfer)
            stamp, ix0, iy0 = donor_stamp(source, donor, x + dx, y + dy)
            stamp = stamp * scale
            shot = np.sqrt(max(0.0, 1.0 - scale))    # the scaled copy already holds this share of the shot noise
            row.update(donor_id=str(donor.id), donor_x=donor.x, donor_y=donor.y, donor_ref_mag=donor.ref_mag,
                       donor_nat_mag=donor.nat_mag, donor_flux=donor.flux, donor_flux_err=donor.flux_err,
                       donor_scale=scale, psf_transfer=transfer, flux_cat_adu=flux * donor.flux_cat / donor.flux)
            row["fluxcal_cat"] = row["flux_cat_adu"] * 10 ** (-0.4 * (zp - FLUXCAL_ZP))
            noise_model = model
        else:
            noise_model = broadened(model, broaden[k])
            stamp, ix0, iy0 = render(noise_model, x + dx, y + dy, mode)
            stamp = stamp * flux
        add_stamp(out, stamp, ix0, iy0)
        profile, px0, py0 = render(noise_model, x + dx, y + dy, mode)
        electrons = np.clip(profile, 0, None) * flux * gain
        add_stamp(out, (rng.poisson(electrons) - electrons) / gain * shot, px0, py0)
        row.update(status="masked" if row["core_masked"] else "injected", flux_adu=flux, dx=dx, dy=dy,
                   fluxcal=flux * 10 ** (-0.4 * (zp - FLUXCAL_ZP)))
    return out, truth_table(truth)


def truth_table(rows):
    """Truth rows as a DataFrame with fixed columns and types, also when there are none."""
    table = pd.DataFrame(rows, columns=list(TRUTH_COLUMNS))
    return table.astype({name: type(default) for name, default in _TRUTH})
