"""Error model for the fitted fluxes, beyond the sky and photon noise of the epoch itself.

On injected fakes in real images the pull width grows with the surface brightness of the host, from 1 to more than 2.
The cause is astrometric jitter. The static scene is one image of the host, placed in every epoch through that epoch's
WCS. Sources wander about that WCS by some hundredths of a pixel from exposure to exposure. Host and scene then differ
by the shift times the gradient of the host, and the point source takes up what of that looks like the PSF.

Hosts and stars give the same size for it. In r, i and z the median over targets is 0.025 px per axis (6.6 mas), from
the residuals of hosts at epochs without supernova; the centroids of 47 calibration stars, with their proper motion
removed, wander by 0.025 px. Stars on the same CCD do not move together, so this is not an error of the
registration that a better WCS solution would remove, and the rms that staging records for it does not predict it.

Terms, each a column of the table, in FLUXCAL:

FLUXERR_REG     REG_PX * |gradient|, the gradient being that of the host projected on the PSF (see host_projections),
                and REG_PX the scatter of the shift per axis in pixels. It differs between targets, and the epochs
                without supernova measure it: see registration_scatter. Independent between epochs: a shift common to
                all epochs is absorbed by the scene.
FLUXERR_SCALE   host_scale * |host under the PSF|: error of the flux scale or of the PSF normalisation of an epoch at
                the place of the target. Epochs share it with a correlation exp(-|dt| / host_scale_days). At
                epochs without supernova the residuals on hosts have a common part of about half this variance
                within four days, a quarter within a month and little beyond; those that follow the gradient,
                i.e. FLUXERR_REG, have none at any separation.
FLUXERR_SCENE   errors of the scene. The solver gives the covariance T that the scene brings to the fluxes when all
                epochs have sky noise only. The epochs that determine the scene also have photon noise of the
                host and the two errors above. That scales T by 1 + R, where R is the mean over the epochs without
                supernova of (these variances / sky variance), all for the flux of a point source at the target. The
                added part R * T is common to the light curve, with the off-diagonal elements of T.
FLUXERR_FLOOR   flux_floor_mmag as a fraction of the flux of the supernova: the scatter from epoch to epoch that
                calibration stars show beyond their errors. Off unless given. It contains the scatter of the
                zeropoints, so do not add FLUXERR_ZP to it.

With the model on, FLUXCALERR includes these terms, FLUXCALERR_RAW is the value without them, and the covariance file
has flux_cov_total, whose diagonal is FLUXCALERR^2. flux_cov is unchanged.
"""

from dataclasses import dataclass, field, fields

import numpy as np

MMAG = 1000 * 2.5 / np.log(10)  # mmag per unit fractional change of flux
BANDS = "griz"

SIGMA_PER_FWHM = 1 / 2.3548


def host_projections(host, psf, good, fwhm):
    """What a small error of the host model does to the flux fitted to a point source on it.

    The flux of an epoch is fitted with uniform weights to PSF plus constant sky. A change dH of the image then changes
    it by e . dH, with e = p / (p . p), where p is the PSF on the used pixels minus its mean there. The projections are
    this product for the changes that errors of one epoch can make to its host model H:

    host      H itself: change per unit fractional error of the flux scale
    grad_x    dH/dx, grad_y dH/dy: change per pixel of registration error
    width     s^2 (d2H/dx2 + d2H/dy2), s = fwhm / 2.35: change per unit fractional error of the PSF width. (For a
              Gaussian PSF of width s that is dH / dln s, whatever the scene.)
    pixels    sqrt(sum (e H)^2): change per unit fractional error of H that is independent from pixel to pixel

    host, psf : square images; psf has unit flux
    good : boolean image, pixels used in the fit
    fwhm : FWHM of the PSF in pixels

    Returns a dict of floats in the units of host, or NaN if too few pixels are used.
    """
    names = ("host", "grad_x", "grad_y", "width", "pixels")
    if good.sum() < 3:
        return dict.fromkeys(names, np.nan)
    p = np.where(good, psf - psf[good].mean(), 0.0)
    estimator = p / np.sum(p ** 2)
    level = host - np.median(host[good])  # the zero level is degenerate with the sky, and e sums to 0
    grad_y, grad_x = np.gradient(host)
    laplacian = np.zeros_like(host)
    laplacian[1:-1, 1:-1] = (host[2:, 1:-1] + host[:-2, 1:-1] + host[1:-1, 2:] + host[1:-1, :-2]
                             - 4 * host[1:-1, 1:-1])
    width = (fwhm * SIGMA_PER_FWHM) ** 2 * laplacian
    out = {name: float(np.sum(estimator * image))
           for name, image in (("host", host), ("grad_x", grad_x), ("grad_y", grad_y), ("width", width))}
    out["pixels"] = float(np.sqrt(np.sum((estimator * np.maximum(level, 0)) ** 2)))
    return out


@dataclass(frozen=True)
class ErrorModel:
    """Settings under photometry.campari.decam.error_model. Per-band values are dicts band -> number."""

    enabled: bool = False
    registration_px: dict = field(default_factory=dict)  # median over targets of REG_PX
    registration_spread: float = 0.39                    # standard deviation of ln REG_PX between targets
    host_scale: float = 0.0
    host_scale_days: float = 15.0
    scene: bool = True
    flux_floor_mmag: dict | None = None
    provenance: str = ""

    @classmethod
    def from_config(cls, options):
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.decam.error_model settings: {sorted(unknown)}")
        model = cls(**options)
        for name in ("registration_px", "flux_floor_mmag"):
            values = getattr(model, name)
            if values and any(not (np.isfinite(float(v)) and float(v) >= 0) for v in values.values()):
                raise ValueError(f"error_model.{name} must be 0 or positive in every band, got {values}")
        if model.host_scale < 0 or model.registration_spread < 0:
            raise ValueError("error_model.host_scale and registration_spread must be 0 or positive")
        if not model.host_scale_days > 0:
            raise ValueError("error_model.host_scale_days must be positive")
        return model

    def _band(self, name, band):
        values = getattr(self, name)
        if band not in values:
            raise ValueError(f"error_model.{name} has no value for band {band}")
        return float(values[band])

    def registration(self, band):
        return self._band("registration_px", band)

    def floor(self, band):
        """Fractional flux error, or None if the floor is off."""
        return None if not self.flux_floor_mmag else self._band("flux_floor_mmag", band) / MMAG


def registration_scatter(residual, variance, gradient, median, spread):
    """Rms registration error per axis, in pixels, of one target in one band.

    residual, variance : point-source flux that the epochs without supernova show at the target after the fit, and its
        variance without registration errors
    gradient : projected host gradient of these epochs, flux per pixel
    median, spread : prior, log-normal

    Returns the square root of the posterior mean of the squared scatter. With a faint host or few epochs that is the
    prior's, median * exp(spread^2). Residuals count as at most 5 sigma, so that one artefact cannot set the value.
    """
    if spread == 0 or median == 0:
        return median
    grid = median * np.exp(spread * np.linspace(-5, 5, 101))
    total = variance[:, None] + grid ** 2 * gradient[:, None] ** 2
    log_like = -0.5 * np.sum(np.log(total) + np.minimum(residual[:, None] ** 2 / total, 25.0), axis=0)
    log_post = log_like - 0.5 * (np.log(grid / median) / spread) ** 2
    weight = np.exp(log_post - log_post.max())
    return float(np.sqrt(np.sum(weight * grid ** 2) / np.sum(weight)))


def add_model_errors(table, flux_cov, model, position_cov=None):
    """Add the terms of the error model to one band's table.

    table : per-epoch table in time order, with FLUXCALERR and its parts, and the columns PSF_SKYERR (error of the
        epoch's flux from sky noise alone, for a known scene), HOST_FLUX, HOST_GRAD and HOST_PHOTERR (error
        from the photon noise of the host) for every epoch, and DARK_FLUX (point-source flux in the residuals at the
        target) for the epochs without supernova
    flux_cov : covariance of the fluxes of the IN_WINDOW rows from the fit, on the same scale
    position_cov : the part of flux_cov that comes from a fitted position, or None

    Returns (table with the new columns, total covariance of the IN_WINDOW fluxes).
    """
    table = table.copy()
    free = table["IN_WINDOW"].to_numpy(bool)
    used = table["USED"].to_numpy(bool) if "USED" in table else np.ones(len(table), dtype=bool)
    band = table["band"].iloc[0]
    gradient, dark = table["HOST_GRAD"].to_numpy(float), table["DARK_FLUX"].to_numpy(float)
    scale = model.host_scale * np.abs(table["HOST_FLUX"].to_numpy(float))
    sky, photon = table["PSF_SKYERR"].to_numpy(float), table["HOST_PHOTERR"].to_numpy(float)
    known_part = sky ** 2 + photon ** 2 + scale ** 2
    anchors = ~free & used & np.isfinite(known_part) & np.isfinite(gradient) & np.isfinite(dark)
    shift = registration_scatter(dark[anchors], known_part[anchors], gradient[anchors], model.registration(band),
                                 model.registration_spread)
    registration = shift * gradient

    # R: how much noisier than their sky the epochs are that determine the scene.
    extra = (registration ** 2 + scale ** 2 + photon ** 2) / sky ** 2
    ratio = float(np.mean(extra[anchors])) if model.scene and anchors.any() else 0.0
    # T: covariance of the fluxes less the part of each epoch by itself. Infinite variances mark undetermined fluxes.
    known = np.isfinite(np.diag(flux_cov))
    fit_cov = flux_cov if position_cov is None else flux_cov - position_cov
    scene = np.where(np.outer(known, known), fit_cov, 0.0)
    own = np.where(known, sky[free] ** 2, 0.0)
    scene[np.diag_indices_from(scene)] = np.maximum(np.diag(scene) - own, 0.0)
    scene *= ratio

    def on_free(values):
        return np.where(free, values, np.nan)

    scene_error = np.full(len(table), np.nan)
    scene_error[free] = np.sqrt(np.diag(scene))
    terms = {"FLUXERR_REG": on_free(registration), "FLUXERR_SCALE": on_free(scale), "FLUXERR_SCENE": scene_error}
    floor = model.floor(band)
    if floor is not None:
        terms["FLUXERR_FLOOR"] = on_free(floor * np.abs(table["FLUXCAL"].to_numpy(float)))
    raw = table["FLUXCALERR"].to_numpy(float)
    total = np.sqrt(raw ** 2 + sum(value ** 2 for value in terms.values()))
    table = table.assign(**terms, REG_PX=shift, FLUXCALERR_RAW=raw, FLUXCALERR=total, FLUXERR_OURS_BASESUB=total)

    # The rest of what the table holds beyond the fit covariance is independent between epochs.
    signed = np.nan_to_num(model.host_scale * table["HOST_FLUX"].to_numpy(float)[free])
    time = table["MJD"].to_numpy(float)[free]
    shared = np.outer(signed, signed) * np.exp(-np.abs(time[:, None] - time) / model.host_scale_days)
    cov = flux_cov + scene + np.where(np.outer(known, known), shared, 0.0)
    variance = total[free] ** 2
    diagonal = np.where(np.isfinite(variance) & known, variance, np.inf)
    cov[np.diag_indices_from(cov)] = diagonal
    return table, cov
