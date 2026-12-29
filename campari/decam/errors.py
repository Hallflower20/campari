"""Error model for the fitted fluxes, beyond the sky and photon noise of the epoch itself.

On injected fakes in real images the pull width grows with the surface brightness of the host, from 1 to more than 2.
The cause is astrometric jitter. The static scene is one image of the host, placed in every epoch through that epoch's
WCS. Sources wander about that WCS by some hundredths of a pixel from exposure to exposure. Host and scene then differ
by the shift times the gradient of the host, and the point source takes up what of that looks like the PSF.

Hosts and stars give the same size for it. In r, i and z the median over targets is 0.025 px per axis (6.6 mas), from
the residuals of hosts at epochs without supernova; the centroids of 47 calibration stars, with their proper motion
removed, wander by 0.025 px. Stars on the same CCD do not move together, so this is not an error of the
registration that a better WCS solution would remove, and the rms that staging records for it does not predict it.

In g the shift grows with airmass (refraction differs between the colours of host, stars and night). The setting
registration_airmass_px adds c * tan(z) in quadrature to REG_PX, z being the zenith angle; REG_PX in the table is
the part without it.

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
                How the mean is taken is a setting, see scene_excess: scene_weights "uniform" is the plain mean,
                "inverse_variance" weights the epochs as the fit of the scene does, and scene_shared counts what
                these epochs have in common of FLUXERR_SCALE and FLUXERR_DRIFT.
FLUXERR_DRIFT   registration_drift_px * |gradient|: the part of the registration error that stays for months. Epochs
                share it with a correlation exp(-|dt| / registration_drift_days). It is small, 0.01 px, but it does
                not average down, so near bright galaxies it can rule the error of a light curve. Off unless given.
FLUXERR_FLOOR   flux_floor_mmag as a fraction of the flux of the supernova: the scatter from epoch to epoch that
                calibration stars show beyond their errors. Off unless given. It contains the scatter of the
                zeropoints, so do not add FLUXERR_ZP to it.

With FLUXERR_DRIFT on there is a column ANCHOR_CHI2, the same in all rows: chi-square per degree of freedom of the
nightly residuals of the epochs without supernova, given all errors above. Values above about 3 mean that the source under
the target is itself variable (an active nucleus) or that the scene does not fit; no error model covers that, and such a
target should be left out or looked at.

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
    host_scale: float | dict = 0.0                       # one number, or one per band
    host_scale_days: float = 15.0
    scene: bool = True
    scene_weights: str = "uniform"                       # or "inverse_variance", see scene_excess
    scene_shared: bool = False
    registration_airmass_px: dict | None = None          # px per tan(zenith angle), added in quadrature
    registration_drift_px: dict | None = None
    registration_drift_days: float = 200.0
    flux_floor_mmag: dict | None = None
    provenance: str = ""

    @classmethod
    def from_config(cls, options):
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.decam.error_model settings: {sorted(unknown)}")
        model = cls(**options)
        for name in ("registration_px", "registration_airmass_px", "registration_drift_px", "flux_floor_mmag"):
            values = getattr(model, name)
            if values and any(not (np.isfinite(float(v)) and float(v) >= 0) for v in values.values()):
                raise ValueError(f"error_model.{name} must be 0 or positive in every band, got {values}")
        scales = model.host_scale.values() if isinstance(model.host_scale, dict) else [model.host_scale]
        if min(scales) < 0 or model.registration_spread < 0:
            raise ValueError("error_model.host_scale and registration_spread must be 0 or positive")
        if model.scene_weights not in ("uniform", "inverse_variance"):
            raise ValueError(f"error_model.scene_weights must be uniform or inverse_variance, got {model.scene_weights}")
        if model.scene_shared and model.scene_weights == "uniform":
            raise ValueError("error_model.scene_shared needs scene_weights: inverse_variance")
        if not (model.host_scale_days > 0 and model.registration_drift_days > 0):
            raise ValueError("error_model.host_scale_days and registration_drift_days must be positive")
        return model

    def _band(self, name, band):
        values = getattr(self, name)
        if band not in values:
            raise ValueError(f"error_model.{name} has no value for band {band}")
        return float(values[band])

    def registration(self, band):
        return self._band("registration_px", band)

    def scale(self, band):
        return self._band("host_scale", band) if isinstance(self.host_scale, dict) else self.host_scale

    def floor(self, band):
        """Fractional flux error, or None if the floor is off."""
        return None if not self.flux_floor_mmag else self._band("flux_floor_mmag", band) / MMAG


def _common(size, time, days):
    """Covariance of an error with signed size `size` that epochs share with a correlation exp(-|dt| / days)."""
    return np.outer(size, size) * np.exp(-np.abs(time[:, None] - time) / days)


def scene_excess(sky, independent, shared, time):
    """R, the excess variance of the scene under the target in units of its variance from sky noise alone.

    The scene is a weighted least-squares fit, with weights W = 1 / sky^2 that do not know the other errors. If its
    normal matrix is S and the errors have covariance W^-1 + D, the covariance of the scene is S^-1 + S^-1 A'W D W A S^-1.
    Take the one combination of grid points that matters here, a point source at the target. Its best estimate from the
    epochs without supernova is sum(w x) / sum(w), x being the point-source flux of an epoch in the scene's place and
    w = 1 / sky^2 of that flux. Its variance is 1 / sum(w) from sky noise, and w'D w / sum(w)^2 from the rest, so

        R = w'D w / sum(w),    D_ij = delta_ij independent_i + sum over k of s_ki s_kj exp(-|t_i - t_j| / days_k)

    For a diagonal D this is the mean of D_ii / sky_i^2 with weights w_i. The scene is one image for all PSFs, so this is
    an approximation when the seeing of the epochs differs much.

    sky : error of each epoch's point-source flux from sky noise
    independent : variance of the errors that epochs do not share
    shared : list of (signed size s_k in each epoch, days_k) of the errors that epochs share
    """
    weight = 1 / sky ** 2
    excess = np.sum(weight ** 2 * independent)
    for size, days in shared:
        excess += np.sum(_common(weight * size, time, days))
    return float(excess / np.sum(weight))


def registration_scatter(residual, variance, gradient, median, spread, fixed=0.0):
    """Rms registration error per axis, in pixels, of one target in one band.

    residual, variance : point-source flux that the epochs without supernova show at the target after the fit, and its
        variance without registration errors
    gradient : projected host gradient of these epochs, flux per pixel
    median, spread : prior, log-normal
    fixed : known variance of the shift, in px^2, to which the scatter adds

    Returns the square root of the posterior mean of the squared scatter. With a faint host or few epochs that is the
    prior's, median * exp(spread^2). Residuals count as at most 5 sigma, so that one artefact cannot set the value.
    """
    if spread == 0 or median == 0:
        return median
    grid = median * np.exp(spread * np.linspace(-5, 5, 101))
    total = (variance + fixed * gradient ** 2)[:, None] + grid ** 2 * gradient[:, None] ** 2
    log_like = -0.5 * np.sum(np.log(total) + np.minimum(residual[:, None] ** 2 / total, 25.0), axis=0)
    log_post = log_like - 0.5 * (np.log(grid / median) / spread) ** 2
    weight = np.exp(log_post - log_post.max())
    return float(np.sqrt(np.sum(weight * grid ** 2) / np.sum(weight)))


def anchor_consistency(residual, independent, shared, time, night):
    """chi-square per degree of freedom of the nightly mean residuals about a constant, which the scene absorbs.

    residual : point-source flux in the residuals of the epochs without supernova
    independent, shared : as in scene_excess, with the sky variance included in independent
    Returns NaN with fewer than 5 nights.
    """
    nights, index = np.unique(night, return_inverse=True)
    if len(nights) < 5:
        return np.nan
    weight = 1 / independent
    norm = np.bincount(index, weight)

    def mean(values):
        return np.bincount(index, weight * values) / norm

    cov = np.diag(1 / norm)
    for size, days in shared:
        cov += _common(mean(size), mean(time), days)
    chol = np.linalg.cholesky(cov)
    one, y = np.linalg.solve(chol, np.ones(len(nights))), np.linalg.solve(chol, mean(residual))
    return float((y @ y - (one @ y) ** 2 / (one @ one)) / (len(nights) - 1))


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
    scale = model.scale(band) * np.abs(table["HOST_FLUX"].to_numpy(float))
    sky, photon = table["PSF_SKYERR"].to_numpy(float), table["HOST_PHOTERR"].to_numpy(float)
    known_part = sky ** 2 + photon ** 2 + scale ** 2
    anchors = ~free & used & np.isfinite(known_part) & np.isfinite(gradient) & np.isfinite(dark)
    if model.registration_airmass_px:
        tan2 = np.maximum(table["AIRMASS"].to_numpy(float) ** 2 - 1, 0)
        with_airmass = model._band("registration_airmass_px", band) ** 2 * tan2
        shift = registration_scatter(dark[anchors], known_part[anchors], gradient[anchors], model.registration(band),
                                     model.registration_spread, with_airmass[anchors])
        registration = np.sqrt(shift ** 2 + with_airmass) * gradient
    else:
        shift = registration_scatter(dark[anchors], known_part[anchors], gradient[anchors], model.registration(band),
                                     model.registration_spread)
        registration = shift * gradient
    if "AST_POOR_PX" in table.columns:
        ast_px = np.nan_to_num(table["AST_POOR_PX"].to_numpy(float), nan=0.0)
        ast_loss = np.nan_to_num(table["AST_POOR_LOSS"].to_numpy(float), nan=0.0)
        poor = ast_px > 0
        if poor.any():
            f_abs = np.nan_to_num(np.abs(table["FLUXCAL"].to_numpy(float)), nan=0.0)
            registration = np.where(
                poor,
                np.sqrt(registration ** 2 + (ast_px * gradient) ** 2 + (ast_loss * f_abs) ** 2),
                registration,
            )

    # R: how much noisier than their sky the epochs are that determine the scene.
    drift = model._band("registration_drift_px", band) * gradient if model.registration_drift_px else None
    drift2 = 0.0 if drift is None else drift ** 2
    extra = (registration ** 2 + scale ** 2 + photon ** 2 + drift2) / sky ** 2
    if not model.scene or not anchors.any():
        ratio = 0.0
    elif model.scene_weights == "uniform":
        ratio = float(np.mean(extra[anchors]))
    else:
        independent, shared = registration ** 2 + photon ** 2, []
        if model.scene_shared:
            shared.append(((model.scale(band) * table["HOST_FLUX"].to_numpy(float))[anchors], model.host_scale_days))
            if drift is not None:
                shared.append((drift[anchors], model.registration_drift_days))
        else:
            independent = independent + scale ** 2 + drift2
        ratio = scene_excess(sky[anchors], independent[anchors], shared, table["MJD"].to_numpy(float)[anchors])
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
    if drift is not None:
        terms["FLUXERR_DRIFT"] = on_free(drift)
    floor = model.floor(band)
    if floor is not None:
        terms["FLUXERR_FLOOR"] = on_free(floor * np.abs(table["FLUXCAL"].to_numpy(float)))
    if drift is not None:
        everything = [(model.scale(band) * table["HOST_FLUX"].to_numpy(float)[anchors], model.host_scale_days),
                      (drift[anchors], model.registration_drift_days)]
        table["ANCHOR_CHI2"] = anchor_consistency(
            dark[anchors], (sky ** 2 + photon ** 2 + registration ** 2)[anchors], everything,
            table["MJD"].to_numpy(float)[anchors], table["NIGHT"].to_numpy()[anchors])
    raw = table["FLUXCALERR"].to_numpy(float)
    total = np.sqrt(raw ** 2 + sum(value ** 2 for value in terms.values()))
    extra_cols = {}
    if "AST_POOR_PX" in table.columns:
        dark_err = np.where(~free & used, np.sqrt(sky ** 2 + photon ** 2 + registration ** 2 + scale ** 2 + drift2),
                            np.nan)
        extra_cols["DARK_FLUXERR"] = dark_err
    table = table.assign(**terms, **extra_cols, REG_PX=shift, FLUXCALERR_RAW=raw, FLUXCALERR=total,
                         FLUXERR_OURS_BASESUB=total)

    # The rest of what the table holds beyond the fit covariance is independent between epochs.
    signed = np.nan_to_num(model.scale(band) * table["HOST_FLUX"].to_numpy(float)[free])
    time = table["MJD"].to_numpy(float)[free]
    shared = _common(signed, time, model.host_scale_days)
    if drift is not None:
        shared = shared + _common(np.nan_to_num(drift[free]), time, model.registration_drift_days)
    cov = flux_cov + scene + np.where(np.outer(known, known), shared, 0.0)
    variance = total[free] ** 2
    diagonal = np.where(np.isfinite(variance) & known, variance, np.inf)
    cov[np.diag_indices_from(cov)] = diagonal
    return table, cov
