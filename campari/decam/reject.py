"""Rejection of bad pixels and bad epochs, from the residuals of the scene-model fit alone.

An artefact that the data-quality mask missed (bleed column, cosmic ray, satellite, ghost) in one epoch offsets that
epoch's flux, and through the static scene the fluxes of all others. Fluxes are never compared with anything here,
neither with other epochs nor with a catalogue: only pixels are compared with the model.

Expected variance of the residual of a pixel, for an epoch with sky variance s^2, transient model T, static model H:

    V = s^2 + c (T + H) + (k g(r) T)^2 + (k H)^2 + (d |dM/dq|)^2

c (T + H)     photon noise; c is the variance per unit flux.
k g(r) T      error of the PSF model as a fraction of the local flux. A small shift or change of width gives a
              fraction that grows with the distance r from the centre, so g = min(1, 0.2 + r / FWHM). k was measured on
              calibration stars, see MODEL_ERROR. A bright source is allowed its larger residuals, so that rejection
              does not depend on its flux.
k H           the same error for the host. H is taken above its 10th percentile, since its zero level is degenerate
              with the sky.
d |dM/dq|     error d of the position, if the position is not fitted: the change of the model M = T + H for a source d
              away from its assumed place. The static scene absorbs part of that and then disagrees with the
              epochs without the transient, so this term is there for them too. Without it, a bright supernova at a
              position 0.3 px off costs all other epochs their central pixels.

Three more terms and one more rule are off by default (settings registration_px, width_error, max_anchor_core_loss):

(e |grad(T + H)|)^2         error e per axis of the registration of a single exposure. It is there whether or not the
                            position is fitted, and unlike d it does not move the static scene.
(f s^2 lap(T + H))^2        error of the PSF's width as a fraction f, s being its Gaussian sigma. k g(r) T allows only
                            0.2 k at the centre, where a width error has its largest effect, 2 f T.
anchor epochs with bad pixels in the core of the target can be rejected as epochs with the transient are; without
the rule they lose only the pixels.

Method, for one band
--------------------
1. Robust fit. All weights are multiplied by 1 / (1 + z^2 / 9), z^2 = residual^2 / V, and the fit is repeated until they
   settle. In a plain fit an artefact of 10^4 sigma in one of 200 epochs leaves 50 sigma residuals in the other 199.
2. Pixels. Pixels with |z| > seed_sigma are bad, with all pixels connected to them that have |z| > grow_sigma, and
   the neighbours of these.
3. Epochs. An epoch is rejected as a whole if its remaining pixels have mean z^2 > max_chi2 (an artefact without sharp
   edges), counting only pixels where the photon and sky noise exceed the other terms, so that this does not depend
   on how good the PSF model of a bright source is; if more than max_bad_fraction of its pixels are bad; or if the
   bad pixels hold more than max_core_loss of the information on the transient's flux (sum of PSF^2).
4. Plain fit of the remaining pixels with their original weights. Steps 2 to 4 are repeated until nothing changes.
   Pixels can come back, epochs cannot.

What is left is thus fitted exactly as without rejection. If more than max_epoch_fraction of the epochs would go, or
more than max_touched_fraction would lose pixels or go, the model is wrong rather than the data, and nothing is
rejected.
"""

from dataclasses import dataclass, field, fields

import numpy as np
from scipy import ndimage

# k: PSF-model error as a fraction of the local flux, beyond 0.8 FWHM from the centre. It is the value that gives unit
# scatter (NMAD) to the residuals of pixels with a transient S/N above 10, for 39 calibration stars of DES field S1 in
# griz with fitted positions: 0.054 +- 0.007. The other 38 stars give 0.039 +- 0.005. The scatter differs from star to
# star, so residuals scaled with this value are on the small side (NMAD 0.81 to 0.87) for those.
MODEL_ERROR = 0.054

# Bits of the REJECT column.
REJECT_PIXELS = 1      # some pixels rejected; the epoch is used
REJECT_CHI2 = 2        # epoch rejected: poor chi-square of the remaining pixels
REJECT_MANY = 4        # epoch rejected: too many bad pixels
REJECT_CORE = 8        # epoch rejected: bad pixels in the core of the transient
REJECT_EPOCH = REJECT_CHI2 | REJECT_MANY | REJECT_CORE

ROBUST_SCALE = 3.0
MAX_ROBUST_ITERATIONS = 12
MAX_ITERATIONS = 6
MIN_QUIET_PIXELS = 50  # fewer do not give a meaningful mean z^2
_NEIGHBOURS = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class RejectSettings:
    """Settings under photometry.campari.decam.reject."""

    enabled: bool = False
    model_error: float = MODEL_ERROR
    position_error_px: float = 0.3
    seed_sigma: float = 5.0
    grow_sigma: float = 3.0
    max_chi2: float = 1.5
    max_bad_fraction: float = 0.3
    max_core_loss: float = 0.2
    max_epoch_fraction: float = 0.3
    max_touched_fraction: float = 0.5
    registration_px: float = 0.0
    width_error: float = 0.0
    max_anchor_core_loss: float = 1.0
    salvage_window: bool = False

    @classmethod
    def from_config(cls, options):
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.decam.reject settings: {sorted(unknown)}")
        bool_keys = ("enabled", "salvage_window")
        return cls(**{k: bool(v) if k in bool_keys else float(v) for k, v in options.items()})


@dataclass
class Rejection:
    """What was rejected in one band. Lists and arrays are in the order of BlockFit.images.

    status : "clean" (nothing to reject), "rejected", or "too_many" (nothing was rejected, see the module docstring)
    flags : REJECT_* bits per image
    n_bad : rejected pixels per image, without those of epochs rejected as a whole
    last : image index -> dict(flux, sigma, chi2, npix), the fit of a rejected epoch when it last took part
    iterations : (robust fits, plain fits)
    """

    status: str
    flags: np.ndarray
    n_bad: np.ndarray
    iterations: tuple
    last: dict = field(default_factory=dict)
    masks: list = field(default_factory=list)


class Rejector:
    """Rejection for one BlockFit made with reweightable=True.

    photon_scale : variance per unit flux of each image, i.e. flux units per electron
    fwhm : PSF FWHM of each image in pixels
    position_error_px : d above; 0 if the position is fitted
    """

    def __init__(self, problem, photon_scale, fwhm, pixel_scale, settings, position_error_px):
        self.problem, self.settings = problem, settings
        self.photon_scale = photon_scale
        self.fwhm, self.pixel_scale = fwhm, pixel_scale
        self.position_error = position_error_px * pixel_scale
        self.step = 0.1 * pixel_scale
        self.initial = problem.initial_weights
        self.count = len(problem.images)
        self.masks = [np.zeros(len(w), dtype=bool) for w in self.initial]
        self.flags = np.zeros(self.count, dtype=int)
        self.last = {}
        self.shapes = {}
        self.robust = self.plain = 0

    def _residuals(self, solution):
        """Lists of z, of transient models, and of the pixels where noise exceeds the errors of the model.

        z is 0 where a pixel has no weight.
        """
        zs, transients, quiet = [], [], []
        for i, image in enumerate(self.problem.images):
            weight = self.initial[i]
            used = weight > 0
            transient, slope, static, sky = self.problem.components(solution, i)
            host = static - np.percentile(static[used], 10) if used.any() else static
            host = np.maximum(host, 0)
            shape = self._error_shape(i, image, solution.offset)
            k = self.settings.model_error
            noise = 1 / np.where(used, weight, 1.0) + self.photon_scale[i] * (np.maximum(transient, 0) + host)
            model = (k * shape * transient) ** 2 + (k * host) ** 2 + (self.position_error * slope) ** 2
            residual = np.where(used, self.problem.data[i], 0.0) - transient - static - sky
            if self.settings.registration_px or self.settings.width_error:
                model = model + self._single_exposure_error(i, transient + static)
            zs.append(np.where(used, residual / np.sqrt(noise + model), 0.0))
            transients.append(transient)
            quiet.append(model < noise)
        return zs, transients, quiet

    def _single_exposure_error(self, i, light):
        """Variance of each pixel from errors of one exposure's registration and PSF width."""
        # Beyond the pixels with weight and their neighbours the static model is not kept (0). The differences below
        # reach one pixel, so they are right wherever there is weight.
        light = light.reshape(self.problem.images[i].image_shape)
        slope_y, slope_x = np.gradient(light)
        variance = self.settings.registration_px ** 2 * (slope_x ** 2 + slope_y ** 2)
        if self.settings.width_error:
            curvature = np.zeros_like(light)
            curvature[1:-1, 1:-1] = (light[2:, 1:-1] + light[:-2, 1:-1] + light[1:-1, 2:] + light[1:-1, :-2]
                                     - 4 * light[1:-1, 1:-1])
            variance = variance + (self.settings.width_error * (self.fwhm[i] / 2.3548) ** 2 * curvature) ** 2
        return variance.ravel()

    def _core(self, i, transient, offset):
        """Weight of each pixel in the flux of a point source at the target: PSF^2, for an anchor a Gaussian's."""
        if i >= self.problem.num_dark:
            return transient ** 2
        image = self.problem.images[i]
        x, y = image.get_wcs().world_to_pixel(*self.problem.moved_position(offset))
        rows, columns = np.indices(image.image_shape)
        return np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / (self.fwhm[i] / 2.3548) ** 2).ravel()

    def _error_shape(self, i, image, offset):
        """g(r) of image i. Kept, because it only changes with the offset."""
        if self.shapes.get(i, (None,))[0] != offset:
            x, y = image.get_wcs().world_to_pixel(*self.problem.moved_position(offset))
            rows, columns = np.indices(image.image_shape)
            radius = np.hypot(columns - x, rows - y).ravel()
            self.shapes[i] = (offset, np.minimum(1.0, 0.2 + radius / self.fwhm[i]))
        return self.shapes[i][1]

    def _bad_pixels(self, z, i):
        shape = self.problem.images[i].image_shape
        z = np.abs(z).reshape(shape)
        labels, _ = ndimage.label(z > self.settings.grow_sigma, structure=_NEIGHBOURS)
        seeds = np.unique(labels[z > self.settings.seed_sigma])
        bad = np.isin(labels, seeds[seeds > 0])
        return ndimage.binary_dilation(bad, structure=_NEIGHBOURS).ravel() if bad.any() else bad.ravel()

    def _judge(self, solution, zs, transients, quiet):
        """Update masks and flags from residuals. Returns True if anything changed."""
        changed = False
        for i, z in enumerate(zs):
            if self.flags[i] & REJECT_EPOCH:
                continue
            used = self.initial[i] > 0
            if not used.any():
                continue
            bad = self._bad_pixels(z, i) & used
            good = used & ~bad & quiet[i]
            flag = REJECT_PIXELS if bad.any() else 0
            if bad.sum() > self.settings.max_bad_fraction * used.sum():
                flag |= REJECT_MANY
            elif good.sum() >= MIN_QUIET_PIXELS and np.mean(z[good] ** 2) > self.settings.max_chi2:
                flag |= REJECT_CHI2
            limit = self.settings.max_core_loss if i >= self.problem.num_dark else self.settings.max_anchor_core_loss
            if bad.any() and limit < 1:
                power = self._core(i, transients[i], solution.offset)
                if power[used].sum() > 0 and power[bad].sum() > limit * power[used].sum():
                    flag |= REJECT_CORE
            if flag & REJECT_EPOCH:
                self._remember(solution, i)
            changed |= flag != self.flags[i] or not np.array_equal(bad, self.masks[i])
            self.flags[i], self.masks[i] = flag, bad
        return changed

    def _remember(self, solution, i):
        """Store the fit of an epoch that is about to be rejected."""
        weight = self.initial[i]
        used = weight > 0
        transient, _, static, sky = self.problem.components(solution, i)
        residual = (self.problem.data[i] - transient - static - sky)[used]
        self.last[i] = {"chi2": float(np.sum(weight[used] * residual ** 2)), "npix": int(used.sum())}
        if i >= self.problem.num_dark:
            j = i - self.problem.num_dark
            self.last[i] |= {"flux": float(solution.flux[j]), "sigma": float(solution.flux_sigma[j])}

    def _set_weights(self, factors=None):
        weights = []
        for i, weight in enumerate(self.initial):
            if self.flags[i] & REJECT_EPOCH:
                weights.append(np.zeros(len(weight)))
            else:
                weights.append(np.where(self.masks[i], 0.0, weight) if factors is None else weight * factors[i])
        self.problem.set_weights(weights)

    def run(self, offset=(0.0, 0.0)):
        """Reject at a given offset of the transient, starting from what was rejected before.

        Leaves the problem with the weights of the remaining pixels. Returns True if the rejections changed.
        """
        before = self.flags.copy(), [m.copy() for m in self.masks]
        solution = self.problem.evaluate(offset, self.step)
        zs, transients, quiet = self._residuals(solution)
        self.plain += 1
        first = not any(m.any() for m in self.masks) and not self.flags.any()
        if first and max(np.abs(z).max() for z in zs) > self.settings.seed_sigma:
            factors = None
            for _ in range(MAX_ROBUST_ITERATIONS):
                previous = factors
                factors = [1 / (1 + (z / ROBUST_SCALE) ** 2) for z in zs]
                if previous is not None and max(np.abs(a - b).max() for a, b in zip(factors, previous)) < 0.05:
                    break
                self._set_weights(factors)
                solution = self.problem.evaluate(offset, self.step)
                zs, transients, quiet = self._residuals(solution)
                self.robust += 1
        for _ in range(MAX_ITERATIONS):
            if not self._judge(solution, zs, transients, quiet):
                break
            self._set_weights()
            solution = self.problem.evaluate(offset, self.step)
            zs, transients, quiet = self._residuals(solution)
            self.plain += 1
        # The robust fits may have changed the weights without anything being rejected in the end.
        self._set_weights()
        return not np.array_equal(before[0], self.flags) or \
            any(not np.array_equal(a, b) for a, b in zip(before[1], self.masks))

    def result(self):
        """The Rejection. If too many epochs went, restores all pixels first, so the caller must solve again."""
        epochs = (self.flags & REJECT_EPOCH) != 0
        iterations = (self.robust, self.plain)
        n_bad = np.array([0 if gone else int(mask.sum()) for gone, mask in zip(epochs, self.masks)])
        if epochs.sum() > self.settings.max_epoch_fraction * self.count \
                or np.sum(self.flags != 0) > self.settings.max_touched_fraction * self.count:
            self.problem.set_weights(self.initial)
            return Rejection("too_many", np.zeros(self.count, dtype=int), np.zeros(self.count, dtype=int), iterations,
                             masks=[np.zeros(len(m), dtype=bool) for m in self.masks])
        status = "rejected" if self.flags.any() else "clean"
        return Rejection(status, self.flags.copy(), n_bad, iterations,
                         {i: self.last[i] for i in np.flatnonzero(epochs)},
                         masks=[m.copy() for m in self.masks])
