"""Position of the transient, fitted inside the scene model.

One sky offset (east, north) from the input position is common to all epochs of a target, in one band or in several
bands together. It is estimated jointly with everything else in the model. For a trial offset q the solver gives the
best static scene a, skies and fluxes F_i, and, through the derivatives of each epoch's PSF stamp with respect to q
(columns F_i dP_i/dq), the normal equations of q with all of those eliminated (SceneSolution.shape_terms):

    fisher . dq = gradient

That is the Gauss-Newton step of the full problem, not a fit of q at fixed fluxes. Bands share nothing but q, so for a
joint fit their fisher matrices and gradients add. The PSFs are rendered again at the new offset, and so on until the
step is negligible. The projections make the covariance of q marginal over scene, skies and fluxes.

Covariance at low signal-to-noise. The fisher matrix contains the measured fluxes squared, to which noise adds one
unit of (S/N)^2 per epoch. With S the total S/N of n epochs, it overstates the curvature of the chi-square by
r = (S^2 + n) / S^2, and the noise of the gradient is larger by the same factor than for known fluxes. The
covariance is therefore the inverse of fisher / r^2 (plus the prior).

That is r / (what known fluxes would give): with one free flux per epoch, an epoch without light still adds the noise of
its gradient, and nothing in the images says that it is empty. Such epochs widen the scatter but do not bias the
position. Toy fits (point source, FWHM 4 px, S = 15, 350 epochs of which 40 lit) scatter by 0.27 px per axis, 0.25 px
is quoted, and 0.16 px would be possible.

Weights from the light curve (light_curve_days > 0). A light curve is smooth, so the neighbours in time tell which
epochs are empty. Each flux gets a Gaussian prior around 0 whose width is the mean flux of the band's other epochs
within light_curve_days, see light_curve_widths. This multiplies the epoch's part of the objective by w = width^2 /
(width^2 + sigma^2), and r becomes sum(w^2 z^2) / sum(w (z^2 - 1)) with z the S/N of each flux. The toy fits then
scatter by 0.18 px, as with the true light curve. An epoch's own flux must not decide its weight: a cut on it (|z| > 2
at the input position) picks epochs whose noise agrees with the input, and leaves a third of an input error of 1.3 px
in place. The prior is used to find the position only: the final fluxes are fitted without it.

Safeguards
----------
Prior. DES scene modelling uses a flat prior within 2 px (Brout et al. 2019, Sec. 3.3). Here it is a Gaussian of
1 px per axis, which has the same rms as that disc. It keeps the equations solvable whatever the data say, and
shrinks an offset measured to 0.1 px by only 1%. A result further than 2 px from the input is rejected.

Signal-to-noise. The fitted position follows the noise, always towards higher flux: the fitted fluxes are too high by
a fraction of 1 to 2 / S^2 (simulated light curves of 30 epochs, S from 7 to 50). An input position off by 0.2, 0.3 or
0.4 px makes them too low by about 0.4, 0.9 or 1.7 percent in 3.2 to 5 px seeing, whatever S is. The two are equal near
S = 18, 12 and 9. Below min_total_snr = 15 the position is left alone. S^2 is the sum of (flux / error)^2 minus the
number of epochs, since pure noise contributes 1 per epoch.

By default S is tested at the input position, before any step. If that is off by d, S is too low by the factor
exp(-d^2 / (4 s^2)), s = FWHM / 2.355: 14 percent for 1.3 px and 29 percent for 2 px at a FWHM of 4 px. A source that
is lost in this way keeps the wrong position. With gate_after_fit the test is made at the fitted position, and a
source that fails it still keeps the input. On injected fakes with input errors of 1 px per axis that raises the share
of positions fitted at S = 15 to 20 from 55 to 97 percent (with max_offset_px = 3.5, see scan_position_smoke_fakes).

Reach. 46 fakes of S > 15 end within 0.13 px of the same position (median 0.01) whether they start 0, 1 or 2.7 px away,
so an offset beyond 2 px is as good as a smaller one. What a limit protects from is another source: on hosts brighter
than about r = 19 the residuals of the galaxy can take the position along. The pixels used stay those of the input
position: 12 stars fitted from 2.7 px off centre change by 0.1 mmag on average, and by 0.5 to 1 mmag each.

Uncertainty. A point source on a compact galaxy nucleus looks like a change of the static scene. The fisher matrix
accounts for it: what the grid can absorb is projected out, so the uncertainty grows as the epochs without
transient constrain the scene less. If the marginal uncertainty exceeds max_sigma_px along any direction, the input
position is the better guess and is kept.

Epochs. Registration errors of the exposures look like an offset of the transient. They are added to the covariance, see
registration_covariance. At least min_epochs free-flux epochs are required, so that one badly registered exposure
does not decide.

Refraction. With differential chromatic refraction (campari.decam.dcr) in mode "fit", each band brings one more
parameter, the amplitude of the displacement along the direction to the zenith. It is fitted together with the offset,
in the same equations, and shares its safeguards: if the input position is kept, the amplitude is kept at the centre of
its prior.

Steps. A step is at most max_step_px, about where the PSF stops being linear in the offset, and is halved until the
objective (chi-square plus prior) does not increase.
"""

from dataclasses import dataclass, fields

import numpy as np

FINITE_DIFFERENCE_PX = 0.1  # half-width; wide enough to smooth over pixels crossing the PSF truncation radius


@dataclass(frozen=True)
class PositionSettings:
    """Settings under photometry.campari.decam.position. Lengths are in pixels.

    gate_after_fit : test min_total_snr at the fitted position instead of at the input position
    light_curve_days : weight epochs by the light seen in the same band within this many days; 0 is off
    """

    prior_sigma_px: float = 1.0
    max_offset_px: float = 2.0
    min_total_snr: float = 15.0
    min_epochs: int = 3
    max_sigma_px: float = 0.3
    max_step_px: float = 0.5
    tolerance_px: float = 0.002
    max_iterations: int = 20
    gate_after_fit: bool = False
    light_curve_days: float = 0.0

    @classmethod
    def from_config(cls, options):
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.decam.position settings: {sorted(unknown)}")
        if not isinstance(options.get("gate_after_fit", False), bool):
            raise ValueError("photometry.campari.decam.position.gate_after_fit must be true or false")
        kinds = {"min_epochs": int, "max_iterations": int, "gate_after_fit": bool}
        return cls(**{name: kinds.get(name, float)(value) for name, value in options.items()})


@dataclass
class PositionFit:
    """Result of fit_position. Offsets are (east, north) in arcsec.

    status : "converged", or why the input position was kept: "few_epochs", "low_snr", "poorly_constrained",
        "out_of_bounds" or "not_converged"
    offset : the offset used for the fluxes; (0, 0) unless converged
    cov : 2 x 2 covariance of the fitted offset in arcsec^2, with the prior and the registration errors of the
        exposures; None if no fit was attempted
    cov_registration : the part of cov from the registration errors; None if they were not given
    fitted_offset : the offset the fit arrived at, also if it was then rejected; None if no fit was attempted
    total_snr : S, see the module docstring, at the offset used
    n_epochs : free-flux epochs over all bands
    iterations : Gauss-Newton steps taken
    evaluations : scene solutions computed, over all steps (each covers all bands)
    chi2_drop : decrease of chi-square from the input position to fitted_offset
    amplitudes : amplitude of the refraction used in each band, arcsec per tan(z); empty unless they were fitted
    cov_full : covariance of (east, north, amplitudes), of which cov is the first part; None unless they were fitted
    """

    status: str
    offset: tuple
    cov: np.ndarray | None
    fitted_offset: tuple | None
    total_snr: float
    n_epochs: int
    iterations: int
    evaluations: int
    chi2_drop: float
    cov_registration: np.ndarray | None = None
    amplitudes: tuple = ()
    cov_full: np.ndarray | None = None

    @property
    def moved(self):
        return self.status == "converged"

    def cov_of_band(self, k):
        """Covariance of the parameters that move the transient in band k (in the order of the problems)."""
        if not self.amplitudes:
            return self.cov
        rows = [0, 1, 2 + k]
        return self.cov_full[np.ix_(rows, rows)]


def total_snr(solutions):
    """Total S/N of the transient over all epochs, with the contribution of pure noise removed."""
    z = np.concatenate([s.flux / s.flux_sigma for s in solutions])  # 0 for undetermined fluxes, whose sigma is inf
    count = sum(np.isfinite(s.flux_sigma).sum() for s in solutions)
    return float(np.sqrt(max(np.sum(z ** 2) - count, 0.0)))


def light_curve_widths(solution, mjd, days):
    """Prior width of each epoch's flux, judged from the other epochs of the band within `days` of it.

    It is the size of their inverse-variance weighted mean flux, with the noise of that mean removed in quadrature. The
    epoch's own flux is left out: its noise would otherwise decide how much the epoch counts, and that noise depends on
    the trial position, so epochs would be picked for agreeing with it. Infinite (no prior) without such neighbours.
    """
    known = np.isfinite(solution.flux_sigma)
    weight = np.where(known, 1 / np.where(known, solution.flux_sigma, 1.0) ** 2, 0.0)
    near = (np.abs(np.subtract.outer(mjd, mjd)) <= days) & ~np.eye(len(mjd), dtype=bool)
    total = near @ weight
    safe = np.where(total > 0, total, 1.0)
    mean = near @ (weight * np.where(known, solution.flux, 0.0)) / safe
    return np.where(total > 0, np.sqrt(np.maximum(mean ** 2 - 1 / safe, 0.0)), np.inf)


def _weights(solution, widths):
    """Share of each epoch's (S/N)^2 that a flux prior of this width leaves in the objective."""
    known, free = np.isfinite(solution.flux_sigma), np.isinf(widths)
    ratio = np.where(known & ~free, np.where(free, 0.0, widths) / np.where(known, solution.flux_sigma, 1.0), 0.0) ** 2
    return np.where(known, np.where(free, 1.0, ratio / (ratio + 1)), 0.0)


def fit_position(problems, pixel_scale, settings=PositionSettings(), registration=None, refractions=None, mjd=None):
    """Fit one offset common to several bands, and leave each band's fit at the position to be used.

    problems : list of campari.run_one_object.BlockFit made with movable=True, one per band
    pixel_scale : arcsec per pixel
    registration : per band, the registration error per axis in arcsec of each free-flux epoch, in the order of the
        band's fluxes; None to leave it out of the covariance
    refractions : campari.decam.dcr.Refraction of each problem, all with a prior, to fit their amplitudes too
    mjd : per band, the times of the free-flux epochs, in the same order; only needed for light_curve_days

    Returns a PositionFit. Every problem has adopted its solution at the returned offset.
    """
    step_size = FINITE_DIFFERENCE_PX * pixel_scale
    prior = np.eye(2) / (settings.prior_sigma_px * pixel_scale) ** 2
    start = np.zeros(2)
    if refractions:
        width = [settings.prior_sigma_px * pixel_scale] * 2 + [r.prior_sigma for r in refractions]
        prior = np.diag(np.array(width, float) ** -2)
        start = np.array([0.0, 0.0] + [r.centre for r in refractions])
    evaluations = 0

    def offset_of(k, q):
        q = tuple(float(v) for v in q)
        return (*q[:2], q[2 + k]) if refractions else q

    def evaluate(q, widths=None):
        nonlocal evaluations
        evaluations += 1
        priors = [{}] * len(problems) if widths is None else [{"flux_widths": w} for w in widths]
        solutions = [p.evaluate(offset_of(k, q), step_size, **priors[k]) for k, p in enumerate(problems)]
        chi2 = sum(s.chi2_total for s in solutions)
        return solutions, chi2, chi2 + sum(s.penalty for s in solutions) + (q - start) @ prior @ (q - start)

    solutions, chi2_start, objective = evaluate(start)
    at_start = solutions
    n_epochs = sum(int(np.isfinite(s.flux_sigma).sum()) for s in solutions)

    def result(status, q=None, cov=None, iterations=0, chi2=None):
        used = solutions if status == "converged" else at_start
        for problem, solution in zip(problems, used):
            problem.adopt(solution)
        fitted = None if q is None else tuple(float(v) for v in q[:2])
        extra = full = None
        if cov is not None and registration is not None:
            extra = registration_covariance(solutions, registration)
            if not refractions:
                cov = cov + extra
            else:
                cov = cov.copy()
                cov[:2, :2] += extra
        if refractions:
            amplitudes = q if status == "converged" else start
            full, cov = cov, None if cov is None else cov[:2, :2]
        return PositionFit(status=status, offset=fitted if status == "converged" else (0.0, 0.0), cov=cov,
                           fitted_offset=fitted, total_snr=total_snr(used), n_epochs=n_epochs, iterations=iterations,
                           evaluations=evaluations, chi2_drop=0.0 if chi2 is None else float(chi2_start - chi2),
                           cov_registration=extra, cov_full=full,
                           amplitudes=tuple(float(v) for v in amplitudes[2:]) if refractions else ())

    def descend(q, state, widths, iteration):
        """Gauss-Newton from q, whose evaluation is state, counting on from iteration."""
        solutions, chi2, objective = state
        for iteration in range(iteration + 1, settings.max_iterations + 1):
            fisher, gradient = _sum_terms(solutions)
            step = np.linalg.solve(fisher + prior, gradient - prior @ (q - start))
            length = _length(step) / pixel_scale
            if length < settings.tolerance_px:
                return q, (solutions, chi2, objective), iteration, True
            step *= min(1.0, settings.max_step_px / length)
            # Rounding, and pixels crossing the PSF truncation radius, change the objective by far less than this.
            allowance = 1e-3 + 1e-9 * abs(objective)
            while True:
                trial = evaluate(q + step, widths)
                if trial[2] <= objective + allowance:
                    break
                step = step / 2
                if _length(step) / pixel_scale < settings.tolerance_px:
                    # No descent even for negligible steps: this is the minimum to within the tolerance.
                    return q, (solutions, chi2, objective), iteration, True
            q = q + step
            solutions, chi2, objective = trial
        return q, (solutions, chi2, objective), iteration, False

    if n_epochs < settings.min_epochs:
        return result("few_epochs")
    if not settings.gate_after_fit and total_snr(solutions) < settings.min_total_snr:
        return result("low_snr")

    if not settings.light_curve_days:
        q, (solutions, chi2, _), iteration, converged = descend(start, (solutions, chi2_start, objective), None, 0)
        snr = total_snr(solutions)
        fisher = _sum_terms(solutions)[0] / (1 + n_epochs / max(snr ** 2, 1e-9)) ** 2
    else:
        if mjd is None:
            raise ValueError("light_curve_days needs the times of the epochs")
        q, iteration = start, 0
        for _ in range(2):  # the second time with the light curve measured at the position of the first
            widths = [light_curve_widths(s, np.asarray(t, float), settings.light_curve_days)
                      for s, t in zip(solutions, mjd)]
            q, state, iteration, converged = descend(q, evaluate(q, widths), widths, iteration)
            solutions, chi2, _ = evaluate(q)  # the fluxes to be used have no prior
            if not converged:
                break
        snr = total_snr(solutions)
        weights = np.concatenate([_weights(s, w) for s, w in zip(solutions, widths)])
        z2 = np.concatenate([(s.flux / s.flux_sigma) ** 2 for s in solutions])
        measured, signal = np.sum(weights ** 2 * z2), np.sum(weights * (z2 - 1))
        fisher = _sum_terms(state[0])[0] * (max(signal, 0.0) / max(measured, 1e-9)) ** 2
    cov = np.linalg.inv(fisher + prior)
    if settings.gate_after_fit and snr < settings.min_total_snr:
        return result("low_snr", q, cov, iteration, chi2)
    if not converged:
        return result("not_converged", q, cov, iteration, chi2)
    if np.hypot(*q[:2]) > settings.max_offset_px * pixel_scale:
        return result("out_of_bounds", q, cov, iteration, chi2)
    if refractions:  # the information on the position alone, with the priors of the amplitudes
        amplitude_prior = prior.copy()
        amplitude_prior[:2, :2] = 0
        fisher = np.linalg.inv(np.linalg.pinv(fisher + amplitude_prior, hermitian=True)[:2, :2])
    smallest = np.linalg.eigvalsh(fisher)[0]  # without the prior, which would hide a missing constraint
    if smallest <= (settings.max_sigma_px * pixel_scale) ** -2:
        return result("poorly_constrained", q, cov, iteration, chi2)
    return result("converged", q, cov, iteration, chi2)


def _length(step):
    """Largest displacement that a step brings, at tan(z) = 1 for the amplitudes of refraction."""
    return np.hypot(*step) if len(step) == 2 else max(np.hypot(*step[:2]), np.abs(step[2:]).max())


def _sum_terms(solutions):
    terms = [s.shape_terms()[:2] for s in solutions]
    if len(terms[0][1]) == 2:
        return sum(t[0] for t in terms), sum(t[1] for t in terms)
    fisher, gradient = np.zeros((2 + len(terms),) * 2), np.zeros(2 + len(terms))
    for k, (f, g) in enumerate(terms):  # the position is common to the bands, each amplitude belongs to one
        rows = [0, 1, 2 + k]
        fisher[np.ix_(rows, rows)] += f
        gradient[rows] += g
    return fisher, gradient


def registration_covariance(solutions, scatter):
    """2 x 2 covariance (arcsec^2) of the fitted offset due to registration errors of the exposures.

    solutions : one per band
    scatter : one array per band with the registration error of each free-flux epoch, per axis, in arcsec

    The errors are taken as common to all epochs, so they do not average down. In a field that is observed with small
    dithers a target always falls on the same part of the same CCD, and the residual distortion there repeats. This is
    what 71 calibration stars of DES field S1 show: fitted positions scatter around Gaia's by 4.9 mas per axis
    with 60 to 200 epochs, and by 4.8 mas with more than 400. (Independent errors would give 0.9 and 0.3 mas.) The
    error quoted this way is 3.2 mas for them, so about a third of the scatter has other causes.

    An epoch whose registration is off by e pulls the offset by G^-1 G_i e, where G_i is that epoch's share of the
    information and G their sum. With e = r_i u, and u the same for all epochs with unit variance per axis, the
    covariance is W W^T with W = G^-1 sum_i r_i G_i: the square of the information-weighted mean of r_i.
    """
    total, pulled = np.zeros((2, 2)), np.zeros((2, 2))
    for solution, errors in zip(solutions, scatter):
        for information, error in zip(solution.shape_information()[:, :2, :2], errors):
            total += information
            pulled += error * information
    weighted = np.linalg.solve(total, pulled)
    return weighted @ weighted.T


def flux_covariance_from_position(solution, cov):
    """Covariance that the uncertainty of the position adds to the fluxes of one band, in the band's flux units^2.

    First order: the change of the fluxes with the offset times the covariance of the offset. It is small for a
    symmetric PSF, whose flux is stationary at the best position, and says nothing about the bias of 1 to 2 / S^2.
    """
    rate = solution.shape_terms()[2]
    return rate @ cov @ rate.T
