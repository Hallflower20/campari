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

Uncertainty. A point source on a compact galaxy nucleus looks like a change of the static scene. The fisher matrix
accounts for it: what the grid can absorb is projected out, so the uncertainty grows as the epochs without
transient constrain the scene less. If the marginal uncertainty exceeds max_sigma_px along any direction, the input
position is the better guess and is kept.

Epochs. Each exposure's astrometric registration has an error of its own, which the fit takes for an offset of the
transient. At least min_epochs free-flux epochs are needed to average it down. It is not in the covariance:
for real bright stars that is 0.1 mas, while fitted positions scatter by 5 mas around Gaia's.

Steps. A step is at most max_step_px, about where the PSF stops being linear in the offset, and is halved until the
objective (chi-square plus prior) does not increase.
"""

from dataclasses import dataclass, fields

import numpy as np

FINITE_DIFFERENCE_PX = 0.1  # half-width; wide enough to smooth over pixels crossing the PSF truncation radius


@dataclass(frozen=True)
class PositionSettings:
    """Settings under photometry.campari.decam.position. Lengths are in pixels."""

    prior_sigma_px: float = 1.0
    max_offset_px: float = 2.0
    min_total_snr: float = 15.0
    min_epochs: int = 3
    max_sigma_px: float = 0.3
    max_step_px: float = 0.5
    tolerance_px: float = 0.002
    max_iterations: int = 20

    @classmethod
    def from_config(cls, options):
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.decam.position settings: {sorted(unknown)}")
        return cls(**{name: float(value) if name not in ("min_epochs", "max_iterations") else int(value)
                      for name, value in options.items()})


@dataclass
class PositionFit:
    """Result of fit_position. Offsets are (east, north) in arcsec.

    status : "converged", or why the input position was kept: "few_epochs", "low_snr", "poorly_constrained",
        "out_of_bounds" or "not_converged"
    offset : the offset used for the fluxes; (0, 0) unless converged
    cov : 2 x 2 covariance of the fitted offset in arcsec^2, prior included; None if no fit was attempted
    fitted_offset : the offset the fit arrived at, also if it was then rejected; None if no fit was attempted
    total_snr : S, see the module docstring, at the offset used
    n_epochs : free-flux epochs over all bands
    iterations : Gauss-Newton steps taken
    evaluations : scene solutions computed, over all steps (each covers all bands)
    chi2_drop : decrease of chi-square from the input position to fitted_offset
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

    @property
    def moved(self):
        return self.status == "converged"


def total_snr(solutions):
    """Total S/N of the transient over all epochs, with the contribution of pure noise removed."""
    z = np.concatenate([s.flux / s.flux_sigma for s in solutions])  # 0 for undetermined fluxes, whose sigma is inf
    count = sum(np.isfinite(s.flux_sigma).sum() for s in solutions)
    return float(np.sqrt(max(np.sum(z ** 2) - count, 0.0)))


def fit_position(problems, pixel_scale, settings=PositionSettings()):
    """Fit one offset common to several bands, and leave each band's fit at the position to be used.

    problems : list of campari.run_one_object.BlockFit made with movable=True, one per band
    pixel_scale : arcsec per pixel

    Returns a PositionFit. Every problem has adopted its solution at the returned offset.
    """
    step_size = FINITE_DIFFERENCE_PX * pixel_scale
    prior = np.eye(2) / (settings.prior_sigma_px * pixel_scale) ** 2
    evaluations = 0

    def evaluate(q):
        nonlocal evaluations
        evaluations += 1
        solutions = [p.evaluate(tuple(float(v) for v in q), step_size) for p in problems]
        chi2 = sum(s.chi2_total for s in solutions)
        return solutions, chi2, chi2 + sum(s.penalty for s in solutions) + q @ prior @ q

    start = np.zeros(2)
    solutions, chi2_start, objective = evaluate(start)
    at_start = solutions
    n_epochs = sum(int(np.isfinite(s.flux_sigma).sum()) for s in solutions)

    def result(status, q=None, cov=None, iterations=0, chi2=None):
        used = solutions if status == "converged" else at_start
        for problem, solution in zip(problems, used):
            problem.adopt(solution)
        fitted = None if q is None else tuple(float(v) for v in q)
        return PositionFit(status=status, offset=fitted if status == "converged" else (0.0, 0.0), cov=cov,
                           fitted_offset=fitted, total_snr=total_snr(used), n_epochs=n_epochs, iterations=iterations,
                           evaluations=evaluations, chi2_drop=0.0 if chi2 is None else float(chi2_start - chi2))

    if n_epochs < settings.min_epochs:
        return result("few_epochs")
    if total_snr(solutions) < settings.min_total_snr:
        return result("low_snr")

    q, chi2, converged = start, chi2_start, False
    for iteration in range(1, settings.max_iterations + 1):
        fisher, gradient = _sum_terms(solutions)
        step = np.linalg.solve(fisher + prior, gradient - prior @ q)
        length = np.hypot(*step) / pixel_scale
        if length < settings.tolerance_px:
            converged = True
            break
        step *= min(1.0, settings.max_step_px / length)
        # Rounding, and pixels crossing the PSF truncation radius, change the objective by far less than this.
        allowance = 1e-3 + 1e-9 * abs(objective)
        while True:
            trial = evaluate(q + step)
            if trial[2] <= objective + allowance:
                break
            step = step / 2
            if np.hypot(*step) / pixel_scale < settings.tolerance_px:
                trial = None
                break
        if trial is None:  # no descent even for negligible steps: this is the minimum to within the tolerance
            converged = True
            break
        q = q + step
        solutions, chi2, objective = trial

    snr = total_snr(solutions)
    fisher = _sum_terms(solutions)[0] / (1 + n_epochs / max(snr ** 2, 1e-9)) ** 2
    cov = np.linalg.inv(fisher + prior)
    if not converged:
        return result("not_converged", q, cov, iteration, chi2)
    if np.hypot(*q) > settings.max_offset_px * pixel_scale:
        return result("out_of_bounds", q, cov, iteration, chi2)
    smallest = np.linalg.eigvalsh(fisher)[0]  # without the prior, which would hide a missing constraint
    if smallest <= (settings.max_sigma_px * pixel_scale) ** -2:
        return result("poorly_constrained", q, cov, iteration, chi2)
    return result("converged", q, cov, iteration, chi2)


def _sum_terms(solutions):
    terms = [s.shape_terms()[:2] for s in solutions]
    return sum(t[0] for t in terms), sum(t[1] for t in terms)


def flux_covariance_from_position(solution, cov):
    """Covariance that the uncertainty of the position adds to the fluxes of one band, in the band's flux units^2.

    First order: the change of the fluxes with the offset times the covariance of the offset. It is small for a
    symmetric PSF, whose flux is stationary at the best position, and says nothing about the bias of 1 to 2 / S^2.
    """
    rate = solution.shape_terms()[2]
    return rate @ cov @ rate.T
