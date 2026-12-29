"""Fit one DECam stamp bundle with campari, without a database.

    table, cov = fit_bundle("SN.h5", band="r", mjd_start=56900, mjd_end=57100)

Only epochs with mjd_start <= MJD <= mjd_end get a supernova flux, or those in the union of `intervals` if given. The
others constrain the static scene.

Errors on the FLUXCAL scale (zeropoint 27.5), each in its own column:

FLUXERR_FIT   from the fit, whose pixel weights hold sky noise only
FLUXERR_SRC   photon noise of the supernova
FLUXERR_HOST  photon noise of the fitted host (Brout et al. 2019, arXiv:1811.02378, Sec. 3.4)
FLUXERR_ZP    flux * zeropoint error. Common to every flux of an exposure, so NOT part of FLUXCALERR.
FLUXERR_POS   from the uncertainty of the fitted position; only present if the position was fitted
FLUXCALERR    quadrature sum of FIT, SRC, HOST and POS

FLUX_FLAG is the block solver's flag for fluxes the data do not determine (0 is good, see campari.solver), and -1
with the dense solver, which does not check. A flagged flux can have an infinite error.

With rejection on (photometry.campari.decam.reject, see campari.decam.reject) there are three more columns: USED,
False for epochs rejected as a whole; REJECT, the bits saying why; and N_BAD, the rejected pixels of a used epoch.
Rejected epochs keep the flux, FLUXERR_FIT, CHI2 and NPIX of the last fit they took part in, for inspection only: their
FLUXCALERR is NaN. Always select on USED.

The error model (photometry.campari.decam.error_model, see campari.decam.errors) adds FLUXERR_REG, FLUXERR_SCALE,
FLUXERR_SCENE and optionally FLUXERR_FLOOR to FLUXCALERR, and keeps the value without them in FLUXCALERR_RAW.

With differential chromatic refraction on (campari.decam.dcr) there is a column DCR_PX, the displacement of the source
towards the zenith in pixels, and RA and DEC are the position without it.

Both photon-noise terms are the noise that a PSF fit with uniform weights picks up from a per-pixel variance v:
sum(PSF^2 v) / sum(PSF^2)^2. For the host this is exactly the Brout et al. expression. For the source it is
flux * sum(PSF^3) / sum(PSF^2)^2, about 4/3 of the bare photon count for a Gaussian PSF; the paper does not
write out its source term.

These terms cover the photon noise of the epoch itself, not the host photon noise that enters the static scene
through the other epochs. On simulations the pull width of FLUXCALERR is 1.0 to 1.1 for host photon variances of
0.3 to 5 times the sky variance, and 1.3 at 50 times.
"""

import contextlib
import json
import os
import pathlib
import sys
import tempfile
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from decam_cosmology.calibration.psf import DEFAULT_PHOT_STAMP, LANCZOS_A, parse_stamp_mode
from snappl.config import Config
from snappl.logger import SNLogger

from campari.decam import bundle
from campari.decam import dcr as refraction
from campari.decam import errors
from campari.decam import position as positions
from campari.decam import reject as rejects
from campari.decam.bundle import read_stampset
from campari.decam.image import DEFAULT_IGNORED_DQ_CODES, DECamStampImage, bad_pixel_mask
from campari.decam.psf import PSFExGridPSF, PSFHandle
from campari.decam.windows import in_intervals

DEFAULT_CONFIG = pathlib.Path(__file__).parent / "decam_config.yaml"
FLUXCAL_ZP = 27.5
COMMON_ZP = 31.4  # campari.data_construction.construct_images scales all images to this


class StageTimer(dict):
    """Seconds spent per stage: `with timer("build"): ...` adds to timer["build"]."""

    @contextlib.contextmanager
    def __call__(self, stage):
        start = time.perf_counter()
        try:
            yield
        finally:
            self[stage] = self.get(stage, 0.0) + time.perf_counter() - start


@dataclass
class BundleFit:
    """Result of fit_stampset.

    table : one row per fitted epoch in MJD order; flux columns are NaN where IN_WINDOW is False
    flux_cov : covariance of FLUXCAL for the IN_WINDOW rows in table order (fit error only), or None if the
        solver does not provide it
    dropped : one row per epoch left out of the fit, with the reason
    model : campari's lightcurve model object
    position : campari.decam.position.PositionFit, or None if the position was not to be fitted
    flux_cov_position : the part of flux_cov that comes from the uncertainty of the fitted position, or None. It is
        included in flux_cov. flux_cov - flux_cov_position is the covariance at a fixed position.
    rejection : campari.decam.reject.Rejection, or None if rejection was off. Fluxes of rejected epochs have infinite
        variance and no covariance with others in flux_cov.
    flux_cov_total : covariance with all errors, whose diagonal is FLUXCALERR^2; None unless the error model
        (campari.decam.errors) is on
    """

    table: pd.DataFrame
    flux_cov: np.ndarray | None
    dropped: pd.DataFrame
    model: object = field(repr=False, default=None)
    position: positions.PositionFit | None = None
    flux_cov_position: np.ndarray | None = None
    rejection: rejects.Rejection | None = None
    flux_cov_total: np.ndarray | None = None


@contextlib.contextmanager
def campari_config(config=None, overrides=None):
    """Make a config the snappl default inside the block.

    config is a yaml path (default: decam_config.yaml). overrides maps dotted field names to values, e.g.
    {"photometry.campari.grid_options.spacing": 2}.
    """
    cfg = Config.get(clone=Config.get(config or DEFAULT_CONFIG))
    for name, value in (overrides or {}).items():
        cfg.set_value(name, value)
    previous = Config._default  # snappl has no public getter for this
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg.value(), f)
    try:
        yield Config.get(f.name, setdefault=True, reread=True)
    finally:
        Config._default = previous
        Config._configs.pop(str(pathlib.Path(f.name).resolve()), None)
        os.unlink(f.name)


def preload(config=None):
    """Import everything a fit needs. Before worker processes are forked, so that they do not each do it."""
    with campari_config(config):
        _load_run_one_object()


def _load_run_one_object():
    """Import campari's fit function. Must be called inside campari_config: campari.plotting reads the default
    config when it is first imported."""
    first_import = "campari.run_one_object" not in sys.modules
    from campari.run_one_object import run_one_object
    if first_import:
        # The import switches the logger to DEBUG, which prints several lines per epoch.
        SNLogger.set_level("WARNING")
    return run_one_object


_warned_no_calibration_rule = False


def _pixel_rule(attrs, options, name):
    """PSF stamp mode and ignored DQ codes for a fit, checked against how the bundle's zeropoints were measured.

    A zeropoint only holds for the PSF rendering, fit radius and mask rule it was measured with, so a bundle that
    records them (attributes stamp_mode, r_fit, ignored_dq_codes) decides, and a different weight cutoff is an error.
    Bundles that record none of them use the config, with one warning per process.
    """
    global _warned_no_calibration_rule
    keys = ("stamp_mode", "r_fit", "ignored_dq_codes")
    present = [key for key in keys if key in attrs]
    if not present:
        if not _warned_no_calibration_rule:
            SNLogger.warning(f"{name}: the bundle does not record how its zeropoints were measured. Using the stamp "
                             "mode, DQ rule and cutoff of the config unchecked. Not repeated for other bundles.")
            _warned_no_calibration_rule = True
        decam = options.get("decam") or {}
        ignored = decam.get("ignored_dq_codes")
        return decam.get("stamp_mode") or DEFAULT_PHOT_STAMP, DEFAULT_IGNORED_DQ_CODES if ignored is None else ignored

    if len(present) != len(keys):
        raise ValueError(f"{name}: the bundle records {present} but not {sorted(set(keys) - set(present))}")
    cutoff, r_fit = options["grid_options"]["cutoff"], float(attrs["r_fit"])
    if cutoff is None or not np.isclose(float(cutoff), r_fit, rtol=0, atol=1e-6):
        raise ValueError(f"{name}: grid_options.cutoff is {cutoff} px, but the bundle's zeropoints were measured "
                         f"within {r_fit} px")
    ignored = attrs["ignored_dq_codes"]
    ignored = json.loads(ignored) if isinstance(ignored, str) else ignored
    return str(attrs["stamp_mode"]), tuple(int(code) for code in np.atleast_1d(ignored))


def drop_reasons(epochs, allowed_status=0):
    """Why each epoch cannot be fitted; an empty string for usable epochs."""
    allowed_status = int(allowed_status)
    reason = np.full(len(epochs), "", dtype=object)
    reason[~(np.isfinite(epochs["sky_sigma"]) & (epochs["sky_sigma"] > 0))] = "bad sky_sigma"
    reason[~np.isfinite(epochs["zp"])] = "no zeropoint"
    disallowed = (epochs["status"].astype(int) & ~allowed_status) != 0
    for k in np.flatnonzero(disallowed & (reason == "")):
        reason[k] = f"status {epochs['status'][k]}"
    return reason


def stamp_drop_reasons(stampset, intervals=None, decam_opt=None, cutoff=13.0, is_star=False):
    """Per-epoch drop reasons with optional relaxed status masks and unmasked PSF coverage guard.

    When ``allowed_status == 0`` (the default), identical to ``drop_reasons(stampset.epochs)``.
    """
    decam_opt = dict(decam_opt or {})
    allowed_status = int(decam_opt.get("allowed_status", 0) or 0)
    epochs = stampset.epochs
    if allowed_status == 0:
        return drop_reasons(epochs)

    anchor_allowed = int(decam_opt.get("anchor_allowed_status", allowed_status))
    min_cov = float(decam_opt.get("min_stamp_psf_coverage", 0.08))
    ignored = decam_opt.get("ignored_dq_codes")
    if ignored is None:
        raw_ign = stampset.attrs.get("ignored_dq_codes")
        if raw_ign is not None:
            ignored = json.loads(raw_ign) if isinstance(raw_ign, str) else raw_ign
        else:
            ignored = DEFAULT_IGNORED_DQ_CODES
    ignored = tuple(int(c) for c in np.atleast_1d(ignored))

    reason = np.full(len(epochs), "", dtype=object)
    reason[~(np.isfinite(epochs["sky_sigma"]) & (epochs["sky_sigma"] > 0))] = "bad sky_sigma"
    reason[~np.isfinite(epochs["zp"])] = "no zeropoint"

    in_win = in_intervals(epochs["mjd"], intervals) if intervals is not None else np.ones(len(epochs), dtype=bool)
    status = epochs["status"].astype(int)

    # First verify unmasked PSF coverage on any stamp with status != 0 that could be admitted by allowed_status.
    if len(epochs) and min_cov > 0:
        size = stampset.stamp_size
        yy, xx = np.mgrid[:size, :size]
        cand = np.flatnonzero((reason == "") & (status != 0) & ((status & ~allowed_status) == 0))
        for k in cand:
            xc = float(epochs["xc"][k]) - float(epochs["x0"][k])
            yc = float(epochs["yc"][k]) - float(epochs["y0"][k])
            rr = np.hypot(xx - xc, yy - yc)
            in_r = rr <= float(cutoff)
            if not in_r.any():
                reason[k] = "off stamp cutout"
                continue
            good = (~bad_pixel_mask(stampset.image[k], stampset.mask[k], ignored)) & in_r
            if int(good.sum()) < 8:
                reason[k] = "too few unmasked pixels"
                continue
            sig = max(float(epochs["fwhm_px"][k]) if np.isfinite(epochs["fwhm_px"][k]) else 4.5, 1.5) / 2.3548
            psf_g = np.exp(-0.5 * (rr / sig) ** 2)
            tot_w = float(psf_g[in_r].sum())
            cov_w = float(psf_g[good].sum()) / tot_w if tot_w > 0 else 0.0
            if cov_w < min_cov:
                reason[k] = f"psf coverage {cov_w:.2f} < {min_cov:.2f}"

    # Apply anchor_allowed_status outside the window and allowed_status inside; if a non-star band would have
    # 0 anchors under anchor_allowed_status, promote out-of-window epochs to allowed_status so it can still anchor.
    mask_allow = np.where(in_win, allowed_status, anchor_allowed)
    usable_anc = (reason == "") & (~in_win) & ((status & ~anchor_allowed) == 0)
    if not is_star and intervals is not None and not usable_anc.any():
        mask_allow = np.full(len(epochs), allowed_status, dtype=int)
    disallowed = (status & ~mask_allow) != 0
    for k in np.flatnonzero(disallowed & (reason == "")):
        reason[k] = f"status {status[k]}"
    return reason


def _crop_psf(handle):
    """The PSF model without the outer grid cells that cannot affect a truncated stamp.

    The "trunc<k>" modes set the stamp to zero beyond k * FWHM, and the kernel reaches LANCZOS_A grid steps. The
    rendered stamps are the same to rounding, and rendering time falls steeply with the grid size (staging stores
    65 x 65).
    """
    factor = parse_stamp_mode(handle.mode)
    if factor is None:  # "clip" uses the whole grid
        return handle
    centre = handle.psf_grid.shape[0] // 2
    reach = int(np.ceil(factor * handle.psf_fwhm / handle.psf_samp)) + LANCZOS_A + 1
    if reach >= centre:
        return handle
    inner = slice(centre - reach, centre + reach + 1)
    return PSFHandle(handle.psf_grid[inner, inner], handle.psf_samp, handle.psf_fwhm, mode=handle.mode)


_warned_spacings = set()


def _warn_whole_spacing(spacing):
    """Warn, once per value, about a grid spacing within 0.02 px of a whole number."""
    if abs(spacing - round(spacing)) < 0.02 and spacing not in _warned_spacings:
        SNLogger.warning(f"grid_options.spacing is {spacing} px. Near whole numbers all grid points share one "
                         "sub-pixel phase in an image, and PSF interpolation errors add up. Use e.g. 1.5 or 0.75.")
        _warned_spacings.add(spacing)


def fit_stampset(stampset, band, mjd_start=None, mjd_end=None, ra=None, dec=None, config=None, overrides=None,
                 object_type="SN", nprocs=1, intervals=None, fit_position=False, dcr=None):
    """Fit one band of a StampSet. See fit_bundle for the parameters. Returns a BundleFit."""
    fits = fit_bands(stampset, [band], mjd_start, mjd_end, ra=ra, dec=dec, config=config, overrides=overrides,
                     object_type=object_type, nprocs=nprocs, intervals=intervals, fit_position=fit_position, dcr=dcr)
    if isinstance(fits[band], Exception):
        raise fits[band]
    return fits[band]


def fit_bands(stampset, bands, mjd_start=None, mjd_end=None, ra=None, dec=None, config=None, overrides=None,
              object_type="SN", nprocs=1, intervals=None, fit_position=False, timer=None, dcr=None):
    """Fit several bands of a StampSet.

    With fit_position=True all bands share one fitted position. Otherwise they have nothing in common, and are
    fitted at the input position. See fit_bundle for the other parameters.

    Returns a dict band -> BundleFit, or the exception for a band that could not be fitted. The position is then fitted
    to the remaining bands.

    timer : StageTimer that is given the seconds spent on "images", "build" (cutouts, weights, PSF models and, for a
        plain fit, the solution), "position", "reject", "models" (model images) and "table" (table and error model)
    dcr : campari.decam.dcr.DCRSettings; None for no refraction
    """
    dcr = dcr if dcr is not None and dcr.enabled else None
    if dcr is not None and dcr.mode == "fit" and not fit_position:
        raise ValueError("The amplitude of the refraction can only be fitted together with the position")
    timer = StageTimer() if timer is None else timer
    ra = float(stampset.attrs["ra"] if ra is None else ra)
    dec = float(stampset.attrs["dec"] if dec is None else dec)
    if intervals is None:
        if mjd_start is None or mjd_end is None:
            raise ValueError("Give mjd_start and mjd_end, or intervals")
        intervals = [(mjd_start, mjd_end)]
    elif mjd_start is not None or mjd_end is not None:
        raise ValueError("Give either mjd_start and mjd_end or intervals, not both")
    intervals = [(float(start), float(end)) for start, end in intervals]

    fits = {}
    with campari_config(config, overrides) as cfg:
        opt = cfg.value("photometry.campari")
        rejecting = rejects.RejectSettings.from_config((opt.get("decam") or {}).get("reject"))
        prepared = {}
        try:
            for band in bands:
                try:
                    with timer("images"):
                        sub, dropped, arguments = _fit_arguments(stampset, band, intervals, ra, dec, opt, object_type,
                                                                 nprocs)
                        run = _load_run_one_object()
                    if fit_position or rejecting.enabled or dcr is not None:
                        with timer("build"):
                            prepared[band] = (sub, dropped, *run(**arguments, prepare_only=True,
                                                                 reweightable=rejecting.enabled))
                    else:
                        with timer("build"):
                            model = run(**arguments)
                        with timer("table"):
                            fits[band] = _bundle_fit(sub, dropped, model, opt)
                except Exception as e:
                    fits[band] = e
            if prepared:
                refractions = [_refraction(band, p[2], p[0], float(opt["pixel_scale"]), ra, dec, dcr)
                               for band, p in prepared.items()] if dcr is not None else None
                position, rejections = _settle([p[2] for p in prepared.values()], [p[0] for p in prepared.values()], opt,
                                               fit_position, rejecting, timer, refractions)
                for k, ((band, (sub, dropped, problem, finish)), rejection) in enumerate(zip(prepared.items(),
                                                                                             rejections)):
                    extra = None
                    if position is not None and position.moved:
                        extra = positions.flux_covariance_from_position(problem.solution, position.cov_of_band(k))
                    with timer("models"):
                        model = finish()
                    with timer("table"):
                        fits[band] = _bundle_fit(sub, dropped, model, opt, position, extra, rejection,
                                                 problem.initial_weights)
                        if refractions is not None:
                            _add_displacement(fits[band].table, problem, refractions[k], float(opt["pixel_scale"]))
        finally:
            for p in prepared.values():
                if getattr(p[2], "_gpu", False) or getattr(p[2], "_gpu_solver_only", False):
                    p[2]._release_gpu()
    return {band: fits[band] for band in bands}


def _refraction(band, problem, epochs, pixel_scale, ra, dec, settings):
    """Give one band's BlockFit the refraction asked for."""
    rows = _image_epochs(problem, epochs)
    vectors = refraction.zenith_vectors(ra, dec, rows["mjd"], rows["exptime"])
    sigma = settings.prior_sigma_px[band] * pixel_scale if settings.mode == "fit" else None
    return refraction.Refraction(problem, vectors, settings.amplitude(band) * pixel_scale, sigma,
                                 settings.validation(band) * pixel_scale)


def _add_displacement(table, problem, refracted, pixel_scale):
    """Column DCR_PX: displacement towards the zenith in pixels, NaN for the epochs without a flux."""
    length = np.hypot(*refracted.vectors.T) * refracted.amplitude / pixel_scale
    index = {(int(im.observation_id), int(im.sca)): k for k, im in enumerate(problem.images)}
    rows = [index[key] for key in zip(table["EXPNUM"], table["CCDNUM"])]
    table["DCR_PX"] = np.where(table["IN_WINDOW"], length[rows], np.nan)


def _settle(problems, epochs, opt, fit_position, rejecting, timer, refractions=None):
    """Position and rejections of the bands of one target. Leaves every problem with its final solution.

    With both on, they alternate: a wrong position leaves residuals that look like artefacts, and artefacts pull the
    position. The position comes first, because the prior and its step limit keep it from going far.

    Returns (PositionFit or None, one Rejection or None per band).
    """
    pixel_scale = float(opt["pixel_scale"])
    settings = positions.PositionSettings.from_config((opt.get("decam") or {}).get("position"))
    rows = [_image_epochs(problem, sub) for problem, sub in zip(problems, epochs)]
    # Registration error per axis. astrms is the two-dimensional rms, in pixels, of the residual shifts in the cells of
    # a CCD, corrected for the noise of the star positions.
    registration = [np.nan_to_num(e["astrms"].astype(float)[p.num_dark:]) * pixel_scale / np.sqrt(2)
                    for p, e in zip(problems, rows)]

    times = [e["mjd"].astype(float)[p.num_dark:] for p, e in zip(problems, rows)]

    def locate():
        with timer("position"):
            if not fit_position:
                return None
            free = refractions if refractions is not None and refractions[0].free else None
            return positions.fit_position(problems, pixel_scale, settings, registration, free, times)

    if not rejecting.enabled:
        if not fit_position:  # only with refraction: a plain fit does not come here
            for problem in problems:
                problem.adopt(problem.evaluate((0.0, 0.0), positions.FINITE_DIFFERENCE_PX * pixel_scale))
        return locate(), [None] * len(problems)

    position = locate()
    rejectors = []
    for problem, e in zip(problems, rows):
        common = np.array([im.get_zeropoint() for im in problem.images])
        photon_scale = 10 ** (0.4 * (COMMON_ZP - common)) / e["gain"].astype(float)
        moved = position is not None and position.moved
        rejectors.append(rejects.Rejector(problem, photon_scale, e["fwhm_px"].astype(float), pixel_scale, rejecting,
                                          0.0 if moved else rejecting.position_error_px))
    for _ in range(3):
        offset = position.offset if position is not None else (0.0, 0.0)
        with timer("reject"):
            changed = [r.run(offset) for r in rejectors]
        if not fit_position or not any(changed):
            break
        position = locate()
    results = [r.result() for r in rejectors]
    if fit_position:
        position = locate()  # with the final weights
    else:
        for problem in problems:
            problem.adopt(problem.evaluate((0.0, 0.0), positions.FINITE_DIFFERENCE_PX * pixel_scale))
    return position, results


def _image_epochs(problem, sub):
    """Rows of the epoch table for the images of a BlockFit, in its order."""
    index = {(str(e["expnum"]), int(e["ccdnum"])): k for k, e in enumerate(sub.epochs)}
    return sub.epochs[[index[im.observation_id, im.sca] for im in problem.images]]


def _fit_arguments(stampset, band, intervals, ra, dec, opt, object_type, nprocs):
    """(epochs to fit, table of dropped epochs, arguments of run_one_object) for one band."""
    name = str(stampset.attrs.get("name", "unnamed"))
    sub = stampset.band(band)
    decam_opt = opt.get("decam") or {}
    reason = stamp_drop_reasons(sub, intervals=intervals, decam_opt=decam_opt,
                                cutoff=float(opt["grid_options"]["cutoff"]), is_star=(object_type == "star"))
    usable = reason == ""
    bad = sub.epochs[~usable]
    dropped = pd.DataFrame({"EXPNUM": bad["expnum"].astype(int), "CCDNUM": bad["ccdnum"].astype(int),
                            "MJD": bad["mjd"].astype(float), "REASON": reason[~usable].astype(str)})
    sub = sub.select(usable)
    if len(sub) == 0:
        raise ValueError(f"{name}: no usable {band}-band epochs ({len(dropped)} dropped)")
    in_window = in_intervals(sub.epochs["mjd"], intervals)

    grid = opt["grid_options"]
    size = int(opt["cutout_size"])
    if sub.stamp_size < size:
        raise ValueError(f"{name}: stamps are {sub.stamp_size} px, smaller than cutout_size {size}")
    if grid["type"] != "none" and np.all(in_window):
        raise ValueError(f"{name}: no {band}-band epochs outside the supernova window, so the host and the "
                         "supernova are degenerate")

    if grid["type"] == "regular":
        _warn_whole_spacing(float(grid["spacing"]))
    stamp_mode, ignored = _pixel_rule(stampset.attrs, opt, name)
    images = [DECamStampImage.from_stampset(sub, k, stamp_mode=stamp_mode, ignored_dq_codes=ignored)
              for k in range(len(sub))]
    for image in images:
        image.psf_handle = _crop_psf(image.psf_handle)
    diaobj = SimpleNamespace(name=name, ra=ra, dec=dec, mjd_start=intervals[0][0], mjd_end=intervals[-1][1],
                             mjd_intervals=intervals)
    gaussian_var = grid["gaussian_var"]
    arguments = dict(
        diaobj=diaobj, object_type=object_type, image_list=images, size=size, band=band, fetch_SED=False,
        sedlist=[None] * int(in_window.sum()),
        subtract_background_method=opt["subtract_background_method"],
        make_initial_guess=opt["make_initial_guess"], initial_flux_guess=opt["initial_flux_guess"],
        weighting=opt["weighting"], method=opt["method"], grid_type=grid["type"], pixel=opt["pixel"],
        spacing=grid["spacing"], percentiles=grid["percentiles"], subsize=grid["subsize"],
        gaussian_var=gaussian_var if gaussian_var is not None and gaussian_var > 0 else None,
        cutoff=grid["cutoff"], error_floor=grid["error_floor"], nprocs=nprocs)
    return sub, dropped, arguments


def _bundle_fit(sub, dropped, model, opt, position=None, position_cov=None, rejection=None, initial_weights=None):
    """BundleFit from campari's model. position_cov is what the fitted position adds to the covariance of its fluxes."""
    if position is not None and position_cov is None:
        position_cov = np.zeros((0 if model.flux is None else len(model.flux),) * 2)
    decam_opt = opt.get("decam") or {}
    error_model = errors.ErrorModel.from_config(decam_opt.get("error_model"))
    rej_settings = rejects.RejectSettings.from_config(decam_opt.get("reject"))
    allowed_status = int(decam_opt.get("allowed_status", 0) or 0)
    table, cov, extra = _build_table(sub, model, int(opt["cutout_size"]),
                                     background_fitted=opt["subtract_background_method"] == "fit",
                                     position_cov=position_cov, rejection=rejection, initial_weights=initial_weights,
                                     host_columns=error_model.enabled,
                                     salvage_window=rej_settings.salvage_window,
                                     model_error=rej_settings.model_error,
                                     track_status=allowed_status != 0)
    total = None
    if error_model.enabled:
        if cov is None:
            raise ValueError("The error model needs the flux covariance, i.e. photometry.campari.solver: block")
        table, total = errors.add_model_errors(table, cov, error_model, extra)
    return BundleFit(table=table, flux_cov=cov, dropped=dropped, model=model, position=position,
                     flux_cov_position=extra, rejection=rejection, flux_cov_total=total)


def _build_table(sub, model, size, background_fitted, position_cov=None, rejection=None, initial_weights=None,
                 host_columns=False, salvage_window=False, model_error=rejects.MODEL_ERROR, track_status=False):
    """(per-epoch table, SN-flux covariance, its part from the position fit), all on the FLUXCAL scale.

    position_cov : covariance added by the uncertainty of the fitted position, in the model's units; None if the
        position was not to be fitted
    host_columns : add what the error model needs, for all epochs: see campari.decam.errors.add_model_errors
    """
    epochs = {(str(e["expnum"]), int(e["ccdnum"])): e for e in sub.epochs}
    cutouts = model.cutout_image_list
    n_total, n_det = len(cutouts), 0 if model.flux is None else len(model.flux)
    n_grid = len(model.ra_grid)
    shape = (n_total, size, size)
    images = np.reshape(model.images, shape)
    models = np.reshape(model.model_images, shape)
    static = np.reshape(model.galaxy_only_model_images, shape)
    used = np.reshape(model.wgt_matrix, shape) > 0
    # Parameters are ordered: static grid, one background per image (if fitted), supernova fluxes.
    if background_fitted:
        sky = np.asarray(model.best_fit_model_values)[n_grid:n_grid + n_total]
    else:
        sky = np.zeros(n_total)
    # Only the block solver flags fluxes that the data do not determine (see campari.solver).
    flags = (getattr(model, "solver_diagnostics", None) or {}).get("flux_flag")
    to_fluxcal = 10 ** (-0.4 * (model.common_zpt - FLUXCAL_ZP))

    rows = []
    salvaged_fit_var = {}
    for i, im in enumerate(cutouts):
        e = epochs[(im.observation_id, im.sca)]
        adu_to_common = 10 ** (0.4 * (model.common_zpt - float(e["zp"])))
        good = used[i]
        last = None if rejection is None else rejection.last.get(i)
        if last is not None:  # rejected: all weights are 0 now, so go back to the pixels of its last fit
            good = initial_weights[i].reshape(size, size) > 0
        row = {
            "SNID": model.diaobj.name, "RA": model.diaobj.ra, "DEC": model.diaobj.dec, "MJD": float(e["mjd"]),
            "NIGHT": int(e["night"]), "EXPNUM": int(e["expnum"]), "CCDNUM": int(e["ccdnum"]),
            "DETPOS": e["detpos"].decode(), "band": e["band"].decode(), "IN_WINDOW": i >= n_total - n_det,
            "ZP": float(e["zp"]), "EZP": float(e["zp_err"]), "FWHM": float(e["fwhm_px"]),
            "AIRMASS": float(e["airmass"]), "I10_OBS": float(e["i10obs"]), "I10_STD": float(e["i10std"]),
            "SKY_FIT": sky[i] / adu_to_common,  # native ADU per pixel, on top of the sky removed at staging
            "CHI2": float(np.sum(((images[i] - models[i]) / im.noise)[good] ** 2)), "NPIX": int(good.sum()),
        }
        if track_status:
            st_i = int(e["status"])
            poor_ast = (st_i & bundle.STATUS_AST_POOR) != 0 and np.isfinite(e["astrms"])
            astrms_px = float(e["astrms"]) if poor_ast else 0.0
            fwhm_eff = max(float(e["fwhm_px"]) if np.isfinite(e["fwhm_px"]) else 4.5, 1.5)
            row["STATUS"] = st_i
            row["AST_POOR_PX"] = astrms_px / np.sqrt(2.0) if poor_ast else 0.0
            row["AST_POOR_LOSS"] = (astrms_px ** 2) / (4.0 * (fwhm_eff / 2.3548) ** 2) if poor_ast else 0.0
        if rejection is not None:
            row |= {"USED": last is None, "REJECT": int(rejection.flags[i]), "N_BAD": int(rejection.n_bad[i])}
        if last is not None:
            row |= {"CHI2": last["chi2"], "NPIX": last["npix"]}
        # Unit-flux PSF of the target, on the pixels used in the fit.
        xt, yt = im.get_wcs().world_to_pixel(model.diaobj.ra, model.diaobj.dec)
        psf = PSFExGridPSF(stamp_size=size, image=im, _called_from_get_psf_object=True)
        stamp = psf.get_stamp(x=xt, y=yt, x0=size // 2, y0=size // 2)

        salvaged = None
        if last is not None and row["IN_WINDOW"] and salvage_window and initial_weights is not None:
            w0 = initial_weights[i].reshape(size, size)
            good_base = w0 > 0
            bad_pix = (rejection.masks[i].reshape(size, size)
                       if (rejection.masks and i < len(rejection.masks)) else np.zeros_like(good_base))
            good_try = good_base & (~bad_pix)
            if int(good_try.sum()) >= 8 and float(stamp[good_try].sum()) >= 0.08:
                good_s, n_bad_s = good_try, int((good_base & bad_pix).sum())
            else:
                good_s, n_bad_s = good_base, 0
            if int(good_s.sum()) >= 8 and float(stamp[good_s].sum()) >= 0.08:
                psf_s = stamp[good_s]
                w_s = w0[good_s]
                p_bar = float(np.sum(w_s * psf_s) / np.sum(w_s)) if background_fitted else 0.0
                dp = psf_s - p_bar
                s2 = float(np.sum(w_s * dp ** 2))
                if s2 > 0:
                    host_common = static[i] - sky[i]
                    res_h = (images[i] - host_common)[good_s]
                    d_bar = float(np.sum(w_s * res_h) / np.sum(w_s)) if background_fitted else 0.0
                    f_com = float(np.sum(w_s * dp * (res_h - d_bar)) / s2)
                    b_com = (d_bar - f_com * p_bar) if background_fitted else 0.0
                    fit_resid = res_h - f_com * psf_s - b_com
                    # Effective residual variance (sky + photon + PSF model error) so bright peaks are not over-penalized
                    photon_scale_i = (10 ** (0.4 * (model.common_zpt - float(e["zp"])))) / float(e["gain"])
                    host_pos = np.maximum(host_common[good_s], 0.0)
                    src_pos = np.maximum(f_com * psf_s, 0.0)
                    var_eff = (1.0 / w_s) + photon_scale_i * (src_pos + host_pos) + (model_error * src_pos) ** 2 + (model_error * host_pos) ** 2
                    dof_s = max(int(good_s.sum()) - (2 if background_fitted else 1), 1)
                    chi2_eff = float(np.sum((fit_resid ** 2) / np.maximum(var_eff, 1e-30)) / dof_s)
                    inflate = max(1.0, np.sqrt(chi2_eff))
                    sig_com = inflate / np.sqrt(s2)
                    good = good_s
                    salvaged = (f_com, sig_com, b_com, float(np.sum(w_s * fit_resid ** 2)), int(good_s.sum()), n_bad_s)
                    row |= {"USED": True, "N_BAD": n_bad_s, "SKY_FIT": b_com / adu_to_common,
                            "CHI2": salvaged[3], "NPIX": salvaged[4]}
        if salvage_window and rejection is not None:
            row["SALVAGED"] = salvaged is not None

        psf = stamp[good]
        psf2 = np.sum(psf ** 2)
        row["PSF_FRAC"] = float(psf.sum())  # fraction of the PSF flux on usable pixels

        if host_columns:
            host_image = (static[i] - sky[i]) * to_fluxcal
            light = errors.host_projections(host_image, stamp, good, float(e["psf_fwhm"]))
            contrast = np.sum((psf - (psf.mean() if background_fitted else 0.0)) ** 2) if good.any() else 0.0
            left = (images[i] - models[i])[good] * to_fluxcal
            photons = max(np.sum(host_image[good] * psf ** 2), 0.0) * to_fluxcal * adu_to_common / float(e["gain"])
            with np.errstate(divide="ignore", invalid="ignore"):
                row |= {"PSF_SKYERR": np.median(im.noise[good]) * to_fluxcal / np.sqrt(contrast) if good.any()
                        else np.nan, "HOST_FLUX": light["host"],
                        "HOST_GRAD": np.hypot(light["grad_x"], light["grad_y"]),
                        "HOST_PHOTERR": np.sqrt(photons) / psf2,
                        "DARK_FLUX": np.nan if row["IN_WINDOW"] else
                        np.sum((psf - (psf.mean() if background_fitted else 0.0)) * left) / contrast}

        flux = fit_err = src_err = host_err = np.nan
        row["FLUX_FLAG"] = 0
        if row["IN_WINDOW"]:
            j = i - (n_total - n_det)
            if salvaged is not None:
                flux, fit_err = salvaged[0] * to_fluxcal, salvaged[1] * to_fluxcal
                row["FLUX_FLAG"] = 0
                salvaged_fit_var[j] = fit_err ** 2
            else:
                flux, fit_err = (model.flux[j], model.sigma_flux[j]) if last is None else (last["flux"], last["sigma"])
                flux, fit_err = flux * to_fluxcal, fit_err * to_fluxcal
                row["FLUX_FLAG"] = -1 if flags is None else int(flags[j])
            if psf2 > 0:
                # Propagate the photon noise in electrons, then convert to FLUXCAL.
                to_electrons = float(e["gain"]) / adu_to_common
                host = (static[i] - sky[i])[good] * to_electrons
                src_var = max(flux / to_fluxcal * to_electrons, 0.0) * np.sum(psf ** 3) / psf2 ** 2
                host_var = max(np.sum(host * psf ** 2), 0.0) / psf2 ** 2
                src_err = np.sqrt(src_var) / to_electrons * to_fluxcal
                host_err = np.sqrt(host_var) / to_electrons * to_fluxcal
        pos_err = 0.0
        if position_cov is not None:
            pos_err = np.sqrt(position_cov[j, j]) * to_fluxcal if row["IN_WINDOW"] else np.nan
            row["FLUXERR_POS"] = pos_err
        if last is not None and salvaged is None:
            src_err = np.nan
        total = np.sqrt(fit_err ** 2 + src_err ** 2 + host_err ** 2 + pos_err ** 2)
        row.update({
            "FLUXCAL": flux, "FLUXCALERR": total, "FLUX_OURS_BASESUB": flux, "FLUXERR_OURS_BASESUB": total,
            "FLUXERR_FIT": fit_err, "FLUXERR_SRC": src_err, "FLUXERR_HOST": host_err,
            "FLUXERR_ZP": abs(flux) * 0.4 * np.log(10) * row["EZP"],
        })
        rows.append(row)

    # campari lists reference epochs first and then supernova epochs in MJD order. A stable sort on MJD keeps the
    # supernova epochs in that order, so the covariance needs no reordering.
    table = pd.DataFrame(rows).sort_values("MJD", kind="stable").reset_index(drop=True)
    cov = getattr(model, "flux_cov", None)
    if cov is None:
        return table, None, None
    cov = np.asarray(cov, dtype=float).copy() * to_fluxcal ** 2
    for j_idx, var_j in salvaged_fit_var.items():
        cov[j_idx, :] = 0.0
        cov[:, j_idx] = 0.0
        cov[j_idx, j_idx] = var_j
    if position_cov is None:
        return table, cov, None
    position_cov = np.asarray(position_cov, dtype=float).copy() * to_fluxcal ** 2
    for j_idx in salvaged_fit_var:
        position_cov[j_idx, :] = 0.0
        position_cov[:, j_idx] = 0.0
    return table, cov + position_cov, position_cov


def fit_bundle(bundle_path, band, mjd_start=None, mjd_end=None, ra=None, dec=None, config=None, overrides=None,
               object_type="SN", nprocs=1, intervals=None, fit_position=False, dcr=None):
    """Fit one band of a bundle file.

    Parameters
    ----------
    bundle_path : object bundle written by campari.decam.bundle
    band : single-letter band
    mjd_start, mjd_end : the window in which the supernova may have flux
    ra, dec : fit position in degrees; default is the position stored in the bundle
    config : campari yaml file; default campari/decam/decam_config.yaml
    overrides : dotted config field -> value, applied on top of config
    object_type : "SN" or "star"
    nprocs : processes used for model building
    intervals : list of disjoint (start, end) in time order, instead of mjd_start and mjd_end, if the supernova may have
        flux in several separate windows
    fit_position : fit the position too, see campari.decam.position. RA and DEC in the table are the position used.
    dcr : campari.decam.dcr.DCRSettings for differential chromatic refraction of the source; default none

    Returns
    -------
    (table, flux_cov), as described in BundleFit. Epochs with nonzero status, no zeropoint or no sky noise are
    left out with a warning; use fit_stampset to get the list. If the bundle records how its zeropoints were measured,
    its stamp mode and DQ rule are used, and a config with another weight cutoff is refused.
    """
    fit = fit_stampset(read_stampset(bundle_path), band, mjd_start, mjd_end, ra=ra, dec=dec, config=config,
                       overrides=overrides, object_type=object_type, nprocs=nprocs, intervals=intervals,
                       fit_position=fit_position, dcr=dcr)
    if len(fit.dropped):
        SNLogger.warning(f"{bundle_path} {band}: dropped {len(fit.dropped)} epochs: "
                         f"{fit.dropped['REASON'].value_counts().to_dict()}")
    return fit.table, fit.flux_cov


def save_table(table, path):
    """Write a fit table as parquet."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path


def save_covariance(table, flux_cov, path, flux_cov_position=None, flux_cov_total=None):
    """Write the SN-flux covariance as npz, with the EXPNUM, CCDNUM and MJD that label its rows.

    If the position was fitted, flux_cov includes its uncertainty, and the file also holds that part alone. With the
    error model on, flux_cov_total is the covariance with all errors, and flux_cov the same as without the model.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = table[table["IN_WINDOW"]]
    if np.shape(flux_cov) != (len(rows), len(rows)):
        raise ValueError(f"Covariance shape {np.shape(flux_cov)} does not match {len(rows)} supernova epochs")
    extra = {} if flux_cov_position is None else {"flux_cov_position": flux_cov_position}
    if flux_cov_total is not None:
        extra["flux_cov_total"] = flux_cov_total
    np.savez(path, flux_cov=flux_cov, **extra, expnum=rows["EXPNUM"], ccdnum=rows["CCDNUM"], mjd=rows["MJD"],
             zeropoint=FLUXCAL_ZP)
    return path


def load_covariance(path):
    """Read a file written by save_covariance as a dict of arrays."""
    with np.load(path) as f:
        return {key: f[key] for key in f.files}
