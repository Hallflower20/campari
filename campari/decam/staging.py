"""Staging: raw NOIRLab Community Pipeline exposure -> calibrated native CCDs -> one shard of stamps.

For every CCD that holds a target:

1. crack the CCD out of the exposure and correct the brighter-fatter effect (decam_cosmology);
2. subtract the sky and translate the data-quality mask (decam_cosmology);
3. detect sources (SExtractor) and register the WCS to Gaia DR4 at the exposure epoch (decam_cosmology);
4. fit the PSF (PSFEx through decam_cosmology) on matched, isolated, unmasked stars;
5. solve the scene-model-PSF zeropoint (campari.decam.zeropoint);
6. cut a stamp and evaluate the PSF model at every target.

Full CCD images live only in a temporary directory and are deleted CCD by CCD. The product is one shard file
per exposure in the format of campari.decam.bundle, whose `ledger` attribute records the outcome of every CCD.

Command line::

    python -m campari.decam.staging --exposures exposures.csv --targets targets.csv --out-dir shards
"""

import argparse
import dataclasses
import functools
import hashlib
import importlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd

from campari.decam import bundle, fakes, inject
from campari.decam import targets as tg
from campari.decam import zeropoint as zpt

EXIT_FAILED, EXIT_MISMATCH = 1, 3
IDENTITY_LABELS = {"recipe": "recipe", "fake_plan": "fake plan", "targets_digest": "target list",
                   "detectors": "CCD selection"}
# Recipe fields that are left out of the id while they have their default value.
LATER_OPTIONS = ("ast_max_loss_mmag", "zp_few_stars", "zp_few_err_mag", "grid_fit_radius_px")
PRELOAD_RADIUS = 1.45    # degrees: the field of view, a CCD cone, and the rounding of the centre
PRELOAD_MIN_CCDS = 8     # below this, reading catalogues CCD by CCD is cheaper
STAGING_VERSION = 1      # raise when the staging algorithm changes: it enters the recipe id

# The package's message when a registration is left with too few stars (astrometry.fit_transform).
TOO_FEW_MATCHES = re.compile(r"Only \d+ matched (reference )?stars")

# FITS cards kept in the per-stamp WCS header text.
WCS_CARDS = re.compile(r"^(NAXIS[12]?|WCSAXES|CTYPE[12]|CUNIT[12]|CRVAL[12]|CRPIX[12]|CD[12]_[12]|PC[12]_[12]|"
                       r"CDELT[12]|PV[12]_\d+|RADESYS|EQUINOX|LONPOLE|LATPOLE)$")

# SExtractor columns: positions, FLAGS, SNR_WIN, shape and FLUX_MAX feed the package's registration and zeropoint
# rules; FLUX_APER, FLUX_RADIUS, SNR_WIN, ELONGATION and FLAGS (with the vignettes) are what PSFEx reads.
DETECT_PARAMS = ("NUMBER", "FLAGS", "X_IMAGE", "Y_IMAGE", "XWIN_IMAGE", "YWIN_IMAGE", "SNR_WIN", "FLUX_APER",
                 "FLUXERR_APER", "FLUX_RADIUS", "FWHM_IMAGE", "ELONGATION", "ELLIPTICITY", "FLUX_MAX",
                 "FLUX_AUTO", "FLUXERR_AUTO")


class CCDRefused(RuntimeError):
    """A CCD fails a quality rule. Recorded in the ledger; not an error of the pipeline.

    Only failures that the data of one CCD can cause are turned into this, each where it is raised: too few
    stars, sources or standards, a mask that cannot be used, a PSF that does not fit. Everything else (missing
    or incomplete catalogues, unreadable files, a crashed SExtractor, any unforeseen exception) must stop the
    exposure, because it would hit good CCDs just as well and go unnoticed in a ledger.
    """

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status


@functools.lru_cache(maxsize=None)
def package_digest(root):
    """SHA-256 over the Python and data files of a package directory, by relative path and content.

    The version string of decam_cosmology does not change when its working tree is edited; this does.
    """
    root = pathlib.Path(root)
    files = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and (p.suffix == ".py" or p.relative_to(root).parts[0] == "data")]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        content = path.read_bytes()
        digest.update(f"{path.relative_to(root).as_posix()}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Every setting that changes the numbers in a shard. Shards with different ids are never merged."""

    stamp_size: int = 65
    stamp_mode: str = "trunc2.5"
    r_fit: float = 13.0
    psf_grid_size: int = 65           # common size to which PSFEx grids are padded or trimmed
    reference_order: str = "des-dr11-dr10-ps1"
    gaia_release: str = "dr4"
    gaia_g_max: float = 21.0
    sky_back_size: int = 0            # sky mesh in pixels; 0 = the package's seeing-scaled mesh
    excluded_detectors: tuple = ("S7",)
    ast_rms_max_px: float = 0.10      # above this binned RMS the stamps are flagged STATUS_AST_POOR
    core_radius_fwhm: float = 1.0     # masked pixels within this radius set STATUS_MASKED_CORE
    psf_min_stars: int = 5
    psf_degree2_stars: int = 60
    psf_degree1_stars: int = 20
    psf_adapt_fwhm_px: float = 7.7    # broader stars: adapted cuts, as the standard FWHM limit (10) would clip them
    detect_thresh: float = 1.5
    detect_minarea: int = 5
    deblend_mincont: float = 0.005

    # Options added after shards had been made with this recipe. They enter the id only when they are not at their
    # default, which is the behaviour from before they existed.
    ast_max_loss_mmag: float = 0.0    # > 0: STATUS_AST_POOR when the registration error costs more flux than this,
    #                                   see RegistrationError; replaces ast_rms_max_px
    zp_few_stars: int = 0             # zeropoints from fewer standards than this get zp_few_err_mag added to their
    zp_few_err_mag: float = 0.0       # error, in quadrature: the quoted error is too small for them
    grid_fit_radius_px: float = 0.0   # > 0: check PSF grid coverage out to min(k * FWHM, grid_fit_radius_px)
    #                                   instead of full k * FWHM (since pixels beyond r_fit have zero fit weight)

    def __post_init__(self):
        object.__setattr__(self, "excluded_detectors", tuple(self.excluded_detectors))
        for name in ("stamp_size", "psf_grid_size"):
            if getattr(self, name) % 2 != 1:
                raise ValueError(f"{name} must be odd")

    @classmethod
    def from_yaml(cls, path):
        import yaml

        doc = yaml.safe_load(pathlib.Path(path).read_text()) or {}
        unknown = set(doc) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown recipe keys {sorted(unknown)}")
        return cls(**doc)

    def config(self):
        """The package configuration, built from this recipe and not from the environment."""
        from decam_cosmology.config import DataPaths, PipelineConfig, parse_reference_order

        return PipelineConfig(paths=DataPaths.from_env(),
                              reference_order=parse_reference_order(self.reference_order),
                              phot_stamp=self.stamp_mode, gaia_release=self.gaia_release,
                              excluded_detectors=frozenset(self.excluded_detectors), fpsf_backend="numpy")

    def describe(self):
        """The recipe together with the package identifiers it implies."""
        import decam_cosmology
        from decam_cosmology.calibration.zeropoint import floor_config_from_pipeline, floor_id
        from decam_cosmology.pixels import brighter_fatter, masks
        from decam_cosmology.provenance import calibration_version

        cfg = self.config()
        out = dataclasses.asdict(self)
        for field in dataclasses.fields(self):
            if field.name in LATER_OPTIONS and out[field.name] == field.default:
                del out[field.name]
        out["excluded_detectors"] = sorted(self.excluded_detectors)
        out.update(
            staging_version=STAGING_VERSION, package=decam_cosmology.__version__,
            package_digest=package_digest(str(pathlib.Path(decam_cosmology.__file__).parent)),
            calver=calibration_version(cfg), bf=brighter_fatter.BF_ID if cfg.bf_correct else "",
            sky_cp_mask=cfg.sky_cp_mask, dq_table=cfg.dq_bitmask_table, dq_desdm_star=cfg.dq_desdm_star,
            dq_v40=masks.V40_ID if cfg.dq_v40_code6 else "",
            dq_refuse=masks.REFUSE_ID if cfg.cp_mask_refuse else "",
            dq_ignored=list(zpt.IGNORED_CODES), zp_floor=floor_id(floor_config_from_pipeline(cfg)))
        return out

    @property
    def id(self):
        text = json.dumps(self.describe(), sort_keys=True)
        return f"SMPSTAGE{STAGING_VERSION}_{hashlib.sha256(text.encode()).hexdigest()[:12]}"


# ----------------------------------------------------------------------------------------------------
# External programs
# ----------------------------------------------------------------------------------------------------
def find_executable(*names):
    """Path of an external program: next to the running Python first, then on PATH."""
    for name in names:
        beside = pathlib.Path(sys.executable).parent / name
        if beside.is_file() and os.access(beside, os.X_OK):
            return str(beside)
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(f"none of {names} found beside {sys.executable} or on PATH")


def load_pysex(sfft_root):
    """The SExtractor wrapper PY_SEx of the sfft checkout, the one the DECam pipeline runs.

    decam_cosmology imports it for its sky object mask. Importing sfft itself fails in this environment (its
    __init__ needs GPU and compiled modules), so bare stand-ins for the parent packages are registered, which
    leaves only the wrapper and its pure-Python siblings to be loaded.
    """
    root = pathlib.Path(sfft_root) / "sfft"
    for name, directory in (("sfft", root), ("sfft.utils", root / "utils"),
                            ("sfft.utils.pyAstroMatic", root / "utils" / "pyAstroMatic")):
        if name not in sys.modules:
            if not directory.is_dir():
                raise FileNotFoundError(f"{directory} (set SFFT_ROOT to an sfft checkout)")
            module = types.ModuleType(name)
            module.__path__ = [str(directory)]
            sys.modules[name] = module
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # the checkout is read-only for us
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")    # invalid escape sequences in its docstrings
            return importlib.import_module("sfft.utils.pyAstroMatic.PYSEx").PY_SEx
    finally:
        sys.dont_write_bytecode = keep


@functools.lru_cache(maxsize=None)
def program_versions(sfft_root):
    """Identity of the external code behind a shard, stored as shard attributes."""
    pysex = pathlib.Path(sfft_root) / "sfft/utils/pyAstroMatic/PYSEx.py"

    def version(name):
        res = subprocess.run([find_executable(name), "-v"], capture_output=True, text=True, timeout=60)
        return (res.stdout or res.stderr).strip()

    return {"pysex_sha256": hashlib.sha256(pysex.read_bytes()).hexdigest(), "sextractor_version": version("sex"),
            "psfex_version": version("psfex")}


@contextmanager
def programs_on_path():
    """Put the directory of SExtractor on PATH: PY_SEx calls a bare `sex`."""
    before = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join([str(pathlib.Path(find_executable("sex")).parent), before])
    try:
        yield
    finally:
        os.environ["PATH"] = before


# ----------------------------------------------------------------------------------------------------
# Steps on one CCD
# ----------------------------------------------------------------------------------------------------
class Timer(dict):
    """Seconds spent in each named step."""

    @contextmanager
    def step(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self[name] = round(self.get(name, 0.0) + time.perf_counter() - t0, 2)


def link_exposure(image_path, dq_path, directory):
    """Give the raw files the plain c4d_*_ooi_* / _ood_* names, side by side, that the package expects.

    The archive stores each file under its own MD5 prefix (or early NOIRLab `tu<number>.fits.fz` InstCal names),
    which would keep the package from pairing image and mask (and the brighter-fatter step would then run without
    the mask, silently).
    """
    image_path, dq_path = pathlib.Path(image_path), pathlib.Path(dq_path)
    for path in (image_path, dq_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    m = re.search(r"(c4d_\d{6}_\d{6}_ooi_.+)\.fits(\.fz)?$", image_path.name)
    if m:
        stem = m.group(1)
    else:
        from astropy.io import fits

        with fits.open(image_path) as hi, fits.open(dq_path) as hd:
            h_i, h_d = hi[0].header, hd[0].header
        if (str(h_i.get("PROCTYPE", "")).strip() != "InstCal"
                or str(h_i.get("PRODTYPE", "")).strip() != "image"
                or str(h_d.get("PROCTYPE", "")).strip() != "InstCal"
                or int(h_i.get("EXPNUM", -1)) != int(h_d.get("EXPNUM", -2))):
            raise ValueError(f"not an InstCal image name: {image_path.name}")
        dt = str(h_i.get("DATE-OBS", "")).strip()
        mt = re.match(r"\d\d(\d\d)-(\d\d)-(\d\d)[T ](\d\d):(\d\d):(\d\d)", dt)
        ts = "".join(mt.groups()[:3]) + "_" + "".join(mt.groups()[3:6]) if mt else "000000_000000"
        band = str(h_i.get("FILTER", "x")).strip().split()[0] or "x"
        stem = f"c4d_{ts}_ooi_{band}_tu{int(h_i['EXPNUM'])}"
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    image = directory / f"{stem}.fits.fz"
    image.symlink_to(image_path.resolve())
    (directory / f"{stem.replace('_ooi_', '_ood_', 1)}.fits.fz").symlink_to(dq_path.resolve())
    return image, stem


def find_ccds(image, targets, excluded, margin_px=60.0):
    """CCDs of an exposure that hold targets, judged with the CP WCS.

    Returns the primary header and a list of (extension index, DETPOS, CCDNUM, number of targets).
    """
    from astropy.io import fits
    from decam_cosmology.pixels.sky import sanitize_cunit

    found = []
    with fits.open(image, memmap=False) as hdul:
        primary = hdul[0].header.copy()
        for ext in range(1, len(hdul)):
            header = hdul[ext].header.copy()
            detpos = str(header.get("DETPOS", "")).strip()
            if not detpos:
                continue
            sanitize_cunit(header)
            shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
            hits = tg.targets_on_ccd(header, shape, targets, margin_px)
            if len(hits):
                found.append((ext, detpos, int(header.get("CCDNUM", -1)), len(hits)))
    return primary, [c for c in found if c[1] not in excluded], [c for c in found if c[1] in excluded]


def calibrate_pixels(image, stem, ext, detpos, work, config, recipe):
    """Crack, correct, sky-subtract and mask one CCD with the package's functions.

    Returns (pixels, sky, mask, header, mask header, sky info).
    """
    from astropy.io import fits
    from decam_cosmology.pixels import masks as pm
    from decam_cosmology.pixels import sky as ps

    raw_dir = work / "cache" / stem
    sky_dir = work / "cache" / f"{stem}.skysub"
    raw_dir.mkdir(parents=True)
    sky_dir.mkdir()
    load_pysex(config.paths.sfft_root)      # sky_subtract imports it
    try:
        ps.crack_ccd(image, raw_dir, stem, ext, config=config)
    except pm.MaskCodesUnreliable as exc:   # brighter-fatter DQ translation refuses unknown mask versions
        raise CCDRefused("no_mask", str(exc)) from exc
    cracked = raw_dir / f"{stem}.{detpos}.fits"
    with fits.open(cracked, memmap=False) as hdul:
        raw_header = hdul[0].header.copy()
        shape = hdul[0].data.shape
    if config.bf_correct and not raw_header.get("BFCID"):
        raise RuntimeError(f"{detpos}: brighter-fatter correction was not applied")

    cp_mask = ps._cp_mask_for_ccd(image.parent, image, detpos, shape) if config.sky_cp_mask else None
    skysub = sky_dir / f"{stem}.{detpos}.skysub.fits"
    pixels, sky, info = ps.sky_subtract(cracked, output=skysub, cp_mask=cp_mask, config=config,
                                        back_size=recipe.sky_back_size or None)
    try:
        dq = pm.prepare_skysub_masks(image.parent, image, sky_dir, overwrite=True, environ=config.to_worker_env({}))
    except pm.MaskCodesUnreliable as exc:       # processing version whose mask values are not understood
        raise CCDRefused("no_mask", str(exc)) from exc
    if not dq["applied"]:
        raise CCDRefused("no_mask", dq.get("reason", "data-quality mask not usable"))
    mask_path = pm.stage_mask_path(skysub)
    if not os.path.isfile(mask_path):
        raise CCDRefused("no_mask", f"the exposure mask has no extension {detpos}")
    mask, mask_header = pm.read_stage_mask(mask_path, config=config)
    reason = pm.refusal(mask, mask_header) if config.cp_mask_refuse else ""
    if reason:
        raise CCDRefused("mask_refused", reason)
    cracked.unlink()
    return np.asarray(pixels, np.float32), sky, mask, fits.getheader(skysub), mask_header, info, skysub


def vignette_size(fwhm):
    """Side of the star cut-outs for PSFEx, with 20 per cent of room over the given FWHM."""
    return max(55, (int(np.ceil(8 * 1.2 * fwhm)) + 5) | 1) if np.isfinite(fwhm) else 107


def detect_sources(skysub, work, recipe, vignette, sfft_root):
    """SExtractor FITS_LDAC catalogue of the sky-subtracted CCD, with vignettes for PSFEx."""
    from astropy.io import fits
    from decam_cosmology.calibration.zeropoint import normalization_aperture

    _, _, path, _ = load_pysex(sfft_root).PS(
        FITS_obj=str(skysub), SExParam=list(DETECT_PARAMS), GAIN_KEY="GAIN", SATUR_KEY="ESATUR", BACK_TYPE="MANUAL",
        BACK_VALUE=0.0, BACK_SIZE=64, BACK_FILTERSIZE=3, BACKPHOTO_TYPE="GLOBAL",
        DETECT_THRESH=recipe.detect_thresh, ANALYSIS_THRESH=1.5, DETECT_MINAREA=recipe.detect_minarea,
        DEBLEND_MINCONT=recipe.deblend_mincont, PHOT_APERTURES=round(normalization_aperture(), 3),
        VIGNET=(vignette, vignette), MDIR=str(work), VERBOSE_LEVEL=0)
    if path is None:
        raise RuntimeError(f"SExtractor wrote no catalogue for {skysub}")
    with fits.open(path, memmap=False) as hdul:
        data = hdul[2].data
        table = {name: np.asarray(data[name]).astype(data[name].dtype.newbyteorder("="))
                 for name in data.names if name != "VIGNET"}
    if not len(table["NUMBER"]):
        raise CCDRefused("no_sources", "no source detected")
    return path, table


def load_gaia(ra, dec, radius, mjd, config, recipe, cache):
    """Gaia stars in a cone, at their positions on the date of the exposure."""
    from decam_cosmology.calibration import catalogs as cat

    info = cat.gaia_release_info(recipe.gaia_release)
    stars = cat.read_cone(config.paths.calibration_root / info["relative"], cat.GAIA_DR4_COLS, ra, dec, radius,
                          "ra", "dec", cache=cache)
    stars = stars[cat.is_gaia_dr4_star(stars, g_max=recipe.gaia_g_max)]
    new_ra, new_dec = cat.propagate_gaia_positions(stars["ra"], stars["dec"], stars["pmra"], stars["pmdec"],
                                                   stars["ref_epoch"], cat.mjd_to_julian_year(mjd))
    return pd.DataFrame({"ra": np.asarray(new_ra), "dec": np.asarray(new_dec),
                         "g": stars["phot_g_mean_mag"].to_numpy(float)})


def make_catalogue_cache(directory=None):
    """Catalogue cache sized for preload_catalogues: it holds cones, not whole catalogue partitions.

    The package's default keeps 16 partitions in memory, about 2 GB for a full exposure. With `directory`,
    cones are also kept on disk and shared by all processes that use the same directory.
    """
    from decam_cosmology.calibration.catalogs import CatalogConeCache

    return CatalogConeCache(max_cones=10, max_partitions=0, disk_cache_dir=directory)


def preload_catalogues(primary, band, mjd, config, recipe, cache):
    """Load every catalogue once for the whole field of view; the CCDs then cut their cones from memory.

    The centre is rounded to 0.1 deg so that dithered exposures of one field share the cones on disk.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from decam_cosmology.calibration.catalogs import references

    unit = u.deg if isinstance(primary["RA"], (int, float)) else (u.hourangle, u.deg)
    centre = SkyCoord(primary["RA"], primary["DEC"], unit=unit)
    ra, dec = round(centre.ra.deg, 1) % 360.0, round(centre.dec.deg, 1)
    references(ra, dec, PRELOAD_RADIUS, band, root=config.paths.calibration_root, order=config.reference_order,
               delve_root=config.paths.delve_dr2_root, cache=cache)
    load_gaia(ra, dec, PRELOAD_RADIUS, mjd, config, recipe, cache)


def register(header, detections, gaia, mask, mask_header, config):
    """Register the CCD to Gaia at the exposure epoch; returns the package's solution dictionary."""
    from astropy.wcs import NoConvergence
    from decam_cosmology.calibration.astrometry import register_ccd_catalog

    gaia_ra, gaia_dec = gaia["ra"].to_numpy(), gaia["dec"].to_numpy()
    attempts = [(config.astreg_coarse_px, config.astreg_wide_arcsec)]
    if len(gaia) >= 12 and (float(config.astreg_wide_arcsec) < 360.0 or float(config.astreg_coarse_px) < 12.0):
        attempts.append((max(float(config.astreg_coarse_px), 12.0), max(float(config.astreg_wide_arcsec), 360.0)))

    last_exc = None
    sol = {"ok": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, (coarse_px, wide_arcsec) in enumerate(attempts):
            try:
                sol = register_ccd_catalog(
                    header, detections, gaia_ra, gaia_dec, mask=mask,
                    mask_header=mask_header, sparse_floor=config.astreg_min_stars, coarse_px=coarse_px,
                    rescue_codes=config.dq_star_rescue, wide_arcsec=wide_arcsec,
                    elong_adapt=config.astreg_elong_adapt)
            except ValueError as exc:
                if not TOO_FEW_MATCHES.match(str(exc)):
                    raise
                if last_exc is None:
                    last_exc = exc
                sol = {"ok": False}
            except NoConvergence as exc:
                raise CCDRefused("astrometry_failed", "the WCS of the CCD cannot be inverted at the Gaia stars") from exc
            if sol.get("ok"):
                return sol
    if last_exc is not None:
        raise CCDRefused("astrometry_failed", str(last_exc)) from last_exc
    raise CCDRefused("astrometry_failed", f"no registration to Gaia ({len(gaia)} stars in the cone)")


@dataclasses.dataclass
class RegistrationError:
    """Error of the position that the registered WCS assigns to a point of the CCD.

    Two parts, both two-dimensional (x and y together), in pixels:

    * `coherent`: what the fitted shift or affine map leaves unmodelled. It is the scatter of the matched stars
      after their centroid noise has been taken out, mostly image motion by the atmosphere, which is large in short
      exposures. It does not average down with the number of stars, because it is a real displacement at the target;
    * the standard error of the fitted map at the point, from the scatter of all stars and the fit's design.

    The package's ASTRMS (median residuals in 8 cells) is no substitute: it is 0 when no cell holds 3 stars.
    """

    n: int                  # matched stars
    coherent: float
    scatter: float          # rms residual of the matched stars, corrected for the fitted parameters
    affine: bool
    x: np.ndarray           # their 0-based positions
    y: np.ndarray

    CENTROID_NOISE = 0.75   # per axis, in units of FWHM / SNR_WIN; measured on Gaia stars of 853 DES exposures

    @classmethod
    def measure(cls, header, detections, gaia, mask, model):
        """From the detections that a registered CCD header places on Gaia stars; None with fewer than 4."""
        from decam_cosmology.calibration.astrometry import match_pixels, select_astrometric_sources

        x, y, _ = select_astrometric_sources(detections, mask=mask)
        gx, gy = tg.as_wcs(header).all_world2pix(gaia["ra"].to_numpy(), gaia["dec"].to_numpy(), 1, quiet=True)
        found = match_pixels(x, y, gx, gy)
        if len(found) < 4:
            return None
        row = np.array([np.argmin(np.hypot(detections["XWIN_IMAGE"] - a, detections["YWIN_IMAGE"] - b))
                        for a, b in zip(found[:, 0] + found[:, 2], found[:, 1] + found[:, 3])])
        noise2 = 2 * (cls.CENTROID_NOISE * np.median(detections["FWHM_IMAGE"][row]) / detections["SNR_WIN"][row])**2
        r2 = found[:, 2]**2 + found[:, 3]**2
        typical = np.median(r2)
        keep = r2 <= 13 * typical                 # drops mismatches; 1 in 8,000 for Gaussian errors
        affine = model != "shift"
        free = 6 if affine else 2
        r2 = r2 * 2 * len(r2) / max(2 * len(r2) - free, 1)
        variance = typical
        for _ in range(20):                       # weights that are optimal for the variance itself
            weight = keep / (noise2 + max(variance, 1e-4))**2
            variance = max(float(np.sum(weight * (r2 - noise2)) / weight.sum()), 0.0)
        return cls(len(found), float(np.sqrt(variance)), float(np.sqrt(r2[keep].mean())), affine,
                   found[:, 0] - 1, found[:, 1] - 1)

    def at(self, x, y):
        """rms error of the position at 0-based (x, y), pixels."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        if self.affine:
            def design(u, v):
                return np.column_stack([np.ones(len(u)), (u - 1023) / 1023, (v - 2047) / 2047])

            stars, here = design(self.x, self.y), design(x, y)
            leverage = np.einsum("ij,jk,ik->i", here, np.linalg.pinv(stars.T @ stars), here)
        else:
            leverage = np.full(len(x), 1 / self.n)
        return np.sqrt(self.coherent**2 + self.scatter**2 * leverage)


def flux_loss_mmag(position_error, fwhm):
    """Mean loss of a forced flux when the position is off by an rms `position_error` (two-dimensional, pixels)."""
    return 1e3 * zpt.MAG_ERR * np.asarray(position_error, float)**2 / (4 * (fwhm / 2.3548)**2)


def pick_psf_stars(table, refs_by_survey, recipe, adapted=False):
    """Rows of the detection table on which PSFEx is trained.

    Isolated, unflagged, unmasked, round stars matched to any catalogue of the ladder, selected with the
    package's own matching rule. The package's adapted cuts (S/N tiers, ellipticity and FWHM limits relative to
    the exposure) replace the standard ones when those leave too few stars, in broad seeing, where their fixed
    FWHM limit would keep only the sharper stars, and with adapted=True.

    Returns (rows, S/N limit, ellipticity limit, FWHM range, adapted).
    """
    from decam_cosmology.calibration import recalibrate as rc
    from decam_cosmology.calibration.zeropoint import ADAPTED_SNR_TIERS

    dist = rc._neighbour_distance(table["X_IMAGE"], table["Y_IMAGE"])

    def select(snr, max_ellip, fwhm_range):
        rows = set()
        for refs in refs_by_survey.values():
            if len(refs):
                src, _ = rc._matches(table, refs, snr=snr, max_ellip=max_ellip, neighbour_dist=dist)
                rows.update(int(i) for i in src)
        rows = np.array(sorted(rows), dtype=int)
        fwhm = table["FWHM_IMAGE"][rows]
        return rows[(fwhm >= fwhm_range[0]) & (fwhm <= fwhm_range[1])]

    evidence = rc._exposure_evidence(table, refs_by_survey)
    standard = (30.0, 0.3, (2.0, 10.0))
    rows = select(*standard)
    if not adapted and len(rows) >= recipe.psf_degree1_stars and not evidence["seeing"] > recipe.psf_adapt_fwhm_px:
        return rows, *standard, False
    cuts = rc._adapted_cuts(evidence)
    best = None
    for snr in ADAPTED_SNR_TIERS:
        limits = (snr, cuts["max_ellip"], cuts["fwhm_range"])
        rows = select(*limits)
        best = (rows, *limits, True)
        if len(rows) >= recipe.psf_degree1_stars:
            break
    if len(best[0]) < recipe.psf_min_stars:
        raise CCDRefused("psf_failed", f"only {len(best[0])} PSF stars")
    return best


def refuse_broad_psf(ldac, selection, fwhm, work, recipe):
    """Refuse a CCD whose PSF is too broad for the shard's PSF grid before the expensive PSF fit.

    PSFEx derives PSF_FWHM, on which the decision rests, from its star sample alone. A model without spatial
    variation on a small grid yields the same number in a fraction of a second.
    """
    from decam_cosmology.calibration.psf import PSFExModel, build_psf
    from decam_cosmology.calibration.zeropoint import psf_geometry

    rows, snr, max_ellip, fwhm_range, _ = selection
    geometry = psf_geometry(fwhm)
    if geometry["size"] <= recipe.psf_grid_size:
        return
    try:
        model = PSFExModel(build_psf(training_set(ldac, rows, work / "probe.ldac"), work / "probe.psf", degree=0,
                                     sampling=geometry["sampling"], size=51, executable=find_executable("psfex"),
                                     sample_fwhm_range=fwhm_range, sample_minsn=min(20.0, snr),
                                     sample_maxellip=max_ellip))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired):
        return                                  # let the full fit decide
    if np.isfinite(model.fwhm) and model.fwhm > 0:
        check_grid(geometry["size"], model, recipe)


def check_grid(grid_size, model, recipe):
    if not grid_fits(grid_size, model, recipe.psf_grid_size, recipe.stamp_mode, recipe.grid_fit_radius_px):
        raise CCDRefused("psf_too_broad", f"PSF_FWHM {model.fwhm:.1f} px does not fit a "
                                          f"{recipe.psf_grid_size}-cell PSF grid")


def training_set(ldac, rows, path):
    """Write the given rows of a FITS_LDAC catalogue to a new one."""
    from astropy.io import fits

    with fits.open(ldac, memmap=False) as hdul:
        hdul[2].data = hdul[2].data[rows]
        hdul.writeto(path)
    return path


def fit_psf(ldac, table, selection, work, recipe):
    """Train PSFEx on the selected stars. Returns the model, its path and a summary."""
    from astropy.io import fits
    from decam_cosmology.calibration.psf import PSFExModel, build_psf
    from decam_cosmology.calibration.zeropoint import psf_geometry

    rows, snr, max_ellip, fwhm_range, _ = selection
    fwhm = float(np.median(table["FWHM_IMAGE"][rows]))
    geometry = psf_geometry(fwhm)
    training = training_set(ldac, rows, work / "psfstars.ldac")
    degree = 2 if len(rows) >= recipe.psf_degree2_stars else 1 if len(rows) >= recipe.psf_degree1_stars else 0
    try:
        path = build_psf(training, work / "ccd.psf", degree=degree, sampling=geometry["sampling"],
                         size=geometry["size"], executable=find_executable("psfex"), sample_fwhm_range=fwhm_range,
                         sample_minsn=min(20.0, snr), sample_maxellip=max_ellip)
        model = PSFExModel(path)
        header = fits.getheader(path, 1)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:   # PSFEx gave up, or left a broken model
        raise CCDRefused("psf_failed", f"PSFEx: {str(exc)[-200:]}") from exc
    accepted = int(header.get("ACCEPTED", 0))
    if accepted < recipe.psf_min_stars or not (np.isfinite(model.fwhm) and model.fwhm > 0):
        raise CCDRefused("psf_failed", f"PSFEx accepted {accepted} of {len(rows)} stars")
    check_grid(model.cube.shape[1], model, recipe)
    return model, path, {"fwhm": fwhm, "n_psf": accepted, "psf_degree": degree,
                         "psf_chi2": float(header.get("CHI2", np.nan))}


def train_psf(skysub, ldac, vignette, table, refs, work, recipe, sfft_root):
    """Select stars and fit the PSF, going over to the adapted star cuts if PSFEx fails with the standard ones.

    Returns the model, its path, the summary and the star selection.
    """
    for adapted in (False, True):
        selection = pick_psf_stars(table, refs, recipe, adapted)
        fwhm = float(np.median(table["FWHM_IMAGE"][selection[0]]))
        directory = work / f"cuts{adapted:d}"
        directory.mkdir()
        try:
            refuse_broad_psf(ldac, selection, fwhm, directory, recipe)
            if 8 * fwhm + 4 > vignette:      # cut-outs too small for these stars: extract the same catalogue again
                vignette = vignette_size(fwhm)
                ldac, _ = detect_sources(skysub, work, recipe, vignette, sfft_root)
            return *fit_psf(ldac, table, selection, directory, recipe), selection
        except CCDRefused:
            if selection[4]:
                raise


def grid_fits(grid_size, model, size, mode, fit_radius_px=0.0):
    """Whether pad_grid(..., size) leaves every stamp rendered from a model of `grid_size` cells unchanged.

    A truncated stamp only draws on grid cells within the truncation radius plus the Lanczos-3 half-width.
    When `fit_radius_px > 0`, only pixels within `fit_radius_px` enter the fit (e.g. `r_fit + max_offset_px`), so
    truncating outer PSF wings beyond `fit_radius_px` does not alter any fitted pixel in stars or supernovae.
    """
    from decam_cosmology.calibration.psf import LANCZOS_A, parse_stamp_mode

    if grid_size <= size:
        return True
    k = parse_stamp_mode(mode)
    if k is None:
        return False
    reach = min(k * model.fwhm, float(fit_radius_px)) if fit_radius_px and fit_radius_px > 0 else k * model.fwhm
    return reach / model.sampling + LANCZOS_A <= size // 2


def pad_grid(grid, size):
    """Zero-pad or trim an odd square PSF grid about its centre.

    PSFEx grids change size with seeing while a bundle holds one size. The renderer treats everything outside
    a grid as zero, so padding does not change a rendered stamp; see grid_fits for trimming.
    """
    m = grid.shape[0]
    out = np.zeros((size, size), dtype=np.float32)
    n = min(m, size)
    a, b = (m - n) // 2, (size - n) // 2
    out[b:b + n, b:b + n] = grid[a:a + n, a:a + n]
    return out


def cut_stamp(image, mask, x0, y0, size):
    """Stamp with corner (x0, y0). Pixels off the CCD are 0 in the image and MASK_NOCOVER in the mask."""
    ny, nx = image.shape
    pix = np.zeros((size, size), np.float32)
    flag = np.full((size, size), bundle.MASK_NOCOVER, np.int16)
    xa, xb, ya, yb = max(x0, 0), min(x0 + size, nx), max(y0, 0), min(y0 + size, ny)
    if xb > xa and yb > ya:
        inner = np.s_[ya - y0:yb - y0, xa - x0:xb - x0]
        pix[inner] = image[ya:yb, xa:xb]
        flag[inner] = mask[ya:yb, xa:xb]
    bad = ~np.isfinite(pix)
    pix[bad] = 0.0
    flag[bad & (flag == 0)] = 2   # CP code for "no value"
    return pix, flag


def wcs_text(header):
    """The WCS cards of a CCD header as FITS header text."""
    from astropy.io import fits

    return fits.Header([c for c in header.cards if WCS_CARDS.match(c.keyword)]).tostring(padding=False)


# ----------------------------------------------------------------------------------------------------
# One CCD and one exposure
# ----------------------------------------------------------------------------------------------------
def stage_ccd(image, stem, ext, detpos, primary, targets, work, recipe, config, cache, note, timer, fake_plan=None):
    """Stage one CCD. Fills the dictionary `note` for the ledger.

    Returns (StampSet, star table, truth table of the injected fakes or None without a fake plan).
    """
    from decam_cosmology.calibration import recalibrate as rc
    from decam_cosmology.calibration.catalogs import CalibrationUnavailable, references
    from decam_cosmology.calibration.passbands import parse_band
    from decam_cosmology.calibration.psf import forced_flux, sky_sigma
    from decam_cosmology.pixels.masks import MaskCodesUnreliable, flag_sources, without_codes

    with timer.step("pixels"):
        pixels, sky, mask, header, mask_header, sky_info, skysub = calibrate_pixels(
            image, stem, ext, detpos, work, config, recipe)
        sigma = sky_sigma(np.where(mask == 0, pixels, np.nan))
        if not np.isfinite(sigma):
            raise CCDRefused("no_sky", "sky noise could not be measured")
    note.update(sky_mesh=int(sky_info["SKYBACK"]), sky_id=sky_info["SKYID"], sky_sigma=round(sigma, 3))
    band = parse_band(str(header["FILTER"]))
    mjd = float(header["MJD-OBS"])
    gain = float(header["GAIN"])

    with timer.step("detect"):
        # The stellar FWHM is not known yet; the sky step's estimate is usually close.
        vignette = vignette_size(float(sky_info["SKYFWHM"]))
        ldac, table = detect_sources(skysub, work, recipe, vignette, config.paths.sfft_root)
    note["n_det"] = len(table["NUMBER"])

    with timer.step("register"):
        wcs = tg.as_wcs(header)
        ra, dec = wcs.all_pix2world(table["XWIN_IMAGE"], table["YWIN_IMAGE"], 1)
        try:
            cone = rc.ccd_sky_cone(ra, dec)
        except CalibrationUnavailable as exc:
            raise CCDRefused("no_sources", "no detection with finite coordinates") from exc
        gaia = load_gaia(*cone, mjd, config, recipe, cache)
        solution = register(header, table, gaia, mask, mask_header, config)
        header = solution["header"]
        ast_rms = float(header["ASTRMS"])
        wcs = tg.as_wcs(header)
        table["XWIN_WORLD"], table["YWIN_WORLD"] = wcs.all_pix2world(table["XWIN_IMAGE"], table["YWIN_IMAGE"], 1)
        registration = RegistrationError.measure(header, table, gaia, mask, solution["model"])
    note.update(ast_rms=round(ast_rms, 4), ast_scatter=round(float(header["ASTSCAT"]), 4), ast_n=int(solution["n"]),
                ast_route=solution["rescue"])

    with timer.step("references"):
        refs = references(*rc.ccd_sky_cone(table["XWIN_WORLD"], table["YWIN_WORLD"]), band,
                          root=config.paths.calibration_root, order=config.reference_order,
                          delve_root=config.paths.delve_dr2_root, cache=cache)

    # Stars near masked pixels are left out. When that leaves too few, retry with the clearable codes
    # (7, difference detection) taken as good, the package's rescue rule.
    radius = 2.0 * (sky_info["SKYFWHM"] if np.isfinite(sky_info["SKYFWHM"]) else 5.0)
    attempts = [mask]
    if np.isin(mask, config.dq_star_rescue).any():
        try:
            attempts.append(without_codes(mask, config.dq_star_rescue, header=mask_header))
        except MaskCodesUnreliable:
            pass                                # the code cannot be told apart from others: no second attempt
    solved = None
    for attempt, star_mask in enumerate(attempts):
        last = attempt == len(attempts) - 1
        table["MASKED"] = flag_sources(star_mask, table["XWIN_IMAGE"], table["YWIN_IMAGE"], radius)
        psf_dir = work / f"psf{attempt}"
        psf_dir.mkdir()
        try:
            with timer.step("psf"):
                model, psf_path, summary, selection = train_psf(skysub, ldac, vignette, table, refs, psf_dir, recipe,
                                                                config.paths.sfft_root)
        except CCDRefused:
            if last:
                raise
            continue
        with timer.step("zeropoint"):
            pos_ra, pos_dec, pos_source = zpt.catalogue_positions(table["XWIN_WORLD"], table["YWIN_WORLD"], gaia,
                                                                  refs)
            sx, sy = wcs.all_world2pix(pos_ra, pos_dec, 0, quiet=True)
            smp = zpt.measure_stars(pixels, mask, model, sx, sy, sigma, gain, recipe.r_fit, recipe.stamp_mode)
            adapted = selection[2] if selection[4] else None
            phot = zpt.write_phot_table(psf_dir / "ccd.phot.fits", table, header, smp, smp, band, psf_path,
                                        recipe.stamp_mode, summary["fwhm"], adapted)
            try:
                solved, zp_error = zpt.solve_zeropoint(phot, band, config, refs, cache), ""
            except zpt.ZeropointFailed as exc:
                zp_error = str(exc)
        if solved is not None or last:
            break
    note.update(fwhm=round(summary["fwhm"], 3), psf_fwhm=round(model.fwhm, 3), n_psf=summary["n_psf"],
                psf_degree=summary["psf_degree"], psf_chi2=round(summary["psf_chi2"], 3))
    if attempt:
        note["mask_rescue"] = True

    pipe_zp = None
    stars = pd.DataFrame()
    if solved is not None:
        stars = solved.stars
        stars["pos_source"] = pos_source[stars["row"].to_numpy()].astype(str)
        stars["coverage"] = smp["coverage"][stars["row"].to_numpy()]
        stars["fit_sky"] = smp["sky"][stars["row"].to_numpy()]
        # Position at which the star was measured (x and y are its centroid).
        stars["x_fit"], stars["y_fit"] = sx[stars["row"].to_numpy()], sy[stars["row"].to_numpy()]
        stars.insert(0, "detpos", detpos)
        note.update(zp=round(float(solved.cards["ZPFC0"]), 5), zp_n=solved.nstar, zp_src=solved.ladder,
                    zp_step=solved.cards["FPSFZSTP"], zp_flagged=bool(solved.cards["FPSFZFL"]),
                    zp_plane=bool(solved.cards["ZPSPAT"]), zp_scatter=round(float(solved.cards["PSFRMS"]), 4))
        with timer.step("zp_pipe"):
            # For reference: the forced-PSF estimator behind the package's native products (clipped stamp at
            # the measured centroid, no local sky), solved on the same standards.
            flux, err, flag = forced_flux(pixels, model, table["XWIN_IMAGE"], table["YWIN_IMAGE"], sigma, gain=gain,
                                          mode=None, mask=np.where(zpt.good_pixels(mask), 0, mask), backend="numpy")
            pipe = zpt.write_phot_table(psf_dir / "pipe.phot.fits", table, header, smp,
                                        {"flux": flux, "flux_err": err, "flag": flag}, band, psf_path, "clip",
                                        summary["fwhm"], adapted)
            try:
                pipe_zp = zpt.solve_zeropoint(pipe, band, config, None, cache)
                note["zp_pipe"] = round(float(pipe_zp.cards["ZPFC0"]), 5)
            except zpt.ZeropointFailed:
                pass
    else:
        note["zp_error"] = zp_error[:200]

    hits = tg.targets_on_ccd(wcs, pixels.shape, targets)
    is_fake = (hits["kind"] == "fake").to_numpy()
    injected, truth = pixels, None
    if fake_plan is not None:
        with timer.step("fakes"):
            # A copy of the image: stamps of real targets are cut from the original. The core radius is the one of
            # STATUS_MASKED_CORE, so that the truth status "masked" and that bit agree.
            injected, truth = inject.inject_fakes(
                pixels, mask, model, solved, fakes.fakes_for_exposure(fake_plan, hits[is_fake], mjd, band),
                sigma=sigma, gain=gain, expnum=int(primary["EXPNUM"]), ccdnum=int(header["CCDNUM"]),
                stars=stars.copy(),       # find_donors changes the survives_clip column of the table it is given
                detections=table, saturation=float(header["ESATUR"]), seed=fake_plan.seed, r_fit=recipe.r_fit,
                mode=recipe.stamp_mode, core_radius=recipe.core_radius_fwhm * summary["fwhm"])
            truth = truth.assign(detpos=detpos, band=band, mjd=mjd)
        note["fakes"] = {str(k): int(v) for k, v in truth["status"].value_counts().items()}

    # Expected flux loss at each target from the error of the registration; NaN when it could not be measured.
    ast_error = (registration.at(hits["x"], hits["y"]) if registration is not None and len(hits)
                 else np.full(len(hits), np.nan))
    ast_loss = flux_loss_mmag(ast_error, summary["fwhm"])
    if registration is not None:
        note.update(ast_matched=registration.n, ast_coherent=round(registration.coherent, 4))
    if np.isfinite(ast_loss).any():
        note["ast_loss_mmag"] = round(float(np.nanmax(ast_loss)), 3)
    if recipe.ast_max_loss_mmag > 0:
        note["ast_error_px"] = {name: round(float(v), 4) for name, v in zip(hits["name"], ast_error)}

    with timer.step("stamps"):
        size, half = recipe.stamp_size, recipe.stamp_size // 2
        n = len(hits)
        epochs = np.zeros(n, dtype=bundle.EPOCH_DTYPE)
        images = np.zeros((n, size, size), np.float32)
        masks = np.zeros((n, size, size), np.int16)
        grids = np.zeros((n, recipe.psf_grid_size, recipe.psf_grid_size), np.float32)
        common = dict(
            expnum=int(primary["EXPNUM"]), ccdnum=int(header["CCDNUM"]), detpos=detpos, band=band, mjd=mjd,
            night=int(np.floor(mjd - 0.5)), exptime=float(header["EXPTIME"]),
            airmass=float(header.get("AIRMASS", np.nan)), propid=str(primary.get("PROPID", "")).strip(),
            plver=str(primary.get("PLVER", "")).strip(), gain=gain, rdnoise=float(header["RDNOISE"]),
            sky_sigma=sigma, fwhm_px=summary["fwhm"], psf_fwhm=model.fwhm, psf_samp=model.sampling, astrms=ast_rms,
            i10obs=solved.cards["I10OBS"] if solved else np.nan, i10std=solved.cards["I10STD"] if solved else np.nan,
            zp=np.nan, zp_err=np.nan, zp_nstar=solved.nstar if solved else 0,
            zp_ladder=solved.ladder if solved else "", zp_pipe=np.nan)
        for k, (name, x, y) in enumerate(zip(hits["name"], hits["x"], hits["y"])):
            row = epochs[k]
            for key, value in common.items():
                row[key] = value
            ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
            row["name"], row["xc"], row["yc"] = name, x, y
            row["x0"], row["y0"] = ix - half, iy - half
            row["sky_level"] = sky[iy, ix]
            images[k], masks[k] = cut_stamp(injected if is_fake[k] else pixels, mask, ix - half, iy - half, size)
            grids[k] = pad_grid(model.model(x + 1.0, y + 1.0), recipe.psf_grid_size)

            status = 0
            if (masks[k] == bundle.MASK_NOCOVER).any():
                status |= bundle.STATUS_PARTIAL
            if solved is not None:
                row["zp"], row["zp_err"] = (float(v) for v in solved.at(x, y))
                if solved.nstar < recipe.zp_few_stars:
                    row["zp_err"] = np.hypot(row["zp_err"], recipe.zp_few_err_mag)
            if pipe_zp is not None:
                row["zp_pipe"] = float(pipe_zp.at(x, y)[0])
            if not np.isfinite(row["zp"]):
                status |= bundle.STATUS_ZP_FAILED
            good_position = (ast_loss[k] <= recipe.ast_max_loss_mmag if recipe.ast_max_loss_mmag > 0
                             else ast_rms <= recipe.ast_rms_max_px)
            if not good_position:
                status |= bundle.STATUS_AST_POOR
            jj, ii = np.mgrid[:size, :size]
            core = np.hypot(ii + ix - half - x, jj + iy - half - y) <= recipe.core_radius_fwhm * summary["fwhm"]
            if not zpt.good_pixels(masks[k])[core].all():
                status |= bundle.STATUS_MASKED_CORE
            row["status"] = status
        stamps = bundle.StampSet(epochs, images, masks, grids, [wcs_text(header)] * n)
    note["n_stamps"] = n
    return stamps, stars, truth


def empty_stampset(recipe):
    s, m = recipe.stamp_size, recipe.psf_grid_size
    return bundle.StampSet(np.zeros(0, bundle.EPOCH_DTYPE), np.zeros((0, s, s)), np.zeros((0, s, s)),
                           np.zeros((0, m, m)), [])


def targets_digest(targets):
    """Digest of the real targets of a list: names, positions and kinds, in any order.

    Fakes are left out: the fake plan, recorded beside this digest, fixes them. A list with fakes and the same
    list without them therefore agree.
    """
    real = targets[targets["kind"] != "fake"]
    lines = sorted(f"{name},{ra:.9f},{dec:.9f},{kind}"
                   for name, ra, dec, kind in zip(real["name"], real["ra"], real["dec"], real["kind"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def make_identity(recipe, targets, fake_plan=None, detectors=None):
    """Everything that decides what a shard holds, as shard attributes. Compared before a shard is skipped."""
    return {"recipe": recipe.id, "fake_plan": fake_plan.digest if fake_plan is not None else "",
            "targets_digest": targets_digest(targets), "detectors": " ".join(sorted(detectors)) if detectors else "all"}


def shard_identity(path):
    """The attributes of make_identity from an existing shard, or None when there is no readable shard at `path`.

    An attribute that the shard does not have (it was written by an older version) is "unknown".
    """
    import h5py

    try:
        with h5py.File(path, "r") as f:
            if f.attrs.get("schema") != bundle.SCHEMA or f.attrs.get("kind") != "shard":
                return None
            if not all(name in f for name in ("epochs", "image", "mask", "psf_grid", "wcs")) or "recipe" not in f.attrs:
                return None
            return {key: str(f.attrs.get(key, "unknown")) for key in IDENTITY_LABELS}
    except (OSError, KeyError, RuntimeError):
        return None


def truth_identity(path):
    """(recipe id, fake-plan digest) of a truth table, or None when there is no readable one at `path`."""
    try:
        attrs = pd.read_parquet(path, columns=["name"]).attrs
        return attrs["recipe"], attrs["fake_plan"]
    except (OSError, KeyError, ValueError):
        return None


def check_fakes(targets, plan):
    """Refuse fakes that would not be injected as planned: they would pass for blank sky, unnoticed."""
    rows = targets[targets["kind"] == "fake"]
    if plan is None:
        if len(rows):
            raise ValueError(f"the target list holds {len(rows)} fakes but no fake plan was given")
        return
    table = plan.table.set_index("name")
    unknown = rows.loc[~rows["name"].isin(table.index), "name"].tolist()
    if unknown:
        raise ValueError(f"{len(unknown)} fakes are not in the plan {plan.digest}, e.g. {unknown[:3]}")
    planned = table.loc[rows["name"]]
    off = 3600 * tg._separation(rows["ra"], rows["dec"], planned["ra"], planned["dec"])
    if len(rows) and off.max() > 1e-3:
        raise ValueError(f"fakes of the target list lie up to {off.max():.3g} arcsec from their planned position")


def write_parquet(path, table):
    """Write a table to `path` atomically."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        table.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def stage_exposure(exposure, targets, out_path, recipe=None, **options):
    """Stage one exposure into one shard.

    Parameters
    ----------
    exposure : exposure number (resolved with the local inventory) or a mapping with image_path and dq_path
    targets : target table (see campari.decam.targets)
    out_path : shard file to write
    recipe : Recipe, default settings if omitted
    detectors : restrict to these CCD names (for tests)
    tmpdir : node-local scratch space, default $TMPDIR or /tmp
    star_table_path : also write the calibration-star residuals of all CCDs to this parquet file
    cache : decam_cosmology CatalogConeCache to share between exposures
    fake_plan : campari.decam.fakes.FakePlan. Its fakes among the targets are injected into a copy of each CCD and
        their stamps cut from it. Required when the target table holds fakes
    truth_path : parquet file for the truth of the fakes, required with a plan
    progress : called as progress(detpos, ledger entry) when a CCD is finished

    Returns the ledger. CCDs that fail a quality rule are recorded there and left out of the shard. Any other
    failure raises, and no shard is written.
    """
    from astropy.utils.exceptions import AstropyWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AstropyWarning)   # CP headers trigger one on every CCD
        with programs_on_path():
            return _stage_exposure(exposure, targets, out_path, recipe, **options)


def _stage_exposure(exposure, targets, out_path, recipe=None, *, detectors=None, tmpdir=None, star_table_path=None,
                    cache=None, progress=None, fake_plan=None, truth_path=None):
    from decam_cosmology.calibration.passbands import parse_band
    from decam_cosmology.pixels.brighter_fatter import clear_dq_cache

    check_fakes(targets, fake_plan)
    if fake_plan is not None and truth_path is None:
        raise ValueError("staging with a fake plan needs truth_path")
    recipe = recipe or Recipe()
    config = recipe.config()
    cache = cache or make_catalogue_cache()
    if isinstance(exposure, (int, np.integer)):
        table, missing = tg.resolve_exposures([exposure])
        if missing:
            raise FileNotFoundError(f"exposure {exposure}: {missing[int(exposure)]}")
        exposure = table.iloc[0]
    t0 = time.perf_counter()
    ledger = {"ccds": {}, "recipe": recipe.describe()}
    parts, star_tables, truths = [], [], []
    work = pathlib.Path(tempfile.mkdtemp(prefix="smpstage_", dir=tmpdir or os.environ.get("TMPDIR") or "/tmp"))
    old_tempdir, tempfile.tempdir = tempfile.tempdir, str(work)   # PSFEx working files of the package
    try:
        image, stem = link_exposure(exposure["image_path"], exposure["dq_path"], work / "exposure")
        primary, ccds, excluded = find_ccds(image, targets, recipe.excluded_detectors)
        expnum, band = int(primary["EXPNUM"]), parse_band(str(primary["FILTER"]))
        if "expnum" in exposure and int(exposure["expnum"]) != expnum:
            raise ValueError(f"{exposure['image_path']} is exposure {expnum}, not {exposure['expnum']}")
        for _, detpos, _, n in excluded:
            ledger["ccds"][detpos] = {"status": "excluded_detector", "n_targets": n}
        if detectors is not None:
            ccds = [c for c in ccds if c[1] in detectors]
        if len(ccds) >= PRELOAD_MIN_CCDS:
            t1 = time.perf_counter()
            preload_catalogues(primary, band, float(primary["MJD-OBS"]), config, recipe, cache)
            ledger["preload_seconds"] = round(time.perf_counter() - t1, 1)
        for ext, detpos, ccdnum, n in ccds:
            note, timer = {"status": "ok", "n_targets": n}, Timer()
            ledger["ccds"][detpos] = note
            ccd_work = work / detpos
            ccd_work.mkdir()
            try:
                stamps, stars, truth = stage_ccd(image, stem, ext, detpos, primary, targets, ccd_work, recipe, config,
                                                 cache, note, timer, fake_plan)
                parts.append(stamps)
                star_tables.append(stars)
                truths.append(truth)
            except CCDRefused as exc:
                note.update(status=exc.status, reason=str(exc)[:300])
            except Exception:
                note["status"] = "error"
                raise
            finally:
                note["seconds"] = dict(timer)
                clear_dq_cache()       # its open file keeps every mask it has read, 30 MB per CCD
                shutil.rmtree(ccd_work, ignore_errors=True)
                if progress is not None and sys.exc_info()[0] not in (SystemExit, KeyboardInterrupt):
                    progress(detpos, note)
        ledger["seconds"] = round(time.perf_counter() - t0, 1)
        parts = [p for p in parts if len(p)]
        stamps = bundle.StampSet.concatenate(parts) if parts else empty_stampset(recipe)
        if star_table_path is not None:
            filled = [s for s in star_tables if len(s)]
            if filled:
                write_parquet(star_table_path,
                              pd.concat(filled, ignore_index=True).assign(expnum=expnum, band=band))
        if fake_plan is not None:
            # Before the shard: a shard with fakes never exists without their truth.
            truth = pd.concat([inject.truth_table([]).assign(detpos="", band="", mjd=np.nan), *truths],
                              ignore_index=True)
            truth.attrs = {"recipe": recipe.id, "fake_plan": fake_plan.digest, "expnum": expnum}
            write_parquet(truth_path, truth)
        # The fit stage checks its own PSF mode, fit radius and mask rule against these attributes.
        bundle.write_stampset(out_path, stamps, "shard", expnum=expnum, band=band,
                              **make_identity(recipe, targets, fake_plan, detectors),
                              stamp_mode=recipe.stamp_mode, r_fit=float(recipe.r_fit),
                              ignored_dq_codes=list(zpt.IGNORED_CODES),
                              ledger=json.loads(json.dumps(ledger, default=float)),
                              **program_versions(str(config.paths.sfft_root)))
    finally:
        tempfile.tempdir = old_tempdir
        clear_dq_cache()
        shutil.rmtree(work, ignore_errors=True)
    return ledger


@contextmanager
def clean_exit_on_sigterm():
    """Turn SIGTERM (sent by SLURM at the time limit) into SystemExit, so that temporary files are removed.

    Python acts on the signal when the running external program or numpy call returns, a few seconds at most.
    """
    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # do not interrupt the clean-up
        print("SIGTERM: stopping, unfinished exposure discarded", file=sys.stderr, flush=True)
        raise SystemExit(128 + signum)

    before = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.staging", description=__doc__.split("\n")[0])
    parser.add_argument("--exposures", required=True, help="exposure list (CSV)")
    parser.add_argument("--targets", required=True, help="target list (CSV)")
    parser.add_argument("--out-dir", required=True, help="directory for shard_<expnum>.h5")
    parser.add_argument("--expnum", type=int, nargs="+", help="only these exposures of the list")
    parser.add_argument("--catalogue-cache", help="directory where processes share the reference-catalogue cones")
    parser.add_argument("--detectors", nargs="+", metavar="CCD", help="only these CCDs, e.g. N10 S20 (for tests)")
    parser.add_argument("--recipe", help="YAML file overriding Recipe fields")
    parser.add_argument("--fake-plan", help="directory written by campari.decam.fakes: inject its fakes")
    parser.add_argument("--tmpdir", help="node-local scratch space (default $TMPDIR or /tmp)")
    parser.add_argument("--overwrite", action="store_true", help="redo every exposure whose shard exists")
    parser.add_argument("--restage-mismatched", action="store_true",
                        help="redo exposures whose shard has another recipe, target list, fake plan or CCD selection")
    args = parser.parse_args(argv)

    recipe = Recipe.from_yaml(args.recipe) if args.recipe else Recipe()
    targets = tg.read_targets(args.targets)
    plan = fakes.read_plan(args.fake_plan) if args.fake_plan else None
    try:
        check_fakes(targets, plan)
        lost = 0 if plan is None else len(plan.table) - (targets["kind"] == "fake").sum()
        if lost:
            raise ValueError(f"{lost} fakes of the plan are not in the target list")
    except ValueError as exc:
        parser.error(f"{args.targets}: {exc}")
    exposures = tg.read_exposures(args.exposures)
    if args.expnum:
        unknown = sorted(set(args.expnum) - set(exposures["expnum"]))
        if unknown:
            parser.error(f"not in {args.exposures}: {unknown}")
        exposures = exposures[exposures["expnum"].isin(args.expnum)]
    out_dir = pathlib.Path(args.out_dir)
    with clean_exit_on_sigterm():
        return run(exposures, targets, out_dir, recipe, args, plan)


def run(exposures, targets, out_dir, recipe, args, plan=None):
    """Stage every exposure of a table; returns the exit code of the command line.

    0: every exposure has a shard of this recipe, target list, fake plan and CCD selection. EXIT_FAILED: at least
    one exposure failed. EXIT_MISMATCH: none failed, but shards that differ in one of these were left alone.
    """
    def progress(detpos, note):
        seconds = sum(note["seconds"].values())
        print(f"  {detpos:<4} {note['status']:<18} {seconds:6.1f} s {note.get('n_stamps', 0):5d} stamps"
              f"{'  ' + note['reason'] if 'reason' in note else ''}", flush=True)

    print(f"recipe {recipe.id}: {len(exposures)} exposures, {len(targets)} targets", flush=True)

    if plan is not None:
        print(f"fake plan {plan.digest}: {len(plan.table)} fakes", flush=True)
    wanted = make_identity(recipe, targets, plan, args.detectors)
    cache = make_catalogue_cache(args.catalogue_cache)
    failed, mismatched = [], []
    for _, exposure in exposures.iterrows():
        expnum = int(exposure["expnum"])
        shard = out_dir / f"shard_{expnum}.h5"
        truth = out_dir / "fakes" / f"faketruth_{expnum}.parquet"
        if shard.exists() and not args.overwrite:
            found = shard_identity(shard)
            differs = [] if found is None else [key for key in wanted if found[key] != wanted[key]]
            if found is None:
                print(f"{expnum}: existing shard is unreadable, staging again", flush=True)
            elif differs:
                what = ", ".join(f"{IDENTITY_LABELS[key]} {found[key] or 'none'} instead of {wanted[key] or 'none'}"
                                 for key in differs)
                if not args.restage_mismatched:
                    mismatched.append(expnum)
                    print(f"{expnum}: {IDENTITY_LABELS[differs[0]].upper()} MISMATCH, shard left alone: {what}",
                          flush=True)
                    continue
                print(f"{expnum}: staging again: {what}", flush=True)
            elif plan is not None and truth_identity(truth) != (wanted["recipe"], wanted["fake_plan"]):
                print(f"{expnum}: truth of the fakes is missing, staging again", flush=True)
            else:
                print(f"{expnum}: shard exists, skipped", flush=True)
                continue
        print(f"{expnum}: started", flush=True)
        try:
            ledger = stage_exposure(exposure, targets, shard, recipe, tmpdir=args.tmpdir, detectors=args.detectors,
                                    progress=progress, cache=cache, fake_plan=plan,
                                    truth_path=truth if plan is not None else None,
                                    star_table_path=out_dir / "zpstars" / f"zpstars_{expnum}.parquet")
        except Exception:
            failed.append(expnum)
            print(f"{expnum}: FAILED\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            continue
        if plan is None:
            truth.unlink(missing_ok=True)      # of a shard with fakes that was just replaced
        ccds = ledger["ccds"].values()
        n_ok = sum(c["status"] == "ok" for c in ccds)
        n_stamps = sum(c.get("n_stamps", 0) for c in ccds)
        print(f"{expnum}: {n_ok}/{len(ccds)} CCDs, {n_stamps} stamps, {ledger['seconds']:.0f} s", flush=True)
    if failed:
        print(f"{len(failed)} exposures failed: {failed}", file=sys.stderr)
    if mismatched:
        print(f"{len(mismatched)} shards do not match this run (use --restage-mismatched to redo them): {mismatched}",
              file=sys.stderr)
    return EXIT_FAILED if failed else EXIT_MISMATCH if mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
