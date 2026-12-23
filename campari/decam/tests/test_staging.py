import dataclasses
import json
import signal
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import bundle, fakes, staging
from campari.decam import inject as inject_module
from campari.decam import targets as tg
from campari.decam import zeropoint as zpt
from campari.decam.tests.test_targets import ccd_header, target_table
from campari.decam.tests.test_zeropoint import inject, write_psf

SIZE, SKY, SIGMA, GAIN, ZP, MJD = 1024, 600.0, 12.0, 4.0, 30.5, 57249.39
OFFSET = np.array([2.3, -1.6])     # error of the synthetic CP astrometry, pixels
STEM = "c4d_150815_092556_ooi_r_v1"


# ----------------------------------------------------------------------------------------------------
# Pieces
# ----------------------------------------------------------------------------------------------------
def test_recipe_id_is_stable_and_sensitive():
    assert staging.Recipe().id == staging.Recipe().id
    ids = {staging.Recipe().id, staging.Recipe(r_fit=12.0).id, staging.Recipe(reference_order="delve-ps1").id,
           staging.Recipe(stamp_mode="clip").id}
    assert len(ids) == 4
    with pytest.raises(ValueError):
        staging.Recipe(stamp_size=64)


def test_later_options_leave_the_default_id_alone():
    """Shards made before these options existed must stay valid: at their defaults they are not in the recipe."""
    default = staging.Recipe().describe()
    assert not set(staging.LATER_OPTIONS) & set(default)
    assert staging.Recipe(ast_max_loss_mmag=0.0, zp_few_stars=0, zp_few_err_mag=0.0).id == staging.Recipe().id
    changed = {staging.Recipe(ast_max_loss_mmag=5.0).id, staging.Recipe(zp_few_stars=15).id,
               staging.Recipe(zp_few_err_mag=0.01).id, staging.Recipe().id}
    assert len(changed) == 4
    # The keys of the recipe behind the DES pilot, SMPSTAGE1_d48cada92778.
    assert set(default) == {
        "stamp_size", "stamp_mode", "r_fit", "psf_grid_size", "reference_order", "gaia_release", "gaia_g_max",
        "sky_back_size", "excluded_detectors", "ast_rms_max_px", "core_radius_fwhm", "psf_min_stars",
        "psf_degree2_stars", "psf_degree1_stars", "psf_adapt_fwhm_px", "detect_thresh", "detect_minarea",
        "deblend_mincont", "staging_version", "package", "package_digest", "calver", "bf", "sky_cp_mask", "dq_table",
        "dq_desdm_star", "dq_v40", "dq_refuse", "dq_ignored", "zp_floor"}


def test_recipe_ignores_pipeline_environment_variables(monkeypatch):
    before = staging.Recipe().id
    monkeypatch.setenv("FPSF_PHOT_STAMP", "clip")
    monkeypatch.setenv("CAL_REFERENCE_ORDER", "delve-ps1")
    assert staging.Recipe().id == before


def test_package_digest_follows_code_and_data(tmp_path):
    def build(name, code="x = 1", data="{}", extra=()):
        root = tmp_path / name
        (root / "data").mkdir(parents=True)
        (root / "__pycache__").mkdir()
        (root / "a.py").write_text(code)
        (root / "data" / "t.json").write_text(data)
        for path in extra:
            (root / path).write_text("noise")
        return staging.package_digest(str(root))

    base = build("p0")
    assert build("p1") == base
    assert build("p2", extra=["__pycache__/a.pyc", "notes.txt"]) == base
    assert len({base, build("p3", code="x = 2"), build("p4", data="[]"), build("p5", extra=["b.py"])}) == 4


def test_recipe_id_follows_the_package_state(monkeypatch):
    before = staging.Recipe()
    assert len(before.describe()["package_digest"]) == 64
    old = before.id
    monkeypatch.setattr(staging, "package_digest", lambda root: "edited")
    assert staging.Recipe().id != old


def test_recipe_from_yaml(tmp_path):
    (tmp_path / "r.yaml").write_text("stamp_size: 45\nexcluded_detectors: [S7, N30]\n")
    recipe = staging.Recipe.from_yaml(tmp_path / "r.yaml")
    assert recipe.stamp_size == 45 and recipe.excluded_detectors == ("S7", "N30")
    (tmp_path / "bad.yaml").write_text("stampsize: 45\n")
    with pytest.raises(ValueError):
        staging.Recipe.from_yaml(tmp_path / "bad.yaml")


def test_cut_stamp_indexing_and_edges():
    image = np.arange(200.0 * 100).reshape(200, 100)
    image[60, 50] = np.nan
    mask = np.zeros(image.shape, int)
    mask[61, 52] = 5
    pix, flag = staging.cut_stamp(image, mask, 45, 55, 11)
    assert pix[3, 2] == image[58, 47]
    assert flag[6, 7] == 5 and flag[5, 5] == 2 and pix[5, 5] == 0
    pix, flag = staging.cut_stamp(image, mask, -4, 195, 11)
    assert (flag[:, :4] == bundle.MASK_NOCOVER).all() and (flag[5:] == bundle.MASK_NOCOVER).all()
    assert (flag[:5, 4:] == 0).all() and pix[0, 4] == image[195, 0]


@pytest.mark.parametrize("size,fwhm,fits_in", [(51, 4.5, True), (81, 9.0, True), (101, 12.5, False)])
def test_resized_grid_renders_the_same_stamp(tmp_path, size, fwhm, fits_in):
    model = write_psf(tmp_path / "t.psf", fwhm=fwhm, size=size)
    assert staging.grid_fits(size, model, 65, "trunc2.5") == fits_in
    assert staging.grid_fits(size, model, 65, "clip") == (size <= 65)
    if not fits_in:
        return
    x, y = 703.3, 1208.9
    grid = staging.pad_grid(model.model(x + 1, y + 1), 65)
    assert grid.shape == (65, 65)
    small = as_model(grid, model.sampling, model.fwhm)
    image = np.zeros((1300, 800))
    inject(image, model, [x], [y], [1.0])
    inject(image, small, [x], [y], [-1.0])
    assert np.abs(image).max() < 1e-7


def as_model(grid, sampling, fwhm):
    grid = np.asarray(grid, float)
    return types.SimpleNamespace(cube=grid[None], degree=0, sampling=float(sampling), fwhm=float(fwhm),
                                 path="grid", model=lambda x, y: grid)


def test_wcs_text_keeps_the_projection():
    header = ccd_header()
    header["SATURATE"] = 4e4
    text = staging.wcs_text(header)
    back = fits.Header.fromstring(text)
    assert "SATURATE" not in back and back["PV1_7"] == header["PV1_7"]
    a, b = (tg.as_wcs(h).all_pix2world(100.0, 200.0, 0) for h in (header, back))
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_link_exposure_pairs_image_and_mask(tmp_path):
    im, dq = tmp_path / f"aaa_{STEM}.fits.fz", tmp_path / f"bbb_{STEM.replace('ooi', 'ood')}.fits.fz"
    im.write_text("i"), dq.write_text("d")
    image, stem = staging.link_exposure(im, dq, tmp_path / "w")
    assert stem == STEM
    from decam_cosmology.pixels.brighter_fatter import dq_path_of
    assert dq_path_of(image) is not None
    with pytest.raises(FileNotFoundError):
        staging.link_exposure(im, tmp_path / "none", tmp_path / "w2")


@pytest.mark.parametrize("ra,dec", [("02:51:16.50", "-00:00:02.7"), (42.81875, -0.00075)])
def test_catalogues_are_preloaded_around_a_rounded_centre(monkeypatch, ra, dec):
    from decam_cosmology.calibration import catalogs

    asked = []
    monkeypatch.setattr(catalogs, "references", lambda *args, **kwargs: asked.append(args))
    monkeypatch.setattr(staging, "load_gaia", lambda *args: asked.append(args))
    recipe = staging.Recipe()
    staging.preload_catalogues({"RA": ra, "DEC": dec}, "r", MJD, recipe.config(), recipe, None)
    assert [a[:3] for a in asked] == [(42.8, 0.0, staging.PRELOAD_RADIUS)] * 2


def star_catalogue(fwhm, n=80):
    """Detections of n isolated, bright stars of the given FWHM, and the matching standards."""
    rng = np.random.default_rng(1)
    x, y = 100.0 * (np.arange(n) % 10) + 50, 100.0 * (np.arange(n) // 10) + 50
    ra, dec = 42.0 + x * 7.3e-5, y * 7.3e-5
    table = {"X_IMAGE": x, "Y_IMAGE": y, "XWIN_WORLD": ra, "YWIN_WORLD": dec, "FLAGS": np.zeros(n, int),
             "MASKED": np.zeros(n, bool), "SNR_WIN": np.full(n, 100.0), "ELLIPTICITY": np.full(n, 0.05),
             "FWHM_IMAGE": fwhm * rng.normal(1, 0.05, n)}
    return table, {"DES_Y6": pd.DataFrame({"ra": ra, "dec": dec, "mag": 18.0})}


@pytest.mark.parametrize("fwhm,adapted", [(4.5, False), (7.4, False), (9.7, True), (12.0, True)])
def test_psf_stars_in_broad_seeing_are_not_clipped(fwhm, adapted):
    rows, _, _, limits, used_adapted = staging.pick_psf_stars(*star_catalogue(fwhm), staging.Recipe())
    assert used_adapted == adapted and len(rows) == 80 and limits[1] > 1.2 * fwhm


def test_psf_training_falls_back_to_adapted_cuts(monkeypatch, tmp_path):
    table, refs = star_catalogue(4.5)
    tried, vignettes = [], []

    def fit(ldac, table, selection, work, recipe):
        tried.append(selection[4])
        if not selection[4]:
            raise staging.CCDRefused("psf_failed", "no star accepted")
        return "model", "path", {}

    monkeypatch.setattr(staging, "refuse_broad_psf", lambda *args: None)
    monkeypatch.setattr(staging, "fit_psf", fit)
    monkeypatch.setattr(staging, "detect_sources", lambda *args: vignettes.append(args[3]) or ("new", None))
    model, _, _, selection = staging.train_psf("im", "ldac", 55, table, refs, tmp_path, staging.Recipe(), "sfft")
    assert tried == [False, True] and model == "model" and selection[4] and not vignettes
    (tmp_path / "b").mkdir()
    staging.train_psf("im", "ldac", 55, star_catalogue(9.0)[0], refs, tmp_path / "b", staging.Recipe(), "sfft")
    assert len(vignettes) == 1 and vignettes[0] >= 76        # small cut-outs are made again


def test_broad_psf_is_refused_before_the_full_fit(monkeypatch, tmp_path):
    from decam_cosmology.calibration import psf

    built = []

    def build(fwhm):
        def build_psf(catalogue, output, **options):
            built.append(options["degree"])
            write_psf(output, fwhm=fwhm)
            return output
        return build_psf

    def full_fit(*args):
        built.append("full")
        return "model", "path", {}

    monkeypatch.setattr(staging, "training_set", lambda ldac, rows, path: path)
    monkeypatch.setattr(staging, "find_executable", lambda *names: "psfex")
    monkeypatch.setattr(staging, "fit_psf", full_fit)
    monkeypatch.setattr(staging, "detect_sources", lambda *args: ("new", None))
    for k, (stellar, psf_fwhm, expected) in enumerate([(15.0, 15.2, [0, 0]), (12.5, 11.0, [0, "full"]),
                                                       (4.5, 5.0, ["full"])]):
        built.clear()
        monkeypatch.setattr(psf, "build_psf", build(psf_fwhm))
        (tmp_path / str(k)).mkdir()
        args = ("im", "ldac", 55, *star_catalogue(stellar), tmp_path / str(k), staging.Recipe(), "sfft")
        if "full" in expected:
            staging.train_psf(*args)
        else:
            with pytest.raises(staging.CCDRefused, match="PSF_FWHM 15.2") as stop:
                staging.train_psf(*args)
            assert stop.value.status == "psf_too_broad"
            expected = [0]                      # the adapted cuts were in use already: no second attempt
        assert built == expected


def registration_case(rng, n, jitter, snr=30.0, fwhm=4.5):
    """Detections of n stars that lie off their Gaia positions by atmospheric jitter and centroid noise."""
    header = ccd_header()
    x, y = rng.uniform(20, 2020, n), rng.uniform(20, 4070, n)
    ra, dec = tg.as_wcs(header).all_pix2world(x, y, 1)
    snr = np.full(n, snr) * rng.uniform(1, 5, n)
    noise = staging.RegistrationError.CENTROID_NOISE * fwhm / snr
    table = {"XWIN_IMAGE": x + rng.normal(0, jitter, n) + rng.normal(0, noise),
             "YWIN_IMAGE": y + rng.normal(0, jitter, n) + rng.normal(0, noise), "FLAGS": np.zeros(n, int),
             "SNR_WIN": snr, "ELONGATION": np.full(n, 1.05), "FWHM_IMAGE": np.full(n, fwhm)}
    return header, table, pd.DataFrame({"ra": ra, "dec": dec})


@pytest.mark.parametrize("n,jitter", [(300, 0.0), (300, 0.1), (300, 0.25), (12, 0.1)])
def test_registration_error_separates_jitter_from_centroid_noise(n, jitter):
    rng = np.random.default_rng(4)
    found = []
    for _ in range(3 if n > 100 else 60):
        header, table, gaia = registration_case(rng, n, jitter)
        error = staging.RegistrationError.measure(header, table, gaia, None, "shift")
        found.append(error.coherent**2)
        assert error.n > 0.9 * n
    # The scatter around the true position still holds the 2 parameters that are corrected for.
    assert abs(np.mean(found) - 2 * jitter**2) < 0.15 * 2 * jitter**2 + 2e-4


def test_registration_error_grows_away_from_the_stars():
    rng = np.random.default_rng(5)
    header, table, gaia = registration_case(rng, 40, 0.1)
    affine = staging.RegistrationError.measure(header, table, gaia, None, "affine")
    centre, corner = affine.at([1023, 0], [2047, 0])
    assert affine.coherent < centre < corner
    shift = staging.RegistrationError.measure(header, table, gaia, None, "shift")
    np.testing.assert_allclose(shift.at([1023, 0], [2047, 0]),
                               np.sqrt(shift.coherent**2 + shift.scatter**2 / shift.n))
    assert staging.RegistrationError.measure(header, table, gaia.iloc[:3], None, "shift") is None
    # 0.3 px in 4.5 px seeing: 1085.7 * 0.09 / (4 * 1.911^2) mmag
    assert abs(staging.flux_loss_mmag(0.3, 4.5) - 6.69) < 0.01


def test_registration_failures(monkeypatch):
    """Too few stars refuse the CCD; any other error of the package stops the exposure."""
    from decam_cosmology.calibration import astrometry

    config, gaia = staging.Recipe().config(), pd.DataFrame({"ra": [1.0], "dec": [1.0]})

    def failing(message):
        def register(*args, **kwargs):
            raise ValueError(message)
        return register

    for message in ("Only 7 matched stars after 3-sigma clipping (need 8)", "Only 3 matched reference stars (need 8)"):
        monkeypatch.setattr(astrometry, "register_ccd_catalog", failing(message))
        with pytest.raises(staging.CCDRefused, match=message.split("(")[0]) as stop:
            staging.register(None, None, gaia, None, None, config)
        assert stop.value.status == "astrometry_failed"
    monkeypatch.setattr(astrometry, "register_ccd_catalog", failing("operands could not be broadcast together"))
    with pytest.raises(ValueError, match="broadcast"):
        staging.register(None, None, gaia, None, None, config)


def test_pysex_loads_without_the_sfft_package():
    from decam_cosmology.config import DataPaths

    root = DataPaths.from_env().sfft_root
    if not root.is_dir():
        pytest.skip(f"no sfft checkout at {root}")
    assert callable(staging.load_pysex(root).PS)
    from sfft.utils.pyAstroMatic.PYSEx import PY_SEx    # the package's own import statement
    assert PY_SEx is staging.load_pysex(root)


# ----------------------------------------------------------------------------------------------------
# A synthetic exposure through the whole stage
# ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def exposure(tmp_path_factory):
    """Raw image and mask of an exposure with two CCDs of known stars; the second is mostly saturated."""
    try:
        staging.find_executable("sex")
        staging.find_executable("psfex")
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    path = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(11)
    model = write_psf(path / "true.psf")
    header = ccd_header(nx=SIZE, ny=SIZE)
    x, y = (g.ravel() + rng.uniform(-3, 3, g.size) for g in np.meshgrid(np.arange(60, 1000, 95),
                                                                        np.arange(60, 1000, 95)))
    mag = rng.uniform(18.0, 20.5, len(x))
    signal = np.zeros((SIZE, SIZE))
    inject(signal, model, x, y, 10 ** (-0.4 * (mag - ZP)))
    image = rng.poisson((signal + SKY) * GAIN) / GAIN + rng.normal(0, 1, signal.shape)
    ra, dec = tg.as_wcs(header).all_pix2world(x, y, 0)

    raw = header.copy()
    raw["CRPIX1"] -= OFFSET[0]
    raw["CRPIX2"] -= OFFSET[1]
    for amp in "AB":
        raw["GAIN" + amp], raw["RDNOISE" + amp], raw["SATURAT" + amp] = GAIN, 6.0, 40000.0
    raw["SATURATE"], raw["FWHM"] = 40000.0, 4.5
    primary = fits.Header()
    for key, value in {"EXPNUM": 463867, "PLVER": "V3.9.2", "PLPROCID": "abc", "PROPID": "2012B-0001",
                       "FILTER": "r DECam SDSS c0002 6415.0 1480.0", "EXPTIME": 150.0, "AIRMASS": 1.17,
                       "MJD-OBS": MJD, "DATE-OBS": "2015-08-15T09:22:34", "PROCTYPE": "InstCal"}.items():
        primary[key] = value
    dq = np.zeros((SIZE, SIZE), np.int16)
    dq[500:503, 700:720] = 1

    def write(name, prodtype, arrays):
        head = primary.copy()
        head["PRODTYPE"] = prodtype
        hdus = [fits.PrimaryHDU(header=head)]
        for (detpos, ccdnum, ra0), data in arrays:
            h = raw.copy()
            h["DETPOS"], h["CCDNUM"], h["CRVAL1"] = detpos, ccdnum, ra0
            hdus.append(fits.ImageHDU(data, h, name=detpos))
        fits.HDUList(hdus).writeto(path / name, output_verify="silentfix")
        return path / name

    ccds = [("N10", 41, 42.6), ("N11", 42, 43.6), ("S7", 31, 44.6)]
    refused = np.full((SIZE, SIZE), 3, np.int16)
    im = write(f"0a_{STEM}.fits.fz", "image", [(c, image.astype(np.float32)) for c in ccds])
    mask = write(f"0b_{STEM.replace('ooi', 'ood')}.fits.fz", "dqmask", list(zip(ccds, [dq, refused, dq])))

    sn_x, sn_y = np.array([512.3, 710.0, 5.0]), np.array([480.6, 501.0, 600.0])
    sn_ra, sn_dec = tg.as_wcs(header).all_pix2world(sn_x, sn_y, 0)
    targets = pd.concat([target_table(np.r_[sn_ra, 43.6, 44.6], np.r_[sn_dec, -0.25, -0.25]),
                         pd.DataFrame({"name": [f"star{i}" for i in range(len(x))], "ra": ra, "dec": dec,
                                       "kind": "star", "field": "S1"})], ignore_index=True)
    refs = pd.DataFrame({"id": [str(i) for i in range(len(x))], "ra": ra, "dec": dec, "mag": mag, "emag": 0.003,
                         "survey": "DES_Y6", "color": 0.5, "gi": 1.0, "fnu": 0.0})
    return {"image_path": str(im), "dq_path": str(mask), "expnum": 463867, "targets": targets, "refs": refs,
            "sn_xy": (sn_x, sn_y), "x": x, "y": y}


@pytest.fixture
def catalogues(exposure, monkeypatch):
    """Replace the reference catalogues on disk by the injected stars."""
    from decam_cosmology.calibration import catalogs, recalibrate

    refs = {"DES_Y6": exposure["refs"]}
    n = len(exposure["refs"])
    # Gaia lists positions years before the exposure: only the propagated ones agree with the image.
    pm, ref_epoch = 400.0, 2017.5
    drift = pm / 3.6e6 * (float(catalogs.mjd_to_julian_year(MJD)) - ref_epoch)
    gaia = pd.DataFrame({"ra": exposure["refs"]["ra"], "dec": exposure["refs"]["dec"] - drift, "pmra": 0.0,
                         "pmdec": pm, "ref_epoch": ref_epoch, "phot_g_mean_mag": 18.0, "ruwe": 1.0,
                         "astrometric_params": 31, "classprob_dsc_combmod_quasar": 0.0,
                         "classprob_dsc_combmod_galaxy": 0.0}, index=range(n))
    monkeypatch.setattr(catalogs, "read_cone", lambda *a, **k: gaia.copy())
    monkeypatch.setattr(catalogs, "references", lambda *a, **k: refs)
    monkeypatch.setattr(recalibrate, "references", lambda *a, **k: refs)


def test_stage_exposure(exposure, catalogues, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ledger = staging.stage_exposure(exposure, exposure["targets"], tmp_path / "shard_463867.h5", tmpdir=scratch,
                                    star_table_path=tmp_path / "stars.parquet")
    assert ledger["ccds"]["N10"]["status"] == "ok"
    assert ledger["ccds"]["N11"]["status"] == "mask_refused"
    assert ledger["ccds"]["S7"]["status"] == "excluded_detector"
    assert not list(scratch.iterdir())            # nothing left behind

    shard = bundle.read_stampset(tmp_path / "shard_463867.h5")
    assert shard.attrs["kind"] == "shard" and shard.attrs["recipe"] == staging.Recipe().id
    assert json.loads(shard.attrs["ledger"])["ccds"]["N10"]["sky_mesh"] == ledger["ccds"]["N10"]["sky_mesh"]
    assert "2." in shard.attrs["sextractor_version"] and "PSFEx" in shard.attrs["psfex_version"]
    assert len(shard.attrs["pysex_sha256"]) == 64
    assert shard.attrs["stamp_mode"] == "trunc2.5" and shard.attrs["r_fit"] == 13.0
    assert json.loads(shard.attrs["ignored_dq_codes"]) == list(zpt.IGNORED_CODES)
    ep = shard.epochs
    assert set(ep["detpos"]) == {b"N10"} and set(ep["expnum"]) == {463867} and set(ep["band"]) == {b"r"}
    assert (ep["night"] == int(np.floor(MJD - 0.5))).all() and (ep["plver"] == b"V3.9.2").all()

    # Registration removed the offset of the CP astrometry and used proper motions.
    sn = {n: ep[ep["name"] == n.encode()][0] for n in ("00000", "00001", "00002")}
    for k in range(3):
        row = sn[f"{k:05d}"]
        assert abs(row["xc"] - exposure["sn_xy"][0][k]) < 0.03 and abs(row["yc"] - exposure["sn_xy"][1][k]) < 0.03
        assert abs(row["xc"] - row["x0"] - 32) <= 0.5 and abs(row["yc"] - row["y0"] - 32) <= 0.5
    assert sn["00000"]["status"] == 0
    assert sn["00001"]["status"] == bundle.STATUS_MASKED_CORE
    assert sn["00002"]["status"] == bundle.STATUS_PARTIAL
    np.testing.assert_allclose(ep["sky_level"], SKY, atol=3)
    np.testing.assert_allclose(ep["sky_sigma"], np.sqrt(SKY / GAIN + 1), rtol=0.03)
    assert (np.abs(ep["zp"] - ZP) < 0.01).all() and (ep["zp_err"] < 0.005).all()

    # Stars measured from their own stamps, with the stored grid, come out at their catalogue magnitudes.
    delta = []
    for k in np.flatnonzero(np.char.startswith(ep["name"], b"star")):
        if ep["status"][k]:
            continue
        model = as_model(shard.psf_grid[k], ep["psf_samp"][k], ep["psf_fwhm"][k])
        fit = zpt.measure_stars(shard.image[k], shard.mask[k], model, ep["xc"][k] - ep["x0"][k],
                                ep["yc"][k] - ep["y0"][k], ep["sky_sigma"][k], ep["gain"][k])
        star = int(ep["name"][k][4:])
        delta.append(-2.5 * np.log10(fit["flux"][0]) + ep["zp"][k] - exposure["refs"]["mag"][star])
    assert len(delta) > 60 and abs(np.median(delta)) < 0.004

    stars = pd.read_parquet(tmp_path / "stars.parquet")
    assert {"residual", "gi", "x", "y", "ref_mag"} <= set(stars.columns) and (stars["pos_source"] == "GAIA").all()

    names = {n: (0.0, 0.0) for n in exposure["targets"]["name"]}
    written = bundle.merge_shards([tmp_path / "shard_463867.h5"], tmp_path / "bundles", names)
    assert len(written) == len(shard)
    merged = bundle.read_stampset(written["00000"]).attrs
    assert merged["stamp_mode"] == "trunc2.5" and merged["recipe"] == staging.Recipe().id


def test_failed_registration_costs_one_ccd(exposure, catalogues, tmp_path, monkeypatch):
    from decam_cosmology.calibration import astrometry

    def fit_transform(*args, **kwargs):
        raise ValueError("Only 7 matched stars after 3-sigma clipping (need 8)")

    # Every fit inside the package fails; the one after its wide search is not caught there.
    monkeypatch.setattr(astrometry, "fit_transform", fit_transform)
    ledger = staging.stage_exposure(exposure, exposure["targets"], tmp_path / "s.h5", tmpdir=tmp_path)
    assert ledger["ccds"]["N10"]["status"] == "astrometry_failed"
    assert "Only 7 matched stars" in ledger["ccds"]["N10"]["reason"]
    assert ledger["ccds"]["N11"]["status"] == "mask_refused"      # the exposure went on
    assert len(bundle.read_stampset(tmp_path / "s.h5")) == 0


def test_position_error_and_few_star_options(exposure, catalogues, tmp_path):
    def stage(name, **options):
        ledger = staging.stage_exposure(exposure, exposure["targets"], tmp_path / name, staging.Recipe(**options),
                                        tmpdir=tmp_path, detectors=["N10"])
        return ledger["ccds"]["N10"], bundle.read_stampset(tmp_path / name).epochs

    note, plain = stage("a.h5")
    assert note["ast_matched"] > 60 and note["ast_coherent"] < 0.1 and 0 < note["ast_loss_mmag"] < 1
    assert not (plain["status"] & bundle.STATUS_AST_POOR).any()
    loose, epochs = stage("b.h5", ast_max_loss_mmag=5.0, ast_rms_max_px=1e-6)      # the pixel limit is not used
    assert not (epochs["status"] & bundle.STATUS_AST_POOR).any()
    assert len(loose["ast_error_px"]) == len(epochs)
    _, epochs = stage("c.h5", ast_max_loss_mmag=1e-6, zp_few_stars=1000, zp_few_err_mag=0.02)
    assert (epochs["status"] & bundle.STATUS_AST_POOR).all()
    np.testing.assert_allclose(epochs["zp_err"], np.hypot(plain["zp_err"], 0.02))
    np.testing.assert_array_equal(epochs["zp"], plain["zp"])


def test_unknown_mask_version_refuses_the_ccd(exposure, catalogues, tmp_path, monkeypatch):
    from decam_cosmology.pixels import masks

    def unknown(plver):
        raise masks.UnknownMaskConvention(f"Mask version {plver!r} is neither")

    monkeypatch.setattr(masks, "mask_convention", unknown)
    ledger = staging.stage_exposure(exposure, exposure["targets"], tmp_path / "s.h5", tmpdir=tmp_path,
                                    detectors=["N10"])
    assert ledger["ccds"]["N10"]["status"] == "no_mask" and "Mask version" in ledger["ccds"]["N10"]["reason"]


def test_incomplete_catalogue_stops_the_exposure(exposure, catalogues, tmp_path, monkeypatch):
    from decam_cosmology.calibration import catalogs

    def missing(*args, **kwargs):
        raise catalogs.CalibrationUnavailable("Incomplete local catalog; missing x.parquet")

    monkeypatch.setattr(catalogs, "references", missing)
    with pytest.raises(catalogs.CalibrationUnavailable):
        staging.stage_exposure(exposure, exposure["targets"], tmp_path / "s.h5", tmpdir=tmp_path, detectors=["N10"])
    assert not (tmp_path / "s.h5").exists()


def test_zeropoint_failure_keeps_the_stamps(exposure, catalogues, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise zpt.ZeropointFailed("too few standards")

    monkeypatch.setattr(zpt, "solve_zeropoint", fail)
    ledger = staging.stage_exposure(exposure, exposure["targets"], tmp_path / "s.h5", detectors=["N10"],
                                    tmpdir=tmp_path)
    shard = bundle.read_stampset(tmp_path / "s.h5")
    assert "too few" in ledger["ccds"]["N10"]["zp_error"]
    assert len(shard) and np.isnan(shard.epochs["zp"]).all()
    assert (shard.epochs["status"] & bundle.STATUS_ZP_FAILED).all()


def test_exposure_without_usable_ccd_gives_an_empty_shard(exposure, catalogues, tmp_path):
    staging.stage_exposure(exposure, exposure["targets"], tmp_path / "s.h5", detectors=["N11"], tmpdir=tmp_path)
    shard = bundle.read_stampset(tmp_path / "s.h5")
    assert len(shard) == 0 and "mask_refused" in shard.attrs["ledger"]
    assert bundle.merge_shards([tmp_path / "s.h5"], tmp_path / "b", {"00000": (0, 0)}) == {}


@pytest.fixture
def command_line(tmp_path, monkeypatch):
    """The command line on three exposures, with a stand-in for the staging itself; exposure 3 always fails."""
    tg.write_targets(tmp_path / "t.csv", target_table([42.6], [-0.25]))
    tg.write_exposures(tmp_path / "e.csv", pd.DataFrame({
        "expnum": [1, 2, 3], "band": "r", "caldat": "2015-08-14", "propid": "p", "field": "S1", "image_path": "i",
        "dq_path": "d"}))
    done = []

    def fake(exposure, targets, out_path, recipe, progress=None, fake_plan=None, truth_path=None, detectors=None,
             **kwargs):
        if exposure["expnum"] == 3:
            raise OSError("disk")
        done.append(int(exposure["expnum"]))
        note = {"status": "mask_refused", "reason": "cp_mask: x", "seconds": {"pixels": 2.0}}
        progress("N10", note)
        identity = staging.make_identity(recipe, targets, fake_plan, detectors)
        if fake_plan is not None:
            table = fake_plan.table[["name"]].copy()
            table.attrs = {"recipe": recipe.id, "fake_plan": fake_plan.digest}
            staging.write_parquet(truth_path, table)
        write_empty_shard(out_path, **identity)
        return {"ccds": {"N10": note}, "seconds": 1.0}

    def run(*extra, targets="t.csv"):
        done.clear()
        code = staging.main(["--exposures", str(tmp_path / "e.csv"), "--targets", str(tmp_path / targets),
                             "--out-dir", str(tmp_path / "out"), *extra])
        return code, list(done)

    monkeypatch.setattr(staging, "stage_exposure", fake)
    return run


def write_empty_shard(path, recipe, **attrs):
    bundle.write_stampset(path, staging.empty_stampset(staging.Recipe()), "shard", recipe=recipe, **attrs)


def test_command_line_skips_and_reports(command_line, capsys):
    assert command_line("--expnum", "1") == (0, [1])
    assert "N10  mask_refused" in capsys.readouterr().out
    assert command_line("--expnum", "1", "2") == (0, [2])
    assert command_line("--expnum", "1", "--overwrite") == (0, [1])
    assert command_line() == (staging.EXIT_FAILED, [])
    assert "3: FAILED" in capsys.readouterr().err


def test_shards_of_another_recipe_are_not_replaced_silently(command_line, tmp_path, capsys):
    shard = tmp_path / "out" / "shard_1.h5"
    write_empty_shard(shard, "OTHER")
    assert command_line("--expnum", "1", "2") == (staging.EXIT_MISMATCH, [2])
    assert "1: RECIPE MISMATCH" in capsys.readouterr().out
    assert staging.shard_identity(shard)["recipe"] == "OTHER"
    assert command_line() == (staging.EXIT_FAILED, [])       # a failure outranks a mismatch
    assert command_line("--expnum", "1", "2", "--restage-mismatched") == (0, [1])
    assert staging.shard_identity(shard)["recipe"] == staging.Recipe().id


@pytest.mark.parametrize("damage", ["empty", "text", "truncated"])
def test_unreadable_shards_are_replaced(command_line, tmp_path, damage):
    shard = tmp_path / "out" / "shard_1.h5"
    write_empty_shard(shard, staging.Recipe().id)
    content = {"empty": b"", "text": b"not hdf5", "truncated": shard.read_bytes()[:-500]}[damage]
    shard.write_bytes(content)
    assert staging.shard_identity(shard) is None
    assert command_line("--expnum", "1") == (0, [1])
    assert staging.shard_identity(shard)["recipe"] == staging.Recipe().id


def fake_plan(ra, dec, mag, inject, lit=True, seed=5):
    """A plan of sources of constant magnitude; `lit` says which of them shine on the test exposure."""
    n = len(ra)
    lit = np.broadcast_to(lit, n)
    table = pd.DataFrame({
        "name": [f"FAKE_{i}" for i in range(n)], "ra": ra, "dec": dec, "field": "S1", "lightcurve": "constant",
        "mag_peak": mag, "t0": MJD, "t_rise": 20.0, "t_fall": 90.0, "tail": 5.0,
        "on_start": np.where(lit, MJD - 10, MJD + 100), "on_end": MJD + 200, "mjd_start": MJD - 60,
        "mjd_end": MJD + 300, "inject": inject, "jitter_px": 0.0, "psf_broaden": 0.0})
    for band in fakes.BANDS:
        table["dm_" + band] = 0.0
    return fakes.FakePlan(table, seed, {})


@pytest.fixture
def plan(exposure):
    """Fakes between the injected stars: bright model, transplant, one that does not shine, one too bright to have a
    donor star, and one with its core on the masked pixels."""
    x = np.array([107.5, 202.5, 297.5, 392.5, 710.0])
    y = np.array([107.5, 107.5, 107.5, 107.5, 501.0])
    ra, dec = tg.as_wcs(ccd_header(nx=SIZE, ny=SIZE)).all_pix2world(x, y, 0)
    return fake_plan(ra, dec, [19.0, 20.3, 19.0, 14.0, 19.0], ["model", "transplant", "model", "transplant", "model"],
                     lit=[True, True, False, True, True])


def with_fakes(exposure, plan):
    return pd.concat([exposure["targets"], plan.targets], ignore_index=True)


def test_fakes_go_into_their_own_stamps_only(exposure, catalogues, plan, tmp_path, monkeypatch):
    real_inject = inject_module.inject_fakes

    def careless_inject(*args, stars, **kwargs):
        out = real_inject(*args, stars=stars, **kwargs)
        stars["survives_clip"].to_numpy()[:] = False      # what a careless injector may do to its input
        return out

    monkeypatch.setattr(inject_module, "inject_fakes", careless_inject)
    options = dict(tmpdir=tmp_path, detectors=["N10"])
    staging.stage_exposure(exposure, exposure["targets"], tmp_path / "plain.h5", **options,
                           star_table_path=tmp_path / "plain.parquet")
    ledger = staging.stage_exposure(exposure, with_fakes(exposure, plan), tmp_path / "fakes.h5", **options,
                                    fake_plan=plan, truth_path=tmp_path / "truth.parquet",
                                    star_table_path=tmp_path / "fakes.parquet")
    plain, shard = bundle.read_stampset(tmp_path / "plain.h5"), bundle.read_stampset(tmp_path / "fakes.h5")
    assert plain.attrs["fake_plan"] == "" and shard.attrs["fake_plan"] == plan.digest
    assert plain.attrs["recipe"] == shard.attrs["recipe"]

    # Real targets do not notice the fakes.
    is_fake = np.char.startswith(shard.epochs["name"], b"FAKE")
    real = shard.select(~is_fake)
    assert real.epochs.tobytes() == plain.epochs.tobytes() and real.wcs == plain.wcs
    for stack in ("image", "mask", "psf_grid"):
        assert np.array_equal(getattr(real, stack), getattr(plain, stack))
    assert (tmp_path / "plain.parquet").read_bytes() == (tmp_path / "fakes.parquet").read_bytes()

    truth = pd.read_parquet(tmp_path / "truth.parquet")
    assert list(truth["status"]) == ["injected", "injected", "zero_flux", "no_donor", "masked"]
    assert truth.attrs["fake_plan"] == plan.digest and truth.attrs["recipe"] == staging.Recipe().id
    assert ledger["ccds"]["N10"]["fakes"] == {"injected": 2, "zero_flux": 1, "no_donor": 1, "masked": 1}
    fake = shard.select(is_fake)
    assert list(np.char.decode(fake.epochs["name"])) == list(truth["name"])
    np.testing.assert_array_equal(fake.epochs["xc"], truth["x"])
    assert ((fake.epochs["status"] & bundle.STATUS_MASKED_CORE != 0) == truth["core_masked"]).all()
    np.testing.assert_allclose(truth["zp"], fake.epochs["zp"], rtol=0, atol=1e-12)

    # Fluxes measured on the stamps of the shard.
    for k, row in truth.iterrows():
        ep = fake.epochs[k]
        fit = zpt.measure_stars(fake.image[k], fake.mask[k], as_model(fake.psf_grid[k], ep["psf_samp"], ep["psf_fwhm"]),
                                ep["xc"] - ep["x0"], ep["yc"] - ep["y0"], ep["sky_sigma"], ep["gain"])
        expected = 0.0 if row["status"] in ("zero_flux", "no_donor") else row["flux_adu"]
        assert np.isnan(row["flux_adu"]) == (row["status"] == "no_donor")
        assert abs(fit["flux"][0] - expected) < 5 * fit["flux_err"][0]


def test_truth_is_written_before_the_shard(exposure, catalogues, plan, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        assert (tmp_path / "truth.parquet").is_file()
        raise OSError("disk full")

    monkeypatch.setattr(bundle, "write_stampset", fail)
    with pytest.raises(OSError, match="disk full"):
        staging.stage_exposure(exposure, with_fakes(exposure, plan), tmp_path / "s.h5", detectors=["N10"],
                               tmpdir=tmp_path, fake_plan=plan, truth_path=tmp_path / "truth.parquet")


def test_fakes_without_a_zeropoint(exposure, catalogues, plan, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise zpt.ZeropointFailed("too few standards")

    monkeypatch.setattr(zpt, "solve_zeropoint", fail)
    staging.stage_exposure(exposure, plan.targets, tmp_path / "s.h5", detectors=["N10", "N11"], tmpdir=tmp_path,
                           fake_plan=plan, truth_path=tmp_path / "truth.parquet")
    shard, truth = bundle.read_stampset(tmp_path / "s.h5"), pd.read_parquet(tmp_path / "truth.parquet")
    assert len(shard) == len(truth) == 5 and (truth["status"] == "no_zeropoint").all()
    assert (shard.epochs["status"] & bundle.STATUS_ZP_FAILED).all()


def test_fakes_are_refused_unless_they_match_the_plan(exposure, plan, tmp_path):
    targets = with_fakes(exposure, plan)
    staging.check_fakes(targets, plan)
    staging.check_fakes(exposure["targets"], None)
    with pytest.raises(ValueError, match="no fake plan"):
        staging.stage_exposure(exposure, targets, tmp_path / "s.h5", tmpdir=tmp_path)
    with pytest.raises(ValueError, match="truth_path"):
        staging.stage_exposure(exposure, targets, tmp_path / "s.h5", tmpdir=tmp_path, fake_plan=plan)
    with pytest.raises(ValueError, match="not in the plan"):
        staging.check_fakes(targets.replace({"name": {"FAKE_0": "FAKE_9"}}), plan)
    with pytest.raises(ValueError, match="arcsec"):
        staging.check_fakes(targets.assign(dec=targets["dec"] + 1e-5), plan)


def test_command_line_compares_the_fake_plan(command_line, plan, tmp_path, capsys):
    plan.write(tmp_path / "plan")
    other = dataclasses.replace(plan, seed=6)
    other.write(tmp_path / "other")
    tg.write_targets(tmp_path / "f.csv", pd.concat([target_table([42.6], [-0.25]), plan.targets]))
    first = ("--expnum", "1")
    shard, truth = tmp_path / "out" / "shard_1.h5", tmp_path / "out" / "fakes" / "faketruth_1.parquet"

    def run(*extra, name="plan"):
        return command_line(*first, "--fake-plan", str(tmp_path / name), *extra, targets="f.csv")

    assert command_line(*first) == (0, [1])
    assert run() == (staging.EXIT_MISMATCH, [])              # staged without fakes
    assert "1: FAKE PLAN MISMATCH" in capsys.readouterr().out
    assert run("--restage-mismatched") == (0, [1])
    assert staging.truth_identity(truth) == (staging.Recipe().id, plan.digest)
    assert staging.shard_identity(shard)["fake_plan"] == plan.digest
    assert run() == (0, [])
    assert run(name="other") == (staging.EXIT_MISMATCH, [])  # another plan
    truth.unlink()
    assert run() == (0, [1])                                 # truth lost
    assert command_line(*first) == (staging.EXIT_MISMATCH, [])
    assert command_line(*first, "--restage-mismatched") == (0, [1])
    assert not truth.exists()                                # no stale truth beside a shard without fakes

    for bad in ([], ["--fake-plan", str(tmp_path / "plan")]):  # fakes without a plan; a plan without its fakes
        with pytest.raises(SystemExit) as stop:
            command_line(*first, *bad, targets="t.csv" if bad else "f.csv")
        assert stop.value.code == 2


def test_command_line_compares_target_list_and_ccd_selection(command_line, tmp_path, capsys):
    first = ("--expnum", "1")
    longer = pd.concat([target_table([42.6], [-0.25]), target_table([42.7], [-0.25]).assign(name="new")])
    tg.write_targets(tmp_path / "longer.csv", longer)
    assert command_line(*first) == (0, [1])
    assert command_line(*first, targets="longer.csv") == (staging.EXIT_MISMATCH, [])
    assert "1: TARGET LIST MISMATCH" in capsys.readouterr().out
    assert command_line(*first, "--restage-mismatched", targets="longer.csv") == (0, [1])
    assert command_line(*first, targets="longer.csv") == (0, [])
    assert command_line(*first, "--detectors", "N10", targets="longer.csv") == (staging.EXIT_MISMATCH, [])
    assert "1: CCD SELECTION MISMATCH" in capsys.readouterr().out

    # A shard from before these attributes existed: what it holds is not known.
    write_empty_shard(tmp_path / "out" / "shard_1.h5", staging.Recipe().id)
    assert command_line(*first) == (staging.EXIT_MISMATCH, [])
    assert "unknown" in capsys.readouterr().out


def test_targets_digest(exposure, plan):
    targets = exposure["targets"]
    digest = staging.targets_digest(targets)
    assert staging.targets_digest(with_fakes(exposure, plan)) == digest       # the fake plan stands for the fakes
    assert staging.targets_digest(targets.iloc[::-1]) == digest               # any order
    changed = [targets.iloc[1:], targets.assign(ra=targets["ra"] + 1e-6), targets.assign(kind="blank"),
               targets.assign(name=targets["name"] + "x")]
    assert len({digest, *(staging.targets_digest(t) for t in changed)}) == 5


def test_sigterm_leaves_nothing_behind(exposure, tmp_path):
    """Kill the command line in the middle of a CCD, as SLURM does at the time limit."""
    tg.write_targets(tmp_path / "t.csv", exposure["targets"])
    tg.write_exposures(tmp_path / "e.csv", pd.DataFrame([{
        "expnum": 463867, "band": "r", "caldat": "2015-08-14", "propid": "p", "field": "S1",
        "image_path": exposure["image_path"], "dq_path": exposure["dq_path"]}]))
    scratch, out = tmp_path / "scratch", tmp_path / "out"
    scratch.mkdir()
    proc = subprocess.Popen(
        [sys.executable, "-s", "-m", "campari.decam.staging", "--exposures", str(tmp_path / "e.csv"), "--targets",
         str(tmp_path / "t.csv"), "--out-dir", str(out), "--tmpdir", str(scratch)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 120
    while not list(scratch.glob("smpstage_*/N10")) and proc.poll() is None and time.time() < deadline:
        time.sleep(0.02)
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM, err
    assert "SIGTERM" in err
    assert not list(scratch.iterdir())
    assert not out.exists() or not [p for p in out.rglob("*") if p.is_file()]
