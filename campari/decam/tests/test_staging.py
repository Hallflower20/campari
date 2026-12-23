import json
import types

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import bundle, staging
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


def test_recipe_ignores_pipeline_environment_variables(monkeypatch):
    before = staging.Recipe().id
    monkeypatch.setenv("FPSF_PHOT_STAMP", "clip")
    monkeypatch.setenv("CAL_REFERENCE_ORDER", "delve-ps1")
    assert staging.Recipe().id == before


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
    assert staging.grid_fits(model, 65, "trunc2.5") == fits_in
    assert staging.grid_fits(model, 65, "clip") == (size <= 65)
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


def test_command_line_skips_and_reports(tmp_path, monkeypatch, capsys):
    tg.write_targets(tmp_path / "t.csv", target_table([42.6], [-0.25]))
    tg.write_exposures(tmp_path / "e.csv", pd.DataFrame({
        "expnum": [1, 2, 3], "band": "r", "caldat": "2015-08-14", "propid": "p", "field": "S1", "image_path": "i",
        "dq_path": "d"}))
    done = []

    def fake(exposure, targets, out_path, recipe, **kwargs):
        if exposure["expnum"] == 3:
            raise OSError("disk")
        done.append(int(exposure["expnum"]))
        return {"ccds": {"N10": {"status": "mask_refused"}}, "seconds": 1.0}

    monkeypatch.setattr(staging, "stage_exposure", fake)
    out = tmp_path / "out"
    out.mkdir()
    (out / "shard_1.h5").write_text("")
    args = ["--exposures", str(tmp_path / "e.csv"), "--targets", str(tmp_path / "t.csv"), "--out-dir", str(out)]
    assert staging.main([*args, "--expnum", "1", "2"]) == 0
    assert done == [2]
    assert staging.main([*args, "--expnum", "1", "--overwrite"]) == 0
    assert done == [2, 1]
    assert staging.main(args) == 1
    assert "3: FAILED" in capsys.readouterr().err
