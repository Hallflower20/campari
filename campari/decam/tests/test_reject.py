"""Rejection of bad pixels and epochs from the residuals of the fit."""

import json

import numpy as np
import pandas as pd
import pytest

from campari.decam import fit_batch as fb
from campari.decam import reject, runner
from campari.decam.bundle import write_stampset
from campari.decam.reject import RejectSettings
from campari.decam.runner import fit_stampset, load_covariance
from campari.decam.simulate import PIXEL_SCALE, simulate_stampset, triangle_lightcurve

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
REJECT = CAMPARI + "decam.reject."
SMALL = {CAMPARI + "cutout_size": 25, GRID + "subsize": 25, GRID + "cutoff": 10, GRID + "spacing": 1.5}
ON = SMALL | {REJECT + "enabled": True}
WINDOW = (100.0, 200.0)
LIGHT = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)
MJDS = np.concatenate([np.linspace(0, 90, 20), np.linspace(103, 197, 12)])
MIDDLE = 20  # centre pixel of the 41 px stamps


def simulate(seed=0, light=LIGHT, mjds=MJDS, **kwargs):
    kwargs = {"host_flux": 600.0, "host_sigma_px": 3.0} | kwargs
    return simulate_stampset(mjds=mjds, lightcurve=light, seed=seed, **kwargs)


def fit(stampset, overrides, **kwargs):
    return fit_stampset(stampset, "r", *WINDOW, overrides=overrides, **kwargs)


def pulls(result, truth):
    table = result.table[result.table["IN_WINDOW"]]
    if "USED" in table:
        table = table[table["USED"]]
    flux = dict(zip(truth["expnum"], truth["fluxcal"]))
    return (table["FLUXCAL"] - [flux[e] for e in table["EXPNUM"]]) / table["FLUXERR_FIT"]


def test_clean_data_are_untouched():
    """Without artefacts nothing is rejected, and the fluxes are those of the ordinary fit."""
    stampset, _ = simulate(seed=1)
    off, on = fit(stampset, SMALL), fit(stampset, ON)
    assert off.rejection is None and "USED" not in off.table
    assert on.rejection.status == "clean" and on.table["USED"].all() and not on.table["REJECT"].any()
    # The grid is kept in single precision when weights can change.
    np.testing.assert_allclose(on.table["FLUXCAL"], off.table["FLUXCAL"], atol=1e-3 * off.table["FLUXERR_FIT"].min())
    np.testing.assert_allclose(on.flux_cov, off.flux_cov, rtol=1e-4, atol=1e-4)


def test_table_does_not_need_the_pixels_that_are_not_kept():
    """BlockFit keeps grid arrays only for pixels with weight and their neighbours when weights can change. The host
    terms of the error model use the host image and its gradient, and must be those of the full images."""
    stampset, _ = simulate(seed=1)
    errors = {CAMPARI + "decam.error_model.enabled": True}
    off, on = fit(stampset, SMALL | errors), fit(stampset, ON | errors)
    full, kept = (np.reshape(f.model.galaxy_only_model_images, (-1, 25, 25)) for f in (off, on))
    used = np.reshape(off.model.wgt_matrix, full.shape) > 0
    assert np.all(full != 0) and 0.2 < np.mean(kept == 0) < 0.6
    np.testing.assert_allclose(kept[used], full[used], rtol=1e-4, atol=1e-4)  # single precision
    for column in ("HOST_FLUX", "HOST_GRAD", "HOST_PHOTERR", "DARK_FLUX", "CHI2", "FLUXERR_HOST", "FLUXCALERR"):
        np.testing.assert_allclose(on.table[column], off.table[column], rtol=1e-3, atol=1e-3, err_msg=column)


def test_weight_cannot_be_given_to_pixels_that_are_not_kept(monkeypatch):
    """A pixel without weight at the start, away from those with weight, has no grid array. Weight given to it later
    would be ignored silently, so it is refused, and the fit is left as it was."""
    stampset, _ = simulate(seed=1)
    seen = []
    run = reject.Rejector.run

    def checked(self, *args, **kwargs):
        problem = self.problem
        before = [w.copy() for w in problem.weights]
        outside = np.flatnonzero(~problem.rows[0])
        assert len(outside) and not before[0][outside].any()
        bad = [w.copy() for w in before]
        bad[0][outside[0]] = 1.0
        with pytest.raises(ValueError, match="not kept"):
            problem.set_weights(bad)
        assert all(np.array_equal(a, b) for a, b in zip(problem.weights, before))
        seen.append(True)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(reject.Rejector, "run", checked)
    on = fit(stampset, ON)
    assert seen and on.rejection.status == "clean"


@pytest.mark.parametrize("epoch", [5, 25])
def test_a_bleed_column_is_cut_out(epoch):
    """A bright column 5 px from the target, in an anchor (5) or a lit epoch (25), costs pixels and not the epoch."""
    stampset, truth = simulate(seed=2)
    stampset.image[epoch, :, MIDDLE + 5] += 3e4
    before, after = pulls(fit(stampset, SMALL), truth), fit(stampset, ON)
    assert np.sqrt(np.mean(before ** 2)) > 5
    assert np.sqrt(np.mean(pulls(after, truth) ** 2)) < 1.6
    bad = after.table[after.table["N_BAD"] > 0]
    assert list(bad["EXPNUM"]) == [100000 + epoch] and bad["USED"].all()
    assert set(bad["REJECT"]) == {reject.REJECT_PIXELS}
    # The column and one neighbour on each side, within the fit radius.
    assert 40 < bad["N_BAD"].iloc[0] < 65


def test_faint_edges_of_an_artefact_are_grown_into():
    stampset, truth = simulate(seed=3)
    y, x = np.indices((41, 41))
    stampset.image[4] += 400 * np.exp(-((x - MIDDLE - 4) ** 2 + (y - MIDDLE - 4) ** 2) / (2 * 1.5 ** 2))
    after = fit(stampset, ON)
    row = after.table[after.table["EXPNUM"] == 100004].iloc[0]
    assert row["N_BAD"] > 20 or not row["USED"]
    assert np.sqrt(np.mean(pulls(after, truth) ** 2)) < 1.6


def test_smooth_artefact_rejects_the_epoch():
    """Many pixels at 2 to 3 sigma, none beyond 5: caught by the chi-square of the epoch."""
    stampset, truth = simulate(seed=4)
    y, x = np.indices((41, 41))
    stampset.image[7] += 25.0 * np.sign(np.sin((x + y) / 3.0))
    after = fit(stampset, ON)
    row = after.table[after.table["EXPNUM"] == 100007].iloc[0]
    assert not row["USED"] and row["REJECT"] & reject.REJECT_EPOCH
    assert after.table["USED"].sum() == 31 and after.rejection.status == "rejected"


def test_artefact_on_the_transient_rejects_the_lit_epoch():
    stampset, truth = simulate(seed=5)
    epoch = 24
    stampset.image[epoch, MIDDLE - 1:MIDDLE + 2, MIDDLE + 1] += 5000
    after = fit(stampset, ON)
    table = after.table.set_index("EXPNUM")
    row = table.loc[100000 + epoch]
    assert not row["USED"] and row["REJECT"] & reject.REJECT_CORE and row["IN_WINDOW"]
    # Its values are kept for inspection, but cannot be used by mistake.
    assert np.isfinite(row["FLUXCAL"]) and row["FLUXERR_FIT"] > 0 and row["NPIX"] > 0 and row["CHI2"] > 0
    assert np.isnan(row["FLUXCALERR"]) and row["FLUX_FLAG"] > 0
    j = list(after.table[after.table["IN_WINDOW"]]["EXPNUM"]).index(100000 + epoch)
    assert np.isinf(after.flux_cov[j, j]) and not np.delete(after.flux_cov[j], j).any()
    assert np.sqrt(np.mean(pulls(after, truth) ** 2)) < 1.6


def test_rejection_does_not_depend_on_the_flux():
    """Sources with a wrong PSF width, faint to very bright, lose no epochs, and none of the flux scale."""
    for flux in (30.0, 300.0, 3000.0, 30000.0):
        stampset, _ = simulate(seed=6, light=lambda mjd: flux * (mjd > 100), host_flux=0.0)
        # A PSF model 2 per cent too wide: fractional errors of the local flux like those of real stars.
        stampset.epochs["psf_samp"] *= 1.02
        off, on = fit(stampset, SMALL), fit(stampset, ON)
        assert on.table["USED"].all()
        ratio = (on.table["FLUXCAL"] / off.table["FLUXCAL"])[on.table["IN_WINDOW"]]
        assert abs(ratio.mean() - 1) < 0.002 + 0.02 * 3 / flux
        assert (on.table["N_BAD"] > 0).mean() < 0.1


@pytest.mark.parametrize("seed", [7, 27, 47])
def test_wrong_input_position_is_not_an_artefact(seed):
    """A bright source 0.3 px from the input position leaves large residuals, also in the epochs without it, because the
    static scene absorbs part of them. That must not cost any pixels."""
    light = triangle_lightcurve(1500.0, 100.0, 130.0, 200.0)
    stampset, truth = simulate(seed=seed, light=light)
    start = {"ra": 35.0, "dec": -6.0 + 0.3 * PIXEL_SCALE / 3600}
    fixed = fit(stampset, ON, **start)
    assert fixed.rejection.status == "clean"
    both = fit(stampset, ON, fit_position=True, **start)
    assert both.position.moved and both.rejection.status == "clean"
    assert both.position.offset[1] == pytest.approx(-0.3 * PIXEL_SCALE, abs=0.02 * PIXEL_SCALE)
    # Without the position term in the expected variance, pixels are lost.
    blind = fit(stampset, ON | {REJECT + "position_error_px": 0.0}, **start)
    assert blind.rejection.status != "clean"


def test_position_and_rejection_together():
    """An artefact beside the source in several lit epochs pulls the position, until it is cut out."""
    stampset, _ = simulate(seed=8)
    for epoch in (22, 23, 24):
        stampset.image[epoch, MIDDLE - 2:MIDDLE + 3, MIDDLE + 5] += 3000
    pulled, clean = (fit(stampset, o, fit_position=True).position for o in (SMALL, ON))
    assert np.hypot(*pulled.fitted_offset) > 3 * np.hypot(*clean.fitted_offset)
    assert np.hypot(*clean.fitted_offset) < 0.1 * PIXEL_SCALE


def test_too_many_bad_epochs_changes_nothing():
    stampset, _ = simulate(seed=9)
    rng = np.random.default_rng(0)
    stampset.image[2:17] += rng.normal(0, 40, stampset.image[2:17].shape).astype("f4")  # 15 of 32 far too noisy
    off, on = fit(stampset, SMALL), fit(stampset, ON)
    assert on.rejection.status == "too_many" and on.table["USED"].all() and not on.table["N_BAD"].any()
    np.testing.assert_allclose(on.table["FLUXCAL"], off.table["FLUXCAL"], atol=1e-2)


def test_star_without_grid():
    stampset, _ = simulate(seed=10, light=lambda mjd: 2000.0, host_flux=0.0)
    stampset.image[3, :, MIDDLE - 6] -= 2000
    star = ON | {GRID + "type": "none"}
    result = fit_stampset(stampset, "r", -1, 500, overrides=star, object_type="star")
    assert list(result.table["EXPNUM"][result.table["N_BAD"] > 0]) == [100003] and result.table["USED"].all()


def test_settings():
    with runner.campari_config() as cfg:
        options = cfg.value(CAMPARI + "decam.reject")
    assert RejectSettings.from_config(options) == RejectSettings()  # the shipped values are the defaults, off
    assert not RejectSettings().enabled
    with pytest.raises(ValueError, match="Unknown"):
        RejectSettings.from_config({"sigma": 3})


def test_fit_batch_switch(tmp_path):
    stampset, _ = simulate(seed=11)
    stampset.image[5, :, MIDDLE + 5] += 3e4
    stampset.image[24, MIDDLE - 1:MIDDLE + 2, MIDDLE + 1] += 5000
    write_stampset(tmp_path / "bundles" / "SIM0001.h5", stampset, "bundle")
    windows = pd.DataFrame({"name": ["SIM0001"], "mjd_start": 100.0, "mjd_end": 200.0, "source": "x"})
    run = {"bundles": tmp_path / "bundles", "windows": windows, "overrides": SMALL, "bands": "r"}
    result = fb.fit_batch(**run, out_dir=tmp_path / "on", reject=True).iloc[0]
    assert result["action"] == "done" and result["reject_status"] == "rejected"
    assert (result["n_rejected_window"], result["n_rejected_anchor"]) == (1, 0)
    assert result["n_epochs_bad_pixels"] == 1 and result["n_bad_pixels"] > 40 and result["reject_robust_fits"] > 1
    assert 0.8 < result["chi2_dof"] < 1.2
    cov = load_covariance(tmp_path / "on" / "SIM0001_r_cov.npz")["flux_cov"]
    assert np.isinf(np.diag(cov)).sum() == 1

    plain = fb.fit_batch(**run, out_dir=tmp_path / "off").iloc[0]
    assert "reject_status" not in plain and plain["chi2_dof"] > 2
    with pytest.raises(ValueError, match="Use another"):
        fb.fit_batch(**run, out_dir=tmp_path / "off", reject=True)


def test_validation_position_error(tmp_path):
    offsets = np.array([fb.validation_offset(f"T{k}", 0.3, 0) for k in range(2000)])
    assert offsets.std(axis=0) == pytest.approx([0.3, 0.3], rel=0.05) and np.abs(offsets.mean(axis=0)).max() < 0.03
    assert fb.validation_offset("T1", 0.3, 0) == tuple(offsets[1]) != fb.validation_offset("T1", 0.3, 1)

    stampset, _ = simulate(seed=12, light=triangle_lightcurve(1500.0, 100.0, 130.0, 200.0))
    write_stampset(tmp_path / "bundles" / "SIM0001.h5", stampset, "bundle")
    windows = pd.DataFrame({"name": ["SIM0001"], "mjd_start": 100.0, "mjd_end": 200.0, "source": "x"})
    run = {"bundles": tmp_path / "bundles", "windows": windows, "overrides": SMALL, "bands": "r"}
    exact = fb.fit_batch(**run, out_dir=tmp_path / "exact").iloc[0]
    assert not any("validation" in name for name in exact.index)
    assert "validat" not in (tmp_path / "exact" / fb.CONFIG_FILE).read_text()

    fb.fit_batch(**run, out_dir=tmp_path / "moved", validate_position_error_px=0.5, fit_position="band")
    marker = json.loads((tmp_path / "moved" / "SIM0001_r.json").read_text())
    east, north = fb.validation_offset("SIM0001", 0.5, 0)
    assert (marker["validation_error_east_px"], marker["validation_error_north_px"]) == (east, north)
    # The position fit undoes the error.
    np.testing.assert_allclose([marker["pos_east_arcsec"], marker["pos_north_arcsec"]],
                               [-east * PIXEL_SCALE, -north * PIXEL_SCALE], atol=0.03 * PIXEL_SCALE)
    config = json.loads((tmp_path / "moved" / fb.CONFIG_FILE).read_text())["photometry.campari"]
    assert config["validate_position_error_px"] == 0.5
    with pytest.raises(ValueError, match="Use another"):
        fb.fit_batch(**run, out_dir=tmp_path / "exact", validate_position_error_px=0.5)


def test_input_positions_from_a_table(tmp_path):
    """A table of input positions replaces the bundle's position: the same offset given through the table and through
    the validation error leads to the same fit, and the position fit undoes it."""
    stampset, _ = simulate(seed=12, light=triangle_lightcurve(1500.0, 100.0, 130.0, 200.0))
    write_stampset(tmp_path / "bundles" / "SIM0001.h5", stampset, "bundle")
    windows = pd.DataFrame({"name": ["SIM0001"], "mjd_start": 100.0, "mjd_end": 200.0, "source": "x"})
    run = {"bundles": tmp_path / "bundles", "windows": windows, "overrides": SMALL, "bands": "r"}
    east, north = fb.validation_offset("SIM0001", 0.5, 0)
    ra, dec = float(stampset.attrs["ra"]), float(stampset.attrs["dec"])
    scale = PIXEL_SCALE / 3600
    table = pd.DataFrame({"name": ["SIM0001", "OTHER"], "ra": [ra + east * scale / np.cos(np.radians(dec)), 0.0],
                          "dec": [dec + north * scale, 0.0], "source": ["test", "unused"]})

    for mode in ("none", "band"):
        fb.fit_batch(**run, out_dir=tmp_path / f"error_{mode}", validate_position_error_px=0.5, fit_position=mode)
        fb.fit_batch(**run, out_dir=tmp_path / f"table_{mode}", positions=table, fit_position=mode)
        a = pd.read_parquet(tmp_path / f"error_{mode}" / "SIM0001_r.parquet")
        b = pd.read_parquet(tmp_path / f"table_{mode}" / "SIM0001_r.parquet")
        np.testing.assert_allclose(b["FLUXCAL"], a["FLUXCAL"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(b["FLUXCALERR"], a["FLUXCALERR"], rtol=1e-9, atol=1e-9)
    marker = json.loads((tmp_path / "table_band" / "SIM0001_r.json").read_text())
    assert marker["input_source"] == "test" and "validation_error_east_px" not in marker
    np.testing.assert_allclose([marker["input_east_arcsec"], marker["input_north_arcsec"]],
                               [east * PIXEL_SCALE, north * PIXEL_SCALE], atol=1e-6)
    np.testing.assert_allclose([marker["pos_east_arcsec"], marker["pos_north_arcsec"]],
                               [-east * PIXEL_SCALE, -north * PIXEL_SCALE], atol=0.03 * PIXEL_SCALE)
    # The table is part of the configuration of a directory, and is absent from it when no table is given.
    config = json.loads((tmp_path / "table_band" / fb.CONFIG_FILE).read_text())["photometry.campari"]
    assert config["positions"] == fb.read_positions(table)[1]
    assert "positions" not in json.loads((tmp_path / "error_band" / fb.CONFIG_FILE).read_text())["photometry.campari"]
    with pytest.raises(ValueError, match="Use another"):
        fb.fit_batch(**run, out_dir=tmp_path / "table_band", fit_position="band")

    # Too far from the position the stamps were cut around: the fit fails with a message, it does not move there.
    far = table.assign(dec=table["dec"] + 6 * scale)
    result = fb.fit_batch(**run, out_dir=tmp_path / "far", positions=far).iloc[0]
    assert result["status"] == "failed" and "px from the bundle" in result["message"]
    with pytest.raises(ValueError, match="repeated"):
        fb.read_positions(pd.concat([table, table]))
    with pytest.raises(ValueError, match="lacks"):
        fb.read_positions(table.drop(columns="dec"))


BRIGHT = triangle_lightcurve(60000.0, 100.0, 130.0, 200.0)


def widened(factor, epoch=25, **kwargs):
    """A bright transient whose PSF in one lit epoch is wider than the model by a factor."""
    from scipy import ndimage
    # Without masked pixels, whose corrupted values the filter would spread.
    stampset, truth = simulate(seed=5, light=BRIGHT, n_masked=0, **kwargs)
    s = 1.8  # px, about the simulation's PSF
    stampset.image[epoch] = ndimage.gaussian_filter(stampset.image[epoch], s * np.sqrt(factor ** 2 - 1))
    return stampset, truth


def test_width_and_registration_terms_only_add_variance():
    """The new terms make |z| smaller, by what a finite difference of the model says, and are absent by default."""
    stampset, _ = simulate(seed=5, light=BRIGHT)
    seen = {}

    def record(name, options):
        kept = []
        judge = reject.Rejector._judge

        def spy(self, solution, zs, transients, quiet):
            kept.append([z.copy() for z in zs])
            return judge(self, solution, zs, transients, quiet)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(reject.Rejector, "_judge", spy)
            fit(stampset, ON | options)
        seen[name] = kept[0]

    record("default", {})
    record("zero", {REJECT + "registration_px": 0.0, REJECT + "width_error": 0.0, REJECT + "max_anchor_core_loss": 1.0})
    record("width", {REJECT + "width_error": 0.05})
    record("registration", {REJECT + "registration_px": 0.1})
    lit = 20 + 5
    for a, b in zip(seen["default"], seen["zero"]):
        np.testing.assert_array_equal(a, b)
    for name in ("width", "registration"):
        assert all(np.all(np.abs(b) <= np.abs(a) + 1e-12) for a, b in zip(seen["default"], seen[name]))
        assert np.any(np.abs(seen[name][lit]) < 0.8 * np.abs(seen["default"][lit]))


def test_a_width_error_does_not_cost_a_bright_epoch():
    """g(0) = 0.2 leaves little room for a width error at the centre, but the free flux takes up most of it: a PSF 20
    per cent too wide, ten times what stars show, costs nothing, with or without the width term."""
    stampset, _ = widened(1.2)
    for options in ({}, {REJECT + "width_error": 0.005}):
        row = fit(stampset, ON | options).table.set_index("EXPNUM").loc[100025]
        assert row["USED"] and row["REJECT"] == 0 and row["FLUXCAL"] > 30000


def test_core_check_of_anchor_epochs():
    """An artefact on the target in an anchor epoch costs its pixels, or with the rule the epoch."""
    stampset, truth = simulate(seed=6)
    stampset.image[5, MIDDLE - 1:MIDDLE + 2, MIDDLE - 1:MIDDLE + 2] += 5000
    default = fit(stampset, ON)
    strict = fit(stampset, ON | {REJECT + "max_anchor_core_loss": 0.2})
    epochs = [r.table[r.table["EXPNUM"] == 100005].iloc[0] for r in (default, strict)]
    assert epochs[0]["USED"] and epochs[0]["N_BAD"] > 5
    assert not epochs[1]["USED"] and epochs[1]["REJECT"] & reject.REJECT_CORE
    assert strict.table["USED"].sum() == len(strict.table) - 1
    assert np.sqrt(np.mean(pulls(strict, truth) ** 2)) < 1.6
