"""Tests for full-epoch recovery options: status masks, window salvage, mixed-recipe deduplication, and dark epochs."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from campari.decam import bundle, fit_batch, scoring, staging
from campari.decam.runner import fit_stampset, save_covariance, save_table
from campari.decam.simulate import simulate_stampset, triangle_lightcurve

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
MODEL = CAMPARI + "decam.error_model."
REJECT = CAMPARI + "decam.reject."
DECAM = CAMPARI + "decam."
SMALL = {CAMPARI + "cutout_size": 25, GRID + "subsize": 25, GRID + "cutoff": 10, GRID + "spacing": 1.5}
WINDOW = (100.0, 200.0)
LIGHT = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)
MJDS = np.concatenate([np.linspace(0, 90, 12), np.linspace(105, 195, 10)])


def test_grid_fits_with_fit_radius_allows_broad_seeing():
    model = SimpleNamespace(fwhm=14.5, sampling=1.0)
    assert not staging.grid_fits(85, model, 65, "trunc2.5", fit_radius_px=0.0)
    assert staging.grid_fits(85, model, 65, "trunc2.5", fit_radius_px=17.0)
    assert staging.Recipe().id == staging.Recipe(grid_fit_radius_px=0.0).id
    assert staging.Recipe().id != staging.Recipe(grid_fit_radius_px=17.0).id


def test_allowed_status_and_psf_coverage_guard():
    stampset, truth = simulate_stampset(mjds=MJDS, lightcurve=LIGHT, host_flux=4000.0, host_sigma_px=3.0, seed=101)
    # Mark one in-window epoch MASKED_CORE with 1 bad pixel (should be kept), one AST_POOR (should be kept),
    # and one completely masked out (should be dropped by min_stamp_psf_coverage).
    stampset.epochs["status"][13] = bundle.STATUS_MASKED_CORE
    stampset.mask[13, 32, 32] = 1
    stampset.epochs["status"][14] = bundle.STATUS_AST_POOR
    stampset.epochs["astrms"][14] = 0.18
    stampset.epochs["status"][15] = bundle.STATUS_MASKED_CORE
    stampset.mask[15, :, :] = 1  # 0% PSF coverage -> must be dropped cleanly!

    base = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL)
    assert len(base.dropped) == 3

    opts = SMALL | {
        DECAM + "allowed_status": 13,
        DECAM + "anchor_allowed_status": 9,
        DECAM + "min_stamp_psf_coverage": 0.08,
        MODEL + "enabled": True,
        MODEL + "registration_px": {"r": 0.025},
        MODEL + "host_scale": 0.003,
    }
    rec = fit_stampset(stampset, "r", *WINDOW, overrides=opts)
    assert len(rec.dropped) == 1  # only the 100%-masked stamp is dropped
    free = rec.table[rec.table["IN_WINDOW"]]
    assert len(free) == 9
    assert np.all(np.isfinite(free["FLUXCAL"])) and np.all(free["FLUXCALERR"] > 0)
    assert np.linalg.eigvalsh(rec.flux_cov_total)[0] > 0
    # AST_POOR epoch gets larger registration uncertainty than clean epochs
    poor_row = free[free["STATUS"] == bundle.STATUS_AST_POOR].iloc[0]
    clean_med = free.loc[free["STATUS"] == 0, "FLUXERR_REG"].median()
    assert poor_row["FLUXERR_REG"] > clean_med
    # Out-of-window rows carry DARK_FLUX and DARK_FLUXERR
    dark_rows = rec.table[~rec.table["IN_WINDOW"]]
    assert np.all(np.isfinite(dark_rows["DARK_FLUX"])) and np.all(dark_rows["DARK_FLUXERR"] > 0)


def test_salvage_window_keeps_scene_clean_and_recovers_epoch():
    stampset, truth = simulate_stampset(mjds=MJDS, lightcurve=LIGHT, host_flux=12000.0, host_sigma_px=2.8,
                                        host_offset_px=(2.5, 0.0), seed=102)
    ix = int(round(float(stampset.epochs["xc"][16]) - float(stampset.epochs["x0"][16])))
    iy = int(round(float(stampset.epochs["yc"][16]) - float(stampset.epochs["y0"][16])))
    stampset.image[16, iy - 1:iy + 2, ix] += 25000.0

    strict_opts = SMALL | {
        REJECT + "enabled": True,
        MODEL + "enabled": True,
        MODEL + "registration_px": {"r": 0.025},
        MODEL + "host_scale": 0.003,
    }
    strict = fit_stampset(stampset, "r", *WINDOW, overrides=strict_opts, fit_position=True)
    salv = fit_stampset(stampset, "r", *WINDOW, overrides=strict_opts | {REJECT + "salvage_window": True},
                        fit_position=True)

    f_strict = strict.table[strict.table["IN_WINDOW"]].reset_index(drop=True)
    f_salv = salv.table[salv.table["IN_WINDOW"]].reset_index(drop=True)

    # All clean epochs must have identical fluxes to machine precision (zero contamination of static scene!)
    clean = f_strict["USED"].to_numpy(bool)
    assert (~clean).sum() == 1
    np.testing.assert_allclose(f_salv.loc[clean, "FLUXCAL"], f_strict.loc[clean, "FLUXCAL"], rtol=1e-12, atol=1e-12)

    # The rejected epoch is salvaged with finite flux, positive error, and positive-definite total covariance
    assert f_salv["USED"].all()
    assert f_salv.loc[~clean, "SALVAGED"].all()
    assert np.all(np.isfinite(f_salv["FLUXCALERR"])) and np.all(f_salv["FLUXCALERR"] > 0)
    assert np.linalg.eigvalsh(salv.flux_cov_total)[0] > 0


def test_merge_shards_mixed_recipes_and_deduplicate(tmp_path):
    s1, _ = simulate_stampset(mjds=[50.0, 120.0], lightcurve=LIGHT, seed=11)
    s2 = s1.select([1])
    s1.epochs["status"][1] = bundle.STATUS_AST_POOR
    s2.epochs["status"][0] = 0  # higher quality restaged copy of same (expnum, ccdnum)
    p1 = bundle.write_stampset(tmp_path / "a" / "shard_1.h5", s1, "shard", recipe="R1", stamp_mode="trunc2.5",
                               r_fit=13.0, ignored_dq_codes="[7]")
    p2 = bundle.write_stampset(tmp_path / "b" / "shard_2.h5", s2, "shard", recipe="R2", stamp_mode="trunc2.5",
                               r_fit=13.0, ignored_dq_codes="[7]")
    targets = {"SIM0001": (float(s1.attrs["ra"]), float(s1.attrs["dec"]))}
    with pytest.raises(ValueError, match="different recipes"):
        bundle.merge_shards([p1, p2], tmp_path / "out_fail", targets)
    written = bundle.merge_shards([p1, p2], tmp_path / "out_ok", targets, allow_mixed_recipes=True, deduplicate=True)
    merged = bundle.read_stampset(written["SIM0001"])
    assert len(merged) == 2
    assert (merged.epochs["status"] == 0).all()
