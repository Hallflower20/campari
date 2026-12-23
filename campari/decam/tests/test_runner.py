"""End-to-end fits of synthetic bundles: recovered fluxes, errors and bookkeeping."""

from types import SimpleNamespace

import numpy as np
import pytest
from snappl.config import Config

from campari.decam import runner
from campari.decam.bundle import StampSet, write_stampset
from campari.decam.runner import fit_bundle, fit_stampset, load_covariance, save_covariance, save_table
from campari.decam.simulate import simulate_stampset, triangle_lightcurve

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
WINDOW = (100.0, 200.0)
LIGHTCURVE = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)  # peaks at mag 22.06

# Small problems, so that the dense solver is affordable.
SMALL = {CAMPARI + "cutout_size": 17, GRID + "subsize": 17, GRID + "cutoff": 7, GRID + "spacing": 4}


def options(solver, **extra):
    return SMALL | {CAMPARI + "solver": solver} | extra


def mjds(n_ref, n_sn):
    """Reference epochs before the window, then epochs inside it."""
    return np.concatenate([np.linspace(0, 90, n_ref), np.linspace(101, 199, n_sn)])


def in_window(fit, truth):
    """Fitted rows of the window, with the true flux of each."""
    table = fit.table[fit.table["IN_WINDOW"]].reset_index(drop=True)
    flux = dict(zip(truth["expnum"], truth["fluxcal"]))
    return table, np.array([flux[e] for e in table["EXPNUM"]])


def pulls(seeds, solver, n_ref, n_sn, error="FLUXERR_FIT", overrides=None, **sim):
    out = []
    for seed in seeds:
        stampset, truth = simulate_stampset(mjds=mjds(n_ref, n_sn), lightcurve=LIGHTCURVE, seed=seed, **sim)
        fit = fit_stampset(stampset, "r", *WINDOW, overrides=overrides or options(solver))
        table, true = in_window(fit, truth)
        out.append((table["FLUXCAL"] - true) / table[error])
    return np.concatenate(out)


def check_pulls(pull, label):
    print(f"\nPULL {label}: n={len(pull)} mean={pull.mean():+.3f} width={pull.std():.3f}")
    assert abs(pull.mean()) < 3 / np.sqrt(len(pull))
    assert abs(pull.std() - 1) < 0.2


# A coarse 4 px grid cannot follow a compact host, so the hosts here are broad (sigma 6 px).
@pytest.mark.parametrize("solver", ["dense", "block"])
@pytest.mark.parametrize("host_flux", [0.0, 600.0])
def test_pulls(solver, host_flux):
    pull = pulls(range(10), solver, 8, 10, host_flux=host_flux, host_sigma_px=6.0)
    check_pulls(pull, f"{solver} host={host_flux:g}")


@pytest.mark.parametrize("host_flux", [0.0, 600.0])
def test_pulls_default_config(host_flux):
    """The shipped decam_config.yaml: 33 px stamps, 1 px grid."""
    pull = pulls([11, 12], "block", 30, 50, host_flux=host_flux, overrides={GRID + "type": "regular"})
    check_pulls(pull, f"default config host={host_flux:g}")


def test_photon_noise_errors():
    """With photon noise in the data the fit error alone is too small, and FLUXCALERR is right.

    The host's peak photon variance is 92 ADU^2 per pixel here, against a sky variance of 100 ADU^2.
    """
    sim = {"host_flux": 3600.0, "host_sigma_px": 6.0, "poisson": True, "gain": 4.0, "sky_sigma": 10.0}
    args = (range(200, 206), "block", 12, 25)
    overrides = options("block", **{GRID + "spacing": 2, GRID + "subsize": 25, GRID + "cutoff": 10,
                                    CAMPARI + "cutout_size": 25})
    total = pulls(*args, error="FLUXCALERR", overrides=overrides, **sim)
    fit_only = pulls(*args, overrides=overrides, **sim)
    print(f"\nwidth with the fit error only: {fit_only.std():.3f}")
    assert fit_only.std() > 1.2
    check_pulls(total, "photon noise, FLUXCALERR")


def star_options(solver):
    # The dense solver cannot fit a background without a grid (its starting vector has the wrong length).
    method = "fit" if solver == "block" else "0"
    return options(solver, **{GRID + "type": "none", CAMPARI + "subtract_background_method": method})


def simulate_star(noiseless):
    return simulate_stampset(mjds=np.arange(60.0), lightcurve=lambda mjd: 1e4, fwhm_range=(3.0, 6.0),
                             noiseless=noiseless, seed=7)


@pytest.mark.parametrize("solver", ["dense", "block"])
def test_constant_star(solver):
    """A constant star keeps its flux through changes of seeing, zeropoint, dither and rotation."""
    for noiseless in (True, False):
        stampset, truth = simulate_star(noiseless)
        fit = fit_stampset(stampset, "r", -np.inf, np.inf, overrides=star_options(solver), object_type="star")
        table, true = in_window(fit, truth)
        assert len(table) == 60
        mmag = -2500 * np.log10(table["FLUXCAL"] / true)
        weight = 1 / table["FLUXERR_FIT"] ** 2
        mean = np.average(mmag, weights=weight)
        error = 1085.7 * np.average(1 / true, weights=weight) / np.sqrt(weight.sum())
        print(f"\nSTAR {solver} noiseless={noiseless}: mean {mean:+.4f} +/- {error:.4f} mmag, "
              f"largest {np.abs(mmag).max():.4f} mmag")
        if noiseless:
            assert np.abs(mmag).max() < 0.01
        else:
            assert abs(mean) < 3 * error
            pull = (table["FLUXCAL"] - true) / table["FLUXERR_FIT"]
            check_pulls(pull, f"star {solver}")
            for column in ("FWHM", "ZP"):  # no trend of the pull with the observing conditions
                assert abs(np.corrcoef(pull, table[column])[0, 1]) < 3 / np.sqrt(60)


def test_solvers_agree():
    stampset, _ = simulate_stampset(mjds=mjds(8, 6), lightcurve=LIGHTCURVE, host_flux=600.0, host_sigma_px=6.0, seed=1)
    dense, block = (fit_stampset(stampset, "r", *WINDOW, overrides=options(s)) for s in ("dense", "block"))
    for column in ("FLUXCAL", "FLUXERR_FIT", "FLUXERR_SRC", "FLUXERR_HOST", "CHI2"):
        np.testing.assert_allclose(block.table[column], dense.table[column], rtol=1e-3, atol=1e-2, err_msg=column)
    assert dense.flux_cov is None
    assert set(dense.table["FLUX_FLAG"][dense.table["IN_WINDOW"]]) == {-1}


def test_fit_bundle_and_files(tmp_path):
    stampset, truth = simulate_stampset(mjds=mjds(10, 6)[::-1], lightcurve=LIGHTCURVE, seed=2)
    path = write_stampset(tmp_path / "SIM0001.h5", stampset, "bundle")
    default_before = Config._default
    table, cov = fit_bundle(path, "r", *WINDOW, overrides=options("block"))
    assert Config._default == default_before

    assert list(table["MJD"]) == sorted(truth["mjd"])
    used = table["IN_WINDOW"]
    assert used.sum() == 6 and table.loc[~used, "FLUXCAL"].isna().all()
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), table.loc[used, "FLUXERR_FIT"])
    row = table[used].iloc[0]
    assert row["SNID"] == "SIM0001" and row["DETPOS"] == "N4" and row["band"] == "r" and row["CCDNUM"] == 35
    assert row["FLUXCALERR"] == pytest.approx(
        np.sqrt(row["FLUXERR_FIT"] ** 2 + row["FLUXERR_SRC"] ** 2 + row["FLUXERR_HOST"] ** 2))
    assert row["FLUXERR_ZP"] == pytest.approx(abs(row["FLUXCAL"]) * 0.921034 * row["EZP"], rel=1e-5)
    np.testing.assert_array_equal(table["FLUX_OURS_BASESUB"], table["FLUXCAL"])
    np.testing.assert_array_equal(table["FLUXERR_OURS_BASESUB"], table["FLUXCALERR"])

    import pandas as pd
    pd.testing.assert_frame_equal(pd.read_parquet(save_table(table, tmp_path / "out" / "lc.parquet")), table)
    saved = load_covariance(save_covariance(table, cov, tmp_path / "out" / "cov.npz"))
    np.testing.assert_array_equal(saved["flux_cov"], cov)
    np.testing.assert_array_equal(saved["expnum"], table.loc[used, "EXPNUM"])
    with pytest.raises(ValueError, match="does not match"):
        save_covariance(table, cov[:2, :2], tmp_path / "bad.npz")


def test_unusable_epochs_and_other_bands_are_left_out():
    red, _ = simulate_stampset(mjds=mjds(8, 5), lightcurve=LIGHTCURVE, seed=3)
    other, _ = simulate_stampset(mjds=[120.0], band="i", seed=4)
    red.epochs["status"][0] = 2
    red.epochs["zp"][9] = np.nan
    both = StampSet.concatenate([red, other], attrs=red.attrs)
    fit = fit_stampset(both, "r", *WINDOW, overrides=options("block"))
    assert len(fit.table) == 11 and set(fit.table["band"]) == {"r"}
    assert list(fit.dropped["REASON"]) == ["status 2", "no zeropoint"]
    assert not set(fit.dropped["EXPNUM"]) & set(fit.table["EXPNUM"])
    with pytest.raises(ValueError, match="no usable"):
        fit_stampset(both, "g", *WINDOW, overrides=options("block"))
    with pytest.raises(ValueError, match="degenerate"):
        fit_stampset(both, "r", -np.inf, np.inf, overrides=options("block"))


def test_sky_offset_is_fitted():
    """A sky error in one epoch goes to SKY_FIT, in native ADU, and does not move the flux."""
    stampset, truth = simulate_stampset(mjds=mjds(8, 5), lightcurve=LIGHTCURVE, noiseless=True, seed=5)
    stampset.image[10] += 7.0
    table, true = in_window(fit_stampset(stampset, "r", *WINDOW, overrides=options("block", **{GRID + "type": "none"})),
                            truth)
    np.testing.assert_allclose(table["FLUXCAL"], true, rtol=1e-4)
    np.testing.assert_allclose(table["SKY_FIT"], [0, 0, 7, 0, 0], atol=1e-3)


def test_worker_processes_give_the_same_answer():
    stampset, _ = simulate_stampset(mjds=mjds(6, 4), lightcurve=LIGHTCURVE, seed=6)
    one, two = (fit_stampset(stampset, "r", *WINDOW, overrides=options("block"), nprocs=n) for n in (1, 2))
    np.testing.assert_allclose(one.table["FLUXCAL"], two.table["FLUXCAL"], rtol=1e-12)


def test_runner_needs_no_roman_packages():
    """Importing the runner must not pull in campari's database-driven entry point."""
    import subprocess
    import sys
    code = f"import sys, {runner.__name__}; assert 'campari.campari_runner' not in sys.modules"
    subprocess.run([sys.executable, "-s", "-c", code], check=True)


def with_attrs(stampset, **attrs):
    return StampSet(stampset.epochs, stampset.image, stampset.mask, stampset.psf_grid, stampset.wcs,
                    attrs=stampset.attrs | attrs)


def test_bundle_calibration_rule_wins(tmp_path):
    """The stamp mode and DQ rule stored in a bundle are used, whatever the config says."""
    stampset, truth = simulate_stampset(mjds=mjds(8, 5), lightcurve=LIGHTCURVE, noiseless=True, n_masked=0, seed=8,
                                        stamp_mode="clip")
    y, x = 20, 20
    stampset.mask[:, y, x] = 5  # a code on the target that only the bundle's rule ignores
    overrides = options("block", **{GRID + "type": "none"})
    rule = {"stamp_mode": "clip", "r_fit": 7.0, "ignored_dq_codes": [5, 7]}
    # Through a file, where the list becomes JSON text.
    path = write_stampset(tmp_path / "x.h5", with_attrs(stampset, **rule), "bundle")
    table, _ = fit_bundle(path, "r", *WINDOW, overrides=overrides)
    table, true = in_window(SimpleNamespace(table=table), truth)
    np.testing.assert_allclose(table["FLUXCAL"], true, rtol=1e-4)
    unruled, _ = in_window(fit_stampset(stampset, "r", *WINDOW, overrides=overrides), truth)
    assert np.all(unruled["NPIX"] == table["NPIX"] - 1)
    assert np.abs(unruled["FLUXCAL"] / true - 1).max() > 1e-4  # wrong stamp mode

    for bad, match in (({"r_fit": 8.0}, "cutoff is 7"), ({"stamp_mode": None}, "but not")):
        attrs = {k: v for k, v in (rule | bad).items() if v is not None}
        with pytest.raises(ValueError, match=match):
            fit_stampset(with_attrs(stampset, **attrs), "r", *WINDOW, overrides=overrides)


def test_missing_calibration_rule_warns_once(monkeypatch):
    stampset, _ = simulate_stampset(mjds=mjds(6, 3), seed=9)
    messages = []
    monkeypatch.setattr(runner, "_warned_no_calibration_rule", False)
    monkeypatch.setattr(runner.SNLogger, "warning", lambda text: messages.append(text))
    for _ in range(2):
        fit_stampset(stampset, "r", *WINDOW, overrides=options("block", **{GRID + "type": "none"}))
    assert sum("does not record" in m for m in messages) == 1


def test_solver_options():
    stampset, truth = simulate_stampset(mjds=mjds(10, 6), lightcurve=LIGHTCURVE, host_flux=600.0, seed=10)
    base = options("block", **{GRID + "spacing": 1})
    plain = fit_stampset(stampset, "r", *WINDOW, overrides=base)

    def fit(**solver_options):
        extra = {f"{CAMPARI}solver_options.{k}": v for k, v in solver_options.items()}
        return fit_stampset(stampset, "r", *WINDOW, overrides=base | extra)

    explicit = fit(rcond=None, smoothness=0)
    np.testing.assert_array_equal(plain.model.best_fit_model_values, explicit.model.best_fit_model_values)
    assert not plain.model.solver_diagnostics["regularised"]

    cut = fit(rcond="1e-6").model.solver_diagnostics  # YAML gives numbers without a point as text
    assert cut["rcond"] == 1e-6 and cut["rank"] < plain.model.solver_diagnostics["rank"]

    smooth = fit(smoothness=1e-3)
    assert smooth.model.solver_diagnostics["regularised"]
    grid = [f.model.best_fit_model_values[:17 * 17].reshape(17, 17) for f in (plain, smooth)]
    rough = [np.std(np.diff(g, 2, axis=0)) for g in grid]
    assert rough[1] < 0.1 * rough[0]

    with pytest.raises(ValueError, match="Unknown"):
        fit(smoothnes=1.0)
    with pytest.raises(ValueError, match="0 or positive"):
        fit(smoothness=-1.0)


def test_smoothness_does_not_depend_on_the_grid_spacing():
    """The penalty of one smooth scene is the same on grids of different spacing."""
    from campari.run_one_object import _scene_regulariser
    from campari.decam.image import DECamStampImage
    image = DECamStampImage.from_stampset(simulate_stampset(mjds=[1.0], rotation_deg=20, stamp_size=61)[0], 0)
    penalties = []
    for spacing in (0.5, 0.75, 1.0):
        axis = np.arange(5, 55 + spacing / 2, spacing)
        x, y = (a.ravel() for a in np.meshgrid(axis, axis))
        ra, dec = image.get_wcs().pixel_to_world(x, y)
        scene = np.exp(-((x - 30) ** 2 + (y - 30) ** 2) / (2 * 5.0 ** 2)) * spacing ** 2
        penalties.append(scene @ _scene_regulariser(2.0, image, ra, dec) @ scene)
    # Integral of f_xx^2 + f_yy^2 for a unit-height Gaussian of width s: 2 * (3/4) pi / s^2.
    np.testing.assert_allclose(penalties, 2.0 * 1.5 * np.pi / 25, rtol=0.03)
