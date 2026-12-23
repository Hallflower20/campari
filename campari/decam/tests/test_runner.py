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
    """The shipped decam_config.yaml."""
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


def two_episodes(mjd):
    return (triangle_lightcurve(150.0, 100.0, 120.0, 150.0)(mjd) + triangle_lightcurve(90.0, 400.0, 420.0, 450.0)(mjd))


def test_two_light_episodes_union_and_envelope():
    """With separate intervals the gap anchors the scene, and both episodes are recovered."""
    epochs = np.concatenate([np.linspace(102, 148, 8), np.linspace(200, 350, 12), np.linspace(402, 448, 8)])
    intervals = [(100.0, 150.0), (400.0, 450.0)]
    overrides = options("block")
    pull, ratio = [], []
    for seed in range(30, 38):
        stampset, truth = simulate_stampset(mjds=np.append(epochs, [10.0, 20.0]), lightcurve=two_episodes, seed=seed,
                                            host_flux=600.0, host_sigma_px=6.0)
        union = fit_stampset(stampset, "r", intervals=intervals, overrides=overrides)
        envelope = fit_stampset(stampset, "r", 100.0, 450.0, overrides=overrides)
        assert union.table["IN_WINDOW"].sum() == 16 and envelope.table["IN_WINDOW"].sum() == 28
        assert (~union.table["IN_WINDOW"]).sum() == 14 and (~envelope.table["IN_WINDOW"]).sum() == 2
        model = union.model
        assert (model.pre_transient_images, model.post_transient_images) == (2, 12)
        table, true = in_window(union, truth)
        pull.append((table["FLUXCAL"] - true) / table["FLUXERR_FIT"])
        wide = in_window(envelope, truth)[0].set_index("EXPNUM").loc[table["EXPNUM"], "FLUXERR_FIT"]
        ratio.append(table["FLUXERR_FIT"].to_numpy() / wide.to_numpy())
        assert union.flux_cov.shape == (16, 16)
        np.testing.assert_allclose(np.sqrt(np.diag(union.flux_cov)), in_window(union, truth)[0]["FLUXERR_FIT"])
    check_pulls(np.concatenate(pull), "two episodes, union")
    ratio = np.concatenate(ratio)
    print(f"flux errors, union / envelope: median {np.median(ratio):.3f}, largest {ratio.max():.3f}")
    assert np.all(ratio < 1)  # the same data with fewer free parameters


@pytest.mark.parametrize("solver", ["dense", "block"])
def test_single_interval_is_the_plain_window(solver, monkeypatch):
    """No mjd_intervals attribute (Roman callers), one interval, and mjd_start/mjd_end give identical bits."""
    epochs = np.concatenate([mjds(7, 5), [230.0, 260.0]])  # anchors on both sides
    stampset, _ = simulate_stampset(mjds=epochs, lightcurve=LIGHTCURVE, host_flux=600.0, host_sigma_px=6.0, seed=12)
    fits = [fit_stampset(stampset, "r", intervals=[WINDOW], overrides=options(solver)),
            fit_stampset(stampset, "r", *WINDOW, overrides=options(solver))]

    def without_intervals(**kwargs):
        kwargs.pop("mjd_intervals")
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(runner, "SimpleNamespace", without_intervals)
    fits.append(fit_stampset(stampset, "r", *WINDOW, overrides=options(solver)))
    assert not hasattr(fits[2].model.diaobj, "mjd_intervals")
    for other in fits[1:]:
        for name in ("best_fit_model_values", "flux", "sigma_flux", "model_images", "wgt_matrix"):
            np.testing.assert_array_equal(getattr(fits[0].model, name), getattr(other.model, name))
        assert (other.model.pre_transient_images, other.model.post_transient_images) == (7, 2)
        assert fits[0].table.equals(other.table)


@pytest.mark.parametrize("intervals", [[(100, 150), (140, 200)], [(150, 200), (100, 120)], [(100, 90)], []])
def test_bad_intervals_are_refused(intervals):
    from campari.run_one_object import in_transient_window
    ends = (intervals[0][0], intervals[-1][1]) if intervals else (0, 1)
    with pytest.raises(ValueError, match="disjoint"):
        in_transient_window(SimpleNamespace(mjd_start=ends[0], mjd_end=ends[1], mjd_intervals=intervals), [120.0])
    with pytest.raises(ValueError, match="do not span"):
        in_transient_window(SimpleNamespace(mjd_start=0, mjd_end=9, mjd_intervals=[(1, 9)]), [2.0])


def test_window_arguments():
    stampset, _ = simulate_stampset(mjds=mjds(6, 3), seed=9)
    with pytest.raises(ValueError, match="not both"):
        fit_stampset(stampset, "r", *WINDOW, intervals=[WINDOW], overrides=options("block"))
    with pytest.raises(ValueError, match="Give mjd_start"):
        fit_stampset(stampset, "r", overrides=options("block"))


def test_whole_number_spacing_warns(monkeypatch):
    messages = []
    monkeypatch.setattr(runner, "_warned_spacings", set())
    monkeypatch.setattr(runner.SNLogger, "warning", lambda text: messages.append(text))
    for spacing in (1.5, 0.75, 1.03, 0.97):
        runner._warn_whole_spacing(spacing)
    assert not messages
    for spacing in (1.0, 1.0, 1.015, 1.985):
        runner._warn_whole_spacing(spacing)
    assert len(messages) == 3


def test_default_grid_reaches_past_the_cutoff():
    """Whatever the sub-pixel position of the target, the default grid covers the fitted pixels on every side."""
    from campari.decam.image import DECamStampImage
    from campari.model_building import make_regular_grid
    with runner.campari_config() as cfg:
        opt = cfg.value("photometry.campari")
    grid = opt["grid_options"]
    assert abs(grid["spacing"] - round(grid["spacing"])) > 0.02
    stampset, _ = simulate_stampset(mjds=np.arange(8.0), seed=13)
    for k in range(8):
        cutout = DECamStampImage.from_stampset(stampset, k).get_ra_dec_cutout(35.0, -6.0, opt["cutout_size"])
        ra, dec = make_regular_grid(cutout, spacing=grid["spacing"], subsize=grid["subsize"])
        x, y = cutout.get_wcs().world_to_pixel(ra, dec)
        xt, yt = cutout.get_wcs().world_to_pixel(35.0, -6.0)
        reach = min(xt - x.min(), x.max() - xt, yt - y.min(), y.max() - yt)
        assert reach > grid["cutoff"] + 1.5


@pytest.mark.parametrize("mode", ["trunc2.5", "clip"])
@pytest.mark.parametrize("samp, size", [(1.0, 65), (1.0, 64), (0.7, 65), (1.3, 45), (1.0, 25)])
def test_cropping_the_psf_grid_changes_nothing(mode, samp, size):
    from campari.decam.psf import PSFExGridPSF, PSFHandle
    rng = np.random.default_rng(0)
    r = (np.arange(size) - size // 2) * samp
    grid = 1 / (1 + (r[:, None] ** 2 + r[None, :] ** 2) / 9) ** 2 * rng.uniform(0.9, 1.1, (size, size))  # rough, wide
    full = PSFHandle(grid / grid.sum(), samp, 4.3, mode=mode)
    crop = runner._crop_psf(full)
    assert (crop.psf_grid.shape[0] < size) == (mode != "clip" and size > 40)
    xs, ys = rng.uniform(5, 45, (2, 50))
    stamps = [PSFExGridPSF(stamp_size=33, image=SimpleNamespace(psf_handle=h), _called_from_get_psf_object=True)
              .get_stamps(xs, ys, 25, 25) for h in (full, crop)]
    np.testing.assert_allclose(stamps[0], stamps[1], rtol=0, atol=1e-15)
