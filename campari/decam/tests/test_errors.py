"""Error model: host registration, flux scale, scene, and the optional floor."""

import json

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import errors, runner
from campari.decam import fit_batch as fb
from campari.decam.bundle import write_stampset
from campari.decam.errors import ErrorModel
from campari.decam.runner import fit_stampset, load_covariance
from campari.decam.simulate import simulate_stampset, triangle_lightcurve

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
MODEL = CAMPARI + "decam.error_model."
SMALL = {CAMPARI + "cutout_size": 25, GRID + "subsize": 25, GRID + "cutoff": 10, GRID + "spacing": 1.5}
ON = SMALL | {MODEL + "enabled": True, MODEL + "registration_px": {"r": 0.025}, MODEL + "host_scale": 0.0}
WINDOW = (100.0, 200.0)
LIGHT = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)
MJDS = np.concatenate([np.linspace(0, 90, 20), np.linspace(103, 197, 15)])
BRIGHT_HOST = {"host_flux": 20000.0, "host_sigma_px": 2.5, "host_offset_px": (3.0, 0.0)}


def simulate(seed=0, jitter=0.0, light=LIGHT, **kwargs):
    """Simulated target whose exposures have independent registration errors of `jitter` px per axis."""
    stampset, truth = simulate_stampset(mjds=MJDS, lightcurve=light, seed=seed, **kwargs)
    rng = np.random.default_rng(1000 + seed)
    for k in range(len(stampset)):
        header = fits.Header.fromstring(stampset.wcs[k], sep="\n")
        header["CRPIX1"] += rng.normal(0, jitter)
        header["CRPIX2"] += rng.normal(0, jitter)
        stampset.wcs[k] = header.tostring(sep="\n")
    return stampset, truth


def fit(stampset, overrides, **kwargs):
    return fit_stampset(stampset, "r", *WINDOW, overrides=overrides, **kwargs)


def gaussian(sigma, x0=16.0, y0=16.0, size=33):
    y, x = np.indices((size, size))
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)


def test_projections_are_flux_changes():
    """Each projection equals the change of a PSF-plus-sky fit when the host image is shifted, scaled or widened."""
    good = np.hypot(*(np.indices((33, 33)) - 16.0)) < 13
    psf, fwhm = gaussian(1.8), 1.8 * 2.3548

    def host(dx=0.0, dy=0.0, width=3.0):
        return 1000 * gaussian(width, 18.5 + dx, 15.0 + dy)

    def flux(image):
        design = np.column_stack([psf[good], np.ones(good.sum())])
        return np.linalg.lstsq(design, image[good], rcond=None)[0][0]

    light = errors.host_projections(host(), psf, good, fwhm)
    assert light["host"] == pytest.approx(flux(host()), rel=1e-9)
    step = 0.01
    # Moving the host by +dx changes its image by -dH/dx.
    assert light["grad_x"] == pytest.approx(-(flux(host(dx=step)) - flux(host(dx=-step))) / (2 * step), rel=0.05)
    assert light["grad_y"] == pytest.approx(-(flux(host(dy=step)) - flux(host(dy=-step))) / (2 * step), rel=0.05)
    # A PSF wider by a fraction f widens the host: d(width^2) = 2 f s^2.
    change = 0.01
    wider = np.sqrt(9 + 2 * change * 1.8 ** 2)
    assert light["width"] == pytest.approx((flux(host(width=wider)) - flux(host())) / change, rel=0.1)
    assert light["pixels"] > 0
    # A constant is sky, not host.
    assert errors.host_projections(host() + 50, psf, good, fwhm)["host"] == pytest.approx(light["host"], rel=1e-9)
    assert np.isnan(errors.host_projections(host(), psf, np.zeros_like(good), fwhm)["host"])


def test_registration_jitter_explains_the_scatter_on_a_bright_host():
    """The pulls are too wide without the model, and right with it, for epochs and for the light curve as a whole."""
    raw, total, combined_raw, combined = [], [], [], []
    for seed in range(12):
        stampset, truth = simulate(seed=seed, jitter=0.03, **BRIGHT_HOST)
        result = fit(stampset, ON)
        table = result.table[result.table["IN_WINDOW"]]
        flux = dict(zip(truth["expnum"], truth["fluxcal"]))
        residual = (table["FLUXCAL"] - [flux[e] for e in table["EXPNUM"]]).to_numpy()
        raw.append(residual / table["FLUXCALERR_RAW"])
        total.append(residual / table["FLUXCALERR"])
        for cov, out in ((result.flux_cov, combined_raw), (result.flux_cov_total, combined)):
            weight = np.linalg.solve(cov, np.ones(len(residual)))
            out.append(weight @ residual / np.sqrt(weight.sum()))
    rms = [np.sqrt(np.mean(np.square(np.concatenate(z)))) for z in (raw, total)]
    print(f"\npull rms: raw {rms[0]:.2f}, with the model {rms[1]:.2f}; combined "
          f"{np.sqrt(np.mean(np.square(combined_raw))):.2f} -> {np.sqrt(np.mean(np.square(combined))):.2f}")
    assert rms[0] > 1.7 and 0.85 < rms[1] < 1.2
    assert np.sqrt(np.mean(np.square(combined))) < 1.6


def test_the_scatter_is_measured_on_the_anchors():
    rng = np.random.default_rng(0)
    gradient, variance = np.full(200, 1000.0), np.full(200, 25.0)
    for true in (0.01, 0.03, 0.09):
        residual = rng.normal(0, np.sqrt(variance + (true * gradient) ** 2))
        assert errors.registration_scatter(residual, variance, gradient, 0.025, 0.4) == pytest.approx(true, rel=0.15)
        residual[0] = 1e6  # one artefact
        assert errors.registration_scatter(residual, variance, gradient, 0.025, 0.4) == pytest.approx(true, rel=0.2)
    # Without information it is the prior's.
    prior = 0.025 * np.exp(0.4 ** 2)
    empty = np.zeros(0)
    assert errors.registration_scatter(empty, empty, empty, 0.025, 0.4) == pytest.approx(prior, rel=0.01)
    assert errors.registration_scatter(residual, variance, 0 * gradient, 0.025, 0.4) == pytest.approx(prior, rel=0.01)
    assert errors.registration_scatter(residual, variance, gradient, 0.025, 0.0) == 0.025


def test_terms_and_covariance():
    stampset, _ = simulate(seed=20, **BRIGHT_HOST)
    options = ON | {MODEL + "host_scale": 0.004, MODEL + "flux_floor_mmag": {"r": 5.0}}
    off, on = fit(stampset, SMALL), fit(stampset, options)
    assert off.flux_cov_total is None and "FLUXERR_REG" not in off.table
    np.testing.assert_array_equal(on.table["FLUXCAL"], off.table["FLUXCAL"])
    np.testing.assert_array_equal(on.table["FLUXCALERR_RAW"], off.table["FLUXCALERR"])
    np.testing.assert_array_equal(on.flux_cov, off.flux_cov)

    free = on.table[on.table["IN_WINDOW"]]
    np.testing.assert_allclose(free["FLUXERR_REG"], free["REG_PX"] * free["HOST_GRAD"])
    assert on.table["REG_PX"].nunique() == 1 and free["REG_PX"].iloc[0] < 0.02  # no jitter here, and the anchors say so
    np.testing.assert_allclose(free["FLUXERR_SCALE"], 0.004 * free["HOST_FLUX"].abs())
    np.testing.assert_allclose(free["FLUXERR_FLOOR"], 5.0 / 1085.736 * free["FLUXCAL"].abs(), rtol=1e-5)
    total = free["FLUXCALERR_RAW"] ** 2 + sum(free[f"FLUXERR_{k}"] ** 2 for k in ("REG", "SCALE", "SCENE", "FLOOR"))
    np.testing.assert_allclose(free["FLUXCALERR"] ** 2, total)
    np.testing.assert_allclose(np.diag(on.flux_cov_total), free["FLUXCALERR"] ** 2)
    np.testing.assert_array_equal(free["FLUXERR_OURS_BASESUB"], free["FLUXCALERR"])
    assert on.table.loc[~on.table["IN_WINDOW"], "FLUXERR_REG"].isna().all()
    # The epoch's own sky error and the scene's part make up the error of the fit.
    assert np.all(free["PSF_SKYERR"] < free["FLUXERR_FIT"])

    # Off the diagonal there is the scene term, a multiple of the fit covariance, and the flux scale, shared for days.
    away = ~np.eye(len(free), dtype=bool)
    light, mjd = 0.004 * free["HOST_FLUX"].to_numpy(), free["MJD"].to_numpy()
    shared = np.outer(light, light) * np.exp(-np.abs(mjd[:, None] - mjd) / 15.0)
    ratio = ((on.flux_cov_total - shared) / on.flux_cov)[away]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-6)
    assert ratio[0] > 1 and np.linalg.eigvalsh(on.flux_cov_total)[0] > 0


def test_no_host_no_change():
    stampset, _ = simulate(seed=21)
    table = fit(stampset, ON).table
    free = table[table["IN_WINDOW"]]
    assert np.all(free["FLUXCALERR"] / free["FLUXCALERR_RAW"] < 1.02)


def test_with_rejection_and_position():
    stampset, _ = simulate(seed=22, **BRIGHT_HOST)
    stampset.image[25, 19:22, 21] += 20000
    result = fit(stampset, ON | {CAMPARI + "decam.reject.enabled": True}, fit_position=True)
    free = result.table[result.table["IN_WINDOW"]]
    used = free["USED"].to_numpy()
    assert (~used).sum() == 1 and result.position.moved
    np.testing.assert_allclose(np.diag(result.flux_cov_total)[used], free["FLUXCALERR"][used] ** 2)
    assert np.isinf(np.diag(result.flux_cov_total)[~used]).all() and np.isnan(free["FLUXCALERR"][~used]).all()
    assert np.isfinite(result.flux_cov_total[np.ix_(used, used)]).all()


def test_settings():
    with runner.campari_config() as cfg:
        shipped = ErrorModel.from_config(cfg.value(CAMPARI + "decam.error_model"))
    assert not shipped.enabled and shipped.floor("r") is None
    assert all(0 < shipped.registration(band) < 0.2 for band in "griz") and shipped.provenance
    with pytest.raises(ValueError, match="Unknown"):
        ErrorModel.from_config({"registration": 1})
    with pytest.raises(ValueError, match="positive"):
        ErrorModel.from_config({"registration_px": {"r": -1}})
    with pytest.raises(ValueError, match="no value for band"):
        ErrorModel.from_config({"registration_px": {"r": 0.03}}).registration("i")
    stampset, _ = simulate(seed=23)
    with pytest.raises(ValueError, match="block"):
        dense = ON | {CAMPARI + "solver": "dense", GRID + "spacing": 5}
        fit(stampset.select(np.arange(8, 26)), dense)


def test_fit_batch_switch(tmp_path):
    stampset, _ = simulate(seed=24, **BRIGHT_HOST)
    write_stampset(tmp_path / "bundles" / "SIM0001.h5", stampset, "bundle")
    windows = pd.DataFrame({"name": ["SIM0001"], "mjd_start": 100.0, "mjd_end": 200.0, "source": "x"})
    run = {"bundles": tmp_path / "bundles", "windows": windows, "overrides": SMALL, "bands": "r"}
    fb.fit_batch(**run, out_dir=tmp_path / "on", error_model=True)
    table = pd.read_parquet(tmp_path / "on" / "SIM0001_r.parquet")
    cov = load_covariance(tmp_path / "on" / "SIM0001_r_cov.npz")
    free = table[table["IN_WINDOW"]]
    assert np.all(free["FLUXCALERR"] > free["FLUXCALERR_RAW"])
    np.testing.assert_allclose(np.diag(cov["flux_cov_total"]), free["FLUXCALERR"] ** 2)
    config = json.loads((tmp_path / "on" / fb.CONFIG_FILE).read_text())["photometry.campari"]
    assert config["decam"]["error_model"]["enabled"] is True
    fb.fit_batch(**run, out_dir=tmp_path / "off")
    assert "flux_cov_total" not in load_covariance(tmp_path / "off" / "SIM0001_r_cov.npz")


def test_gates_use_the_total_covariance():
    from campari.decam.gates import object_covariance
    part = pd.DataFrame({"EXPNUM": [1, 2], "CCDNUM": [5, 5], "FLUXERR_FIT": [2.0, 2.0]})
    fit_cov, total = np.array([[4.0, 0.5], [0.5, 4.0]]), np.array([[9.0, 3.0], [3.0, 9.0]])
    saved = {"flux_cov": fit_cov, "expnum": np.array([1, 2]), "ccdnum": np.array([5, 5])}
    extra = np.array([5.0, 6.0])  # photon noise and added terms, for the true flux
    plain, _ = object_covariance(part, {("a", "r"): saved}, "a", "r", extra)
    np.testing.assert_allclose(plain, fit_cov + np.diag(extra))
    full, ok = object_covariance(part, {("a", "r"): saved | {"flux_cov_total": total}}, "a", "r", extra)
    assert ok
    np.testing.assert_allclose(full, [[9.0, 3.0], [3.0, 10.0]])


def test_gate_diagonal_has_every_term():
    """object_statistics puts the source noise at the true flux on the diagonal and leaves out none of the others."""
    from campari.decam.gates import MMAG, object_statistics
    n, true = 6, 100.0
    parts = {"FLUXERR_FIT": 2.0, "FLUXERR_HOST": 1.0, "FLUXERR_POS": 0.5, "FLUXERR_REG": 3.0, "FLUXERR_SCENE": 4.0}
    rest = sum(v ** 2 for v in parts.values())
    part = pd.DataFrame({"name": "a", "band": "r", "EXPNUM": np.arange(n), "CCDNUM": 5, "FLUXCAL": 110.0, "t": true,
                         "FLUXERR_SRC": np.sqrt(0.2 * 110.0), "FLUXCALERR": np.sqrt(rest + 0.2 * 110.0), **parts})
    total = np.full((n, n), 16.0)  # the scene's error is common to all
    saved = {"flux_cov": np.eye(n), "flux_cov_total": total + np.diag(np.full(n, 1.0)), "expnum": np.arange(n),
             "ccdnum": np.full(n, 5)}
    out = object_statistics(part, {("a", "r"): saved}, "t").iloc[0]
    assert out["error"] == pytest.approx(MMAG / true * np.sqrt(16.0 + (rest - 16.0 + 0.2 * true) / n))
    assert out["value"] == pytest.approx(0.1 * MMAG)


def scene_of_anchors(rng, time, sky, independent, shared, trials):
    """Inverse-variance mean of simulated point-source fluxes of the anchors, with weights that know the sky only."""
    cov = np.diag(sky ** 2 + independent)
    for size, days in shared:
        cov += np.outer(size, size) * np.exp(-np.abs(time[:, None] - time) / days)
    flux = rng.multivariate_normal(np.zeros(len(sky)), cov, trials)
    weight = 1 / sky ** 2
    return flux @ weight / weight.sum()


def test_scene_excess_is_the_variance_of_the_weighted_mean():
    rng = np.random.default_rng(3)
    time, sky = np.sort(rng.uniform(0, 1500, 120)), rng.uniform(1, 8, 120)
    independent, size = np.full(120, 4.0), rng.uniform(0.5, 1.0, 120)
    for shared in ([], [(size, 15.0)], [(size, 15.0), (0.5 * size, 200.0)]):
        ratio = errors.scene_excess(sky, independent, shared, time)
        simulated = np.var(scene_of_anchors(rng, time, sky, independent, shared, 20000)) * np.sum(1 / sky ** 2) - 1
        assert ratio == pytest.approx(simulated, rel=0.05)
    # The plain mean of the excess counts the noisy epochs, where it is small, as much as the others.
    assert np.mean(independent / sky ** 2) < 0.7 * errors.scene_excess(sky, independent, [], time)


def test_new_settings_default_to_nothing():
    stampset, _ = simulate(seed=20, **BRIGHT_HOST)
    old = {MODEL + "host_scale": 0.004}
    new = {MODEL + "scene_weights": "uniform", MODEL + "scene_shared": False, MODEL + "registration_airmass_px": None,
           MODEL + "registration_drift_px": None, MODEL + "host_scale": {"r": 0.004}}
    a, b = fit(stampset, ON | old), fit(stampset, ON | new)
    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)
    np.testing.assert_array_equal(a.flux_cov_total, b.flux_cov_total)


def test_drift_and_airmass_terms():
    stampset, _ = simulate(seed=20, **BRIGHT_HOST)
    options = ON | {MODEL + "scene_weights": "inverse_variance", MODEL + "scene_shared": True,
                    MODEL + "registration_drift_px": {"r": 0.01}, MODEL + "registration_drift_days": 200.0,
                    MODEL + "registration_airmass_px": {"r": 0.05}}
    result = fit(stampset, options)
    free = result.table[result.table["IN_WINDOW"]]
    np.testing.assert_allclose(free["FLUXERR_DRIFT"], 0.01 * free["HOST_GRAD"])
    tan2 = free["AIRMASS"] ** 2 - 1
    np.testing.assert_allclose(free["FLUXERR_REG"], np.sqrt(free["REG_PX"] ** 2 + 0.05 ** 2 * tan2) * free["HOST_GRAD"])
    np.testing.assert_allclose(np.diag(result.flux_cov_total), free["FLUXCALERR"] ** 2)
    assert np.linalg.eigvalsh(result.flux_cov_total)[0] > 0
    # The drift is common to the light curve: the error of the mean flux is at least about its size.
    weight = np.linalg.solve(result.flux_cov_total, np.ones(len(free)))
    assert weight.sum() ** -0.5 > 0.8 * free["FLUXERR_DRIFT"].min()
    # Nothing drifts or jitters here, so the anchors scatter less than the model allows.
    assert 0 < result.table["ANCHOR_CHI2"].iloc[0] < 1.5 and result.table["ANCHOR_CHI2"].nunique() == 1


def test_anchor_consistency_finds_a_variable_source():
    rng = np.random.default_rng(4)
    night = np.repeat(np.arange(40) * 20, 3)
    noise = np.full(120, 4.0)
    quiet = rng.normal(0, 2.0, 120)
    shared = [(np.full(120, 0.5), 200.0)]
    assert 0.5 < errors.anchor_consistency(quiet, noise, shared, night.astype(float), night) < 1.7
    variable = quiet + 20 * np.sin(night / 300)
    assert errors.anchor_consistency(variable, noise, shared, night.astype(float), night) > 5
    assert np.isnan(errors.anchor_consistency(quiet[:9], noise[:9], [], night[:9].astype(float), night[:9]))


def test_new_settings_are_checked():
    for bad, match in (({"scene_weights": "median"}, "scene_weights"), ({"scene_shared": True}, "scene_shared"),
                       ({"registration_drift_px": {"r": -1}}, "positive"), ({"host_scale": {"r": -1}}, "positive"),
                       ({"registration_drift_days": 0}, "positive")):
        with pytest.raises(ValueError, match=match):
            ErrorModel.from_config(bad)
