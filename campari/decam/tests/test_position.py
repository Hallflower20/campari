"""Fitting the transient's position inside the scene model."""

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import fit_batch as fb
from campari.decam import runner
from campari.decam.bundle import StampSet, write_stampset
from campari.decam.position import PositionSettings, light_curve_widths
from campari.decam.runner import fit_bands, fit_stampset, load_covariance
from campari.decam.simulate import PIXEL_SCALE, simulate_stampset, triangle_lightcurve
from campari.solver import SceneAccumulator

CAMPARI = "photometry.campari."
GRID = CAMPARI + "grid_options."
POSITION = CAMPARI + "decam.position."
SMALL = {CAMPARI + "cutout_size": 25, GRID + "subsize": 25, GRID + "cutoff": 10, GRID + "spacing": 1.5}
STAR = SMALL | {GRID + "type": "none"}
WINDOW = (100.0, 200.0)
LIGHT = triangle_lightcurve(150.0, 100.0, 130.0, 200.0)
RA, DEC = 35.0, -6.0
MJDS = np.concatenate([np.linspace(0, 90, 12), np.linspace(103, 197, 20)])


def shifted(px, angle=0.7):
    """Input position px pixels away from the truth, and the (east, north) offset in arcsec that undoes the error."""
    east, north = px * PIXEL_SCALE * np.cos(angle), px * PIXEL_SCALE * np.sin(angle)
    return {"ra": RA + east / 3600 / np.cos(np.radians(DEC)), "dec": DEC + north / 3600}, np.array([-east, -north])


def amplitude_error(fit, truth):
    """Fractional error of the flux scale over the free epochs."""
    table = fit.table[fit.table["IN_WINDOW"]]
    flux = dict(zip(truth["expnum"], truth["fluxcal"]))
    true = np.array([flux[e] for e in table["EXPNUM"]])
    weight = true / table["FLUXERR_FIT"] ** 2
    return np.sum(weight * table["FLUXCAL"]) / np.sum(weight * true) - 1


def simulate(seed=0, light=LIGHT, mjds=MJDS, **kwargs):
    return simulate_stampset(ra=RA, dec=DEC, mjds=mjds, lightcurve=light, seed=seed, rotation_deg=40.0, **kwargs)


# Solver algebra ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("regularised", [False, True])
def test_shape_terms_match_the_full_least_squares_problem(regularised):
    """Marginal fisher, step and flux rate equal those of one dense problem with explicit position columns."""
    rng = np.random.default_rng(3)
    grid, pixels, images, dark = 6, 40, 7, 3
    R = 5.0 * np.eye(grid) if regularised else None
    A, L, K, d, w = [], [], [], [], []
    for i in range(images):
        A.append(rng.normal(size=(pixels, grid)))
        L.append(np.column_stack([rng.normal(size=pixels), np.ones(pixels)])[:, (0 if i >= dark else 1):])
        K.append(rng.normal(size=(pixels, 2)))
        w.append(rng.uniform(0.5, 2, pixels))
        d.append(A[i] @ np.arange(grid) + 3 * L[i][:, 0] + rng.normal(size=pixels))
    first, second = SceneAccumulator(grid, regulariser=R), SceneAccumulator(grid, regulariser=R)
    for i in range(images):
        (first if i < 5 else second).add_image(A[i], L[i], d[i], w[i], ("sn", "sky") if i >= dark else ("sky",), i,
                                               shape_derivative=K[i] if i >= dark else None)
    merged = first.copy()
    merged += second
    assert first.n_images == 5  # the copy is independent
    solution = merged.solve()
    fisher, gradient, rate = solution.shape_terms()

    # Dense problem in (a, all theta, q), linearised at the fitted fluxes.
    width = [block.shape[1] for block in L]
    start = grid + np.concatenate([[0], np.cumsum(width)])
    M = np.zeros((images * pixels, start[-1] + 2))
    for i in range(images):
        rows = slice(i * pixels, (i + 1) * pixels)
        M[rows, :grid], M[rows, start[i]:start[i + 1]] = A[i], L[i]
        if i >= dark:
            M[rows, -2:] = solution.theta[i][0] * K[i]
    weight, data = np.concatenate(w), np.concatenate(d)
    normal = M.T @ (weight[:, None] * M)
    if regularised:
        normal[:grid, :grid] += R
    full = np.linalg.solve(normal, M.T @ (weight * data))
    np.testing.assert_allclose(np.linalg.inv(fisher), np.linalg.inv(normal)[-2:, -2:], rtol=1e-8)
    np.testing.assert_allclose(np.linalg.solve(fisher, gradient), full[-2:], rtol=1e-8)
    fixed = np.linalg.solve(normal[:-2, :-2], (M.T @ (weight * data))[:-2])
    fluxes = start[dark:images]
    np.testing.assert_allclose(rate @ full[-2:], full[fluxes] - fixed[fluxes], rtol=1e-8)


def test_shape_derivative_changes_nothing_else():
    rng = np.random.default_rng(4)
    arrays = [(rng.normal(size=(30, 4)), rng.normal(size=(30, 2)), rng.normal(size=30), np.ones(30)) for _ in range(3)]
    plain, extra = SceneAccumulator(4), SceneAccumulator(4)
    for A, L, d, w in arrays:
        plain.add_image(A, L, d, w, ("sn", "sky"))
        extra.add_image(A, L, d, w, ("sn", "sky"), shape_derivative=rng.normal(size=(30, 2)))
    a, b = plain.solve(), extra.solve()
    np.testing.assert_array_equal(a.flux, b.flux)
    np.testing.assert_array_equal(a.flux_cov, b.flux_cov)
    np.testing.assert_array_equal(a.grid, b.grid)
    with pytest.raises(ValueError, match="No image"):
        a.shape_terms()


# Recovery ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("host_flux", [0.0, 1200.0])
@pytest.mark.parametrize("px", [0.1, 0.3, 0.5])
def test_offset_and_flux_are_recovered(px, host_flux):
    start, expected = shifted(px)
    host = {"host_flux": host_flux, "host_sigma_px": 3.0}
    stampset, truth = simulate(noiseless=True, **host)
    fixed = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, **start)
    fitted = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **start)
    assert fitted.position.status == "converged"
    # The prior pulls the offset towards the input by a fraction (error / prior width)^2.
    np.testing.assert_allclose(fitted.position.offset, expected, atol=0.02 * PIXEL_SCALE)
    assert abs(amplitude_error(fitted, truth)) < 1e-3
    # delta^2 / (4 sigma^2) for a Gaussian of the same FWHM (about 4 px); the Moffat core is somewhat sharper.
    loss = px ** 2 / (4 * (4.0 / 2.355) ** 2)
    assert -2 * loss < amplitude_error(fixed, truth) < -0.7 * loss + 5e-4

    chi2 = []
    for seed in range(4):
        noisy, _ = simulate(seed=50 + seed, **host)
        position = fit_stampset(noisy, "r", *WINDOW, overrides=SMALL, fit_position=True, **start).position
        error = np.array(position.offset) - expected
        chi2.append(error @ np.linalg.solve(position.cov, error))
    assert max(chi2) < 13.8 and sum(chi2) < 26.1  # 0.1% tails for 2 and 8 degrees of freedom


def test_the_fitted_position_is_used_and_reported():
    start, expected = shifted(0.5)
    stampset, _ = simulate(seed=1)
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **start)
    east = (fit.table["RA"] - start["ra"]) * 3600 * np.cos(np.radians(start["dec"]))
    np.testing.assert_allclose(east, fit.position.offset[0], atol=1e-6)
    np.testing.assert_allclose((fit.table["DEC"] - start["dec"]) * 3600, fit.position.offset[1], atol=1e-6)
    # A fit held at that position differs only in its pixels and grid, which follow the input position. Half a pixel
    # changes about 1 in 15 of the fitted pixels, so expect differences of roughly a quarter of the error.
    again = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, ra=fit.table["RA"][0], dec=fit.table["DEC"][0])
    used = fit.table["IN_WINDOW"]
    difference = (fit.table["FLUXCAL"] - again.table["FLUXCAL"])[used] / fit.table["FLUXERR_FIT"][used]
    assert np.sqrt(np.mean(difference ** 2)) < 0.4


def test_covariance_with_and_without_the_position():
    stampset, _ = simulate(seed=2)
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **shifted(0.3)[0])
    rows = fit.table[fit.table["IN_WINDOW"]]
    np.testing.assert_allclose(np.sqrt(np.diag(fit.flux_cov_position)), rows["FLUXERR_POS"], rtol=1e-9)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.flux_cov - fit.flux_cov_position)), rows["FLUXERR_FIT"], rtol=1e-9)
    total = np.sqrt(sum(rows[f"FLUXERR_{k}"] ** 2 for k in ("FIT", "SRC", "HOST", "POS")))
    np.testing.assert_allclose(rows["FLUXCALERR"], total)
    assert np.linalg.matrix_rank(fit.flux_cov_position, tol=1e-9 * np.trace(fit.flux_cov)) <= 2


def test_star_without_grid():
    stampset, truth = simulate(seed=3, light=lambda mjd: 2000.0, mjds=np.arange(15.0))
    start, expected = shifted(0.4)
    fixed = fit_stampset(stampset, "r", -1, 100, overrides=STAR, object_type="star", **start)
    fitted = fit_stampset(stampset, "r", -1, 100, overrides=STAR, object_type="star", fit_position=True, **start)
    np.testing.assert_allclose(fitted.position.offset, expected, atol=0.02 * PIXEL_SCALE)
    assert amplitude_error(fixed, truth) < -0.008
    assert abs(amplitude_error(fitted, truth)) < 0.002


def test_joint_bands():
    """One position for all bands, with the information of all of them."""
    start, expected = shifted(0.4)
    sets = [simulate(seed=10 + k, band=band)[0] for k, band in enumerate("gri")]
    for k, s in enumerate(sets):
        s.epochs["expnum"] += 1000 * k
    stampset = StampSet.concatenate(sets, attrs=sets[0].attrs)
    joint = fit_bands(stampset, "gri", *WINDOW, overrides=SMALL, fit_position=True, **start)
    single = [fit_stampset(stampset, band, *WINDOW, overrides=SMALL, fit_position=True, **start) for band in "gri"]
    position = joint["g"].position
    assert all(fit.position is position for fit in joint.values())
    assert len({fit.table["RA"][0] for fit in joint.values()}) == 1
    assert len({fit.table["RA"][0] for fit in single}) == 3
    error = np.array(position.offset) - expected
    assert error @ np.linalg.solve(position.cov, error) < 13.8
    # The information adds, apart from the prior that every single-band fit also contains. (Nearly: the correction for
    # noisy fluxes is made for the bands together.)
    prior = np.eye(2) / PIXEL_SCALE ** 2

    def information_of(position):
        return np.linalg.inv(position.cov - position.cov_registration)

    information = sum(information_of(fit.position) - prior for fit in single) + prior
    np.testing.assert_allclose(information_of(position), information, rtol=0.03, atol=0.03 * information[0, 0])
    assert position.total_snr == pytest.approx(np.sqrt(sum(f.position.total_snr ** 2 for f in single)), rel=0.02)

    # A band that cannot be fitted does not stop the others.
    partial = fit_bands(stampset, "grz", *WINDOW, overrides=SMALL, fit_position=True, **start)
    assert isinstance(partial["z"], ValueError) and partial["g"].position.moved


# Safeguards ----------------------------------------------------------------------------------------------------

def assert_kept(fit, stampset, start, status, overrides):
    assert fit.position.status == status and not fit.position.moved
    assert fit.position.offset == (0.0, 0.0)
    fixed = fit_stampset(stampset, "r", *WINDOW, overrides=overrides, **start)
    np.testing.assert_allclose(fit.table["FLUXCAL"], fixed.table["FLUXCAL"], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(fit.flux_cov, fixed.flux_cov, rtol=1e-8, atol=1e-8)
    assert set(fit.table["RA"]) == {start["ra"]} and not np.any(fit.flux_cov_position)


@pytest.mark.parametrize("peak", [0.0, 3.0])
def test_a_faint_source_does_not_move(peak):
    start, _ = shifted(0.3)
    stampset, _ = simulate(seed=20, light=triangle_lightcurve(peak, 100.0, 130.0, 200.0))
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **start)
    assert_kept(fit, stampset, start, "low_snr", SMALL)
    assert fit.position.total_snr < 10 and fit.position.cov is None


def test_few_epochs_do_not_move():
    start, _ = shifted(0.3)
    stampset, _ = simulate(seed=21, mjds=np.append(np.linspace(0, 90, 12), [125.0, 130.0]))
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **start)
    assert_kept(fit, stampset, start, "few_epochs", SMALL)


def test_poorly_constrained_and_out_of_bounds():
    start, _ = shifted(0.3)
    stampset, _ = simulate(seed=22)
    tight = SMALL | {POSITION + "max_sigma_px": 0.001}
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=tight, fit_position=True, **start)
    assert_kept(fit, stampset, start, "poorly_constrained", tight)
    assert fit.position.cov is not None and np.hypot(*fit.position.fitted_offset) > 0.2 * PIXEL_SCALE

    far, _ = shifted(2.6)
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **far)
    assert_kept(fit, stampset, far, "out_of_bounds", SMALL)


def test_gate_after_the_fit():
    """A source that only passes the S/N limit at its true position is moved; blank sky is not."""
    after = SMALL | {POSITION + "gate_after_fit": True}
    start, expected = shifted(1.9)
    stampset, truth = simulate(seed=23, light=triangle_lightcurve(24.0, 100.0, 130.0, 200.0))
    before = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True, **start)
    assert_kept(before, stampset, start, "low_snr", SMALL)
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=after, fit_position=True, **start)
    assert before.position.total_snr < 15 < fit.position.total_snr
    assert fit.position.status == "converged"
    error = np.array(fit.position.offset) - expected
    assert error @ np.linalg.solve(fit.position.cov, error) < 13.8
    assert amplitude_error(before, truth) < -0.15 and abs(amplitude_error(fit, truth)) < 0.15

    blank, _ = simulate(seed=20, light=None)
    fit = fit_stampset(blank, "r", *WINDOW, overrides=after, fit_position=True, **start)
    assert_kept(fit, blank, start, "low_snr", after)
    assert fit.position.cov is not None and fit.position.fitted_offset != (0.0, 0.0)


@pytest.mark.parametrize("days", [0, 20])
def test_a_wider_limit_reaches_further(days):
    start, expected = shifted(2.6)
    stampset, truth = simulate(noiseless=True)
    wide = SMALL | {POSITION + "max_offset_px": 3.5, POSITION + "light_curve_days": days}
    fit = fit_stampset(stampset, "r", *WINDOW, overrides=wide, fit_position=True, **start)
    assert fit.position.status == "converged"
    np.testing.assert_allclose(fit.position.offset, expected, atol=0.02 * PIXEL_SCALE)
    assert abs(amplitude_error(fit, truth)) < 2e-3


def test_light_curve_widths():
    """Epochs count by the light their neighbours show, never by their own flux."""
    flux, sigma = np.array([10.0, 10.0, 10.0, 0.0, 0.0, 50.0]), np.array([1.0, 1.0, 1.0, 1.0, np.inf, 1.0])
    mjd = np.array([0.0, 1.0, 2.0, 50.0, 51.0, 200.0])
    solution = SimpleNamespace(flux=flux, flux_sigma=sigma)
    widths = light_curve_widths(solution, mjd, 5.0)
    np.testing.assert_allclose(widths[:3], np.sqrt(100 - 0.5))
    assert widths[4] == 0 and np.isinf(widths[[3, 5]]).all()  # no measured neighbour
    solution.flux = flux + np.array([99.0, 0, 0, 0, 0, 0])
    assert light_curve_widths(solution, mjd, 5.0)[0] == widths[0]


def test_epochs_without_light_add_noise_unless_weighted():
    """The quoted covariance is right with and without the weights, and smaller with them. No bias to the start."""
    rng = np.random.default_rng(5)
    mjds = np.concatenate([np.linspace(0, 90, 12), np.sort(rng.uniform(101, 700, 110))])
    start, expected = shifted(1.0, angle=0.0)
    errors, sigmas = {0: [], 30: []}, {0: [], 30: []}
    for seed in range(8):
        stampset, _ = simulate(seed=300 + seed, mjds=mjds, light=lambda mjd: 10.0 * ((mjd > 101) & (mjd < 200)))
        for days in errors:
            loose = SMALL | {POSITION + "light_curve_days": days, POSITION + "min_total_snr": 0,
                             POSITION + "max_sigma_px": 9, POSITION + "max_offset_px": 9}
            position = fit_stampset(stampset, "r", 100.0, 701.0, overrides=loose, fit_position=True, **start).position
            errors[days].append((np.array(position.fitted_offset) - expected) / PIXEL_SCALE)
            sigmas[days].append(np.sqrt(np.trace(position.cov - position.cov_registration) / 2) / PIXEL_SCALE)
    scatter = {days: np.sqrt(np.mean(np.square(e))) for days, e in errors.items()}
    quoted = {days: np.sqrt(np.mean(np.square(s))) for days, s in sigmas.items()}
    print(f"\nposition error per axis in px, 0: unweighted, 30: weighted. found {scatter}, quoted {quoted}")
    assert quoted[30] < 0.85 * quoted[0] and scatter[30] < scatter[0]
    for days in errors:  # 16 numbers
        assert 0.6 < scatter[days] / quoted[days] < 1.45
        # the prior leaves a fraction of about (error / 1 px)^2 of the 1 px
        assert abs(np.mean(errors[days], axis=0)[0]) < 3 * quoted[days] / np.sqrt(8) + quoted[days] ** 2


def test_uncertainty_grows_when_the_scene_is_poorly_known():
    """On a compact nucleus with few epochs without the transient, the position is confused with the static scene."""
    sigma, chi2 = [], []
    for n_dark in (1, 40):
        mjds = np.concatenate([np.linspace(0, 90, n_dark), np.linspace(120, 140, 10)])
        for seed in range(4):
            stampset, _ = simulate(seed=60 + seed, mjds=mjds, light=lambda mjd: 60.0 * (mjd > 100), host_flux=3000.0,
                                   host_sigma_px=0.7, host_offset_px=(0.0, 0.0))
            position = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True).position
            offset = np.array(position.fitted_offset)
            sigma.append(np.sqrt(np.linalg.eigvalsh(position.cov)[-1]) / PIXEL_SCALE)
            chi2.append(offset @ np.linalg.solve(position.cov, offset))
    few, many = np.median(sigma[:4]), np.median(sigma[4:])
    print(f"\nposition uncertainty: {few:.3f} px with 1 dark epoch, {many:.3f} px with 40")
    assert few > 2 * many
    assert sum(chi2) < 39.3  # 0.1% tail for 16 degrees of freedom


def test_registration_errors_set_the_floor_of_the_uncertainty():
    """A registration error that all epochs share moves the fitted position by just that, and the covariance says so."""
    rng = np.random.default_rng(1)
    for seed in range(4):
        stampset, _ = simulate(seed=80 + seed, light=lambda mjd: 20000.0 * (mjd > 100))
        shift = rng.normal(0, 0.1, 2)
        for k in range(len(stampset)):
            header = fits.Header.fromstring(stampset.wcs[k], sep="\n")
            header["CRPIX1"] += shift[0]
            header["CRPIX2"] += shift[1]
            stampset.wcs[k] = header.tostring(sep="\n")
        stampset.epochs["astrms"] = 0.05 * np.sqrt(2)  # two-dimensional rms
        position = fit_stampset(stampset, "r", *WINDOW, overrides=SMALL, fit_position=True).position
        # The epochs are rotated by up to 40 degrees, so the common pixel shift is a slightly smaller shift on the sky.
        moved = np.hypot(*position.offset) / PIXEL_SCALE
        assert 0.75 * np.hypot(*shift) < moved < 1.05 * np.hypot(*shift)
        np.testing.assert_allclose(position.cov_registration, np.eye(2) * (0.05 * PIXEL_SCALE) ** 2, rtol=1e-6,
                                   atol=1e-9)
        statistical = np.trace(position.cov - position.cov_registration)
        assert statistical < 0.01 * np.trace(position.cov)


def test_settings():
    assert PositionSettings.from_config({"min_epochs": "4", "prior_sigma_px": 2}).min_epochs == 4
    with pytest.raises(ValueError, match="Unknown"):
        PositionSettings.from_config({"min_snr": 4})
    with pytest.raises(ValueError, match="gate_after_fit"):
        PositionSettings.from_config({"gate_after_fit": "false"})
    assert PositionSettings.from_config({"gate_after_fit": True}).gate_after_fit is True
    with runner.campari_config() as cfg:  # the shipped values are the documented defaults
        options = cfg.value("photometry.campari.decam.position")
    assert PositionSettings.from_config(options) == PositionSettings()
    stampset, _ = simulate(seed=1, mjds=MJDS[8:16])
    with pytest.raises(ValueError, match="block"):
        fit_stampset(stampset, "r", *WINDOW, overrides=SMALL | {CAMPARI + "solver": "dense"}, fit_position=True)


# fit_batch -----------------------------------------------------------------------------------------------------

@pytest.fixture
def batch(tmp_path):
    start, _ = shifted(0.4)
    for name, peak in (("bright", 150.0), ("faint", 1.0)):
        sets = [simulate(seed=30 + k, name=name, band=b, light=triangle_lightcurve(peak, 100.0, 130.0, 200.0))[0]
                for k, b in enumerate("gr")]
        sets[1].epochs["expnum"] += 1000
        write_stampset(tmp_path / "bundles" / f"{name}.h5",
                       StampSet.concatenate(sets, attrs=sets[0].attrs | start), "bundle")
    windows = pd.DataFrame({"name": ["bright", "faint"], "mjd_start": 100.0, "mjd_end": 200.0, "source": "x"})
    return {"bundles": tmp_path / "bundles", "windows": windows, "overrides": SMALL, "bands": "gri"}, tmp_path


def test_batch_modes(batch):
    run, folder = batch
    results = {mode: fb.fit_batch(**run, out_dir=folder / mode, fit_position=mode).set_index(["name", "band"])
               for mode in fb.POSITION_MODES}
    for mode, table in results.items():
        assert table["action"].value_counts().to_dict() == {"done": 4, "skipped": 2}
    assert set(results["none"]["pos_status"].dropna()) == {"input"}
    assert "FLUXERR_POS" not in pd.read_parquet(folder / "none" / "bright_g.parquet")
    for mode in ("band", "joint"):
        status = results[mode]["pos_status"]
        assert status["bright", "g"] == status["bright", "r"] == "converged"
        assert status["faint", "g"] == status["faint", "r"] == "low_snr"
        cov = load_covariance(folder / mode / "bright_g_cov.npz")
        assert cov["flux_cov_position"].shape == cov["flux_cov"].shape
    ra = {mode: [results[mode].loc[("bright", b), "pos_ra"] for b in "gr"] for mode in ("band", "joint")}
    assert ra["joint"][0] == ra["joint"][1] and ra["band"][0] != ra["band"][1]
    marker = json.loads((folder / "joint" / "bright_r.json").read_text())
    offset = np.hypot(marker["pos_east_arcsec"], marker["pos_north_arcsec"]) / PIXEL_SCALE
    assert offset == pytest.approx(0.4, abs=0.12)
    assert marker["pos_n_epochs"] == 40 and marker["pos_total_snr"] > 100
    assert "pos_status" in pd.read_csv(folder / "joint" / fb.SUMMARY_FILE).columns

    with pytest.raises(ValueError, match="Use another"):
        fb.fit_batch(**run, out_dir=folder / "none", fit_position="joint")
    with pytest.raises(ValueError, match="fit_position must be"):
        fb.fit_batch(**run, out_dir=folder / "x", fit_position="yes")


def test_joint_reruns_all_bands_together(batch):
    run, folder = batch
    run = run | {"out_dir": folder / "joint", "fit_position": "joint", "names": ["bright"]}

    def actions():
        return list(fb.fit_batch(**run)["action"])

    assert actions() == ["done", "done", "skipped"]
    assert actions() == ["kept", "kept", "skipped"]
    (folder / "joint" / "bright_g.json").unlink()
    assert actions() == ["done", "done", "skipped"]


def test_known_shift_for_validation(batch):
    run, folder = batch
    run = run | {"names": ["bright"], "fit_position": "joint"}
    shift = (1.0, -0.5)
    plain = fb.fit_batch(**run, out_dir=folder / "plain").set_index("band")
    moved = fb.fit_batch(**run, out_dir=folder / "moved", validate_position_shift_px=shift).set_index("band")
    assert (moved["validation_error_east_px"]["g"], moved["validation_error_north_px"]["g"]) == shift
    # The fitted position is the same, so the offset from the input changes by the shift.
    change = (moved["pos_east_arcsec"] - plain["pos_east_arcsec"])["g"] / PIXEL_SCALE
    assert change == pytest.approx(-shift[0], abs=0.05)
    recorded = [json.loads((folder / d / fb.CONFIG_FILE).read_text())["photometry.campari"] for d in ("plain", "moved")]
    assert "validate_position_shift_px" not in recorded[0] and recorded[1]["validate_position_shift_px"] == list(shift)


PILOT_FITS = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/fits") / fb.CONFIG_FILE


@pytest.mark.skipif(not PILOT_FITS.exists(), reason="needs the pilot's fits")
def test_the_packaged_config_keeps_the_digest_of_existing_fits():
    """A new live key in decam_config.yaml, whatever its value, would shut every existing directory to the code."""
    recorded = json.loads(PILOT_FITS.read_text())
    enabled = {f"{CAMPARI}decam.{part}.enabled": True for part in ("reject", "error_model")}
    settings, digest = fb.effective_config(overrides=enabled, fit_position="joint")
    assert settings == recorded["photometry.campari"]
    assert digest == recorded["config_digest"]
