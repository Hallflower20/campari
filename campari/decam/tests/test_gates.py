"""Validation gates on synthetic per-epoch tables with known biases, error scalings, correlations and outliers."""

import json

import numpy as np
import pandas as pd
import pytest

from campari.decam import gates
from campari.decam.inject import TRUTH_COLUMNS, truth_table
from campari.decam.runner import save_covariance

NBOOT = 100


def adu(mag):
    return 10 ** (-0.4 * (mag - gates.FLUXCAL_ZP))


def fit_rows(name, flux, error, band="r", expnum0=0, window=True, host=0.0, src=0.0):
    """Rows of a fit table with the given fluxes; error is the fit error."""
    n = len(flux)
    total = np.sqrt(error ** 2 + host ** 2 + src ** 2) * np.ones(n)
    return pd.DataFrame({
        "MJD": 56600.0 + np.arange(n) * 7, "NIGHT": 56600 + np.arange(n) * 7, "EXPNUM": expnum0 + np.arange(n),
        "CCDNUM": 35, "DETPOS": "N4", "band": band, "IN_WINDOW": window, "ZP": 31.0, "EZP": 0.003,
        "FWHM": np.linspace(3, 5, n), "AIRMASS": np.linspace(1, 2, n), "SKY_FIT": 0.0, "CHI2": 1.0, "NPIX": 100,
        "PSF_FRAC": 1.0, "FLUX_FLAG": 0, "FLUXCAL": flux, "FLUXCALERR": total,
        "FLUXERR_FIT": error * np.ones(n), "FLUXERR_SRC": src * np.ones(n), "FLUXERR_HOST": host * np.ones(n),
        "FLUXERR_ZP": 0.0, "name": name})


def targets(rows):
    table = pd.DataFrame(rows)
    table["default_use"] = table.get("default_use", True)
    return table


def truth_rows(name, rows, flux, inject="model", status=None, sb_mag=25.0, cat=None):
    status = np.where(flux == 0, "zero_flux", "injected") if status is None else status
    return truth_table([{**dict.fromkeys(TRUTH_COLUMNS, np.nan), "name": name, "expnum": int(e), "ccdnum": 35,
                         "inject": inject, "status": s, "core_masked": False, "fluxcal": f, "flux_cat_adu": np.nan,
                         "fluxcal_cat": np.nan if cat is None else c, "host_sb_mag": sb_mag,
                         "host_sb_fluxcal": adu(sb_mag), "donor_id": "", "n_donors": 0}
                        for e, f, s, c in zip(rows["EXPNUM"], flux, np.broadcast_to(status, flux.shape),
                                              flux if cat is None else cat)])


def assemble(frames, listed, truth=None, zpstars=None):
    records = pd.concat(frames, ignore_index=True)
    kinds = dict(zip(listed["name"], listed["kind"]))
    records.insert(1, "kind", records["name"].map(kinds))
    truth = None if truth is None else pd.concat(truth, ignore_index=True)[list(gates.TRUTH_USED)]
    return gates.assemble(records, listed, truth, zpstars)


def line(result, start):
    found = [x for x in result["lines"] if x["quantity"] == start]
    found = found or [x for x in result["lines"] if x["quantity"].startswith(start)]
    assert len(found) == 1, [x["quantity"] for x in result["lines"]]
    return found[0]


def within(value, error, truth, nsigma=3.5):
    assert np.isfinite(error) and error > 0
    assert abs(value - truth) < nsigma * error, f"{value} +/- {error}, truth {truth}"


def make_stars(n_star=80, n_epoch=40, floor=0.006, offset=0.004, gray=0.003, seed=1):
    """Stars with an added scatter `floor`, fitted `offset` mag too faint of the catalogue in the standard system."""
    rng = np.random.default_rng(seed)
    frames, listed, zpstars = [], [], []
    for k in range(n_star):
        name, mag = f"STAR_{k}", rng.uniform(17.0, 21.0)
        natural = adu(mag - gray + offset)         # natural = standard - gray term
        sigma = natural * 0.004 * 10 ** (0.4 * (mag - 17))
        scatter = np.sqrt(sigma ** 2 + (floor * natural) ** 2)
        rows = fit_rows(name, natural + rng.normal(0, scatter, n_epoch), sigma, expnum0=1000)
        frames.append(rows)
        listed.append({"name": name, "kind": "star", "fgcm_id": str(k), "mag_r": mag, "mag_g": mag, "mag_i": mag})
        zpstars.append(pd.DataFrame({"survey": "DES_Y6", "ref_id": str(k), "expnum": rows["EXPNUM"],
                                     "detpos": "N4", "gi": 1.0, "gray_term": gray, "x": rng.uniform(0, 2000),
                                     "y": 100.0}))
    listed = targets(listed)
    records, _ = assemble(frames, listed, zpstars=pd.concat(zpstars))
    return records


def test_star_floor_offset_and_pulls():
    result = gates.gate_stars(make_stars(), NBOOT)
    floor = line(result, "r repeatability floor")
    within(floor["value"], floor["error"], 6.0)
    offset = line(result, "r mean fit - catalogue")
    within(offset["value"], offset["error"], 4.0)
    assert offset["status"] in ("fail", "insufficient data")
    rms = line(result, "r pull RMS with floor")
    within(rms["value"], rms["error"], 1.0)
    assert line(result, "r robust pull width")["value"] > 1.1
    per_bin = result["floor"][~result["floor"]["bin"].isin(["all", "bright"])]
    assert np.all(np.abs(per_bin["floor_mmag"].iloc[:3] - 6) < 4 * per_bin["floor_err_mmag"].iloc[:3])


def test_star_floor_is_zero_without_one_and_flags_are_used():
    records = make_stars(floor=0.0, offset=0.0, seed=2)
    bad = records.index[::50]
    records.loc[bad, "FLUXCAL"] *= 3          # wrong fluxes that the fit flagged
    records.loc[bad, "FLUX_FLAG"] = 1
    records.loc[records["name"] == "STAR_0", "default_use"] = False
    result = gates.gate_stars(records, NBOOT)
    floor = line(result, "r repeatability floor")
    # A floor of zero is measured as a small positive number about half the time: noise alone can widen the pulls.
    assert floor["value"] < 3.5 and floor["status"] == "pass"
    offset = line(result, "r mean fit - catalogue")
    within(offset["value"], offset["error"], 0.0)
    assert "STAR_0" not in set(result["star"]["name"])
    assert line(result, "r fraction of 5-sigma")["value"] == 0


def test_star_outliers_and_trend():
    records = make_stars(seed=3)
    rng = np.random.default_rng(0)
    bad = rng.choice(len(records), 32, replace=False)
    records.loc[records.index[bad], "FLUXCAL"] *= 1.6
    records["FLUXCAL"] *= 1 + 0.004 * (records["FWHM"] - 4)     # 4 mmag per pixel of seeing
    result = gates.gate_stars(records, NBOOT)
    outliers = line(result, "r fraction of 5-sigma")
    assert outliers["value"] == pytest.approx(32 / 3200, rel=0.25) and outliers["status"] == "fail"
    trend = result["trend"][result["trend"]["variable"] == "FWHM"]
    slope = np.polyfit(trend["x"], trend["median_mmag"], 1, w=1 / trend["err_mmag"])[0]
    assert slope == pytest.approx(0.004 * gates.MMAG, abs=1.8)
    offset = line(result, "r mean fit - catalogue")
    within(offset["value"], offset["error"], 4.0)     # outliers are clipped from the means


def test_offset_needs_gray_terms():
    records = make_stars(n_star=20)
    records["gray_term"] = np.nan
    assert line(gates.gate_stars(records, 20), "r mean fit - catalogue")["status"] == "insufficient data"


def test_gray_term_from_colour():
    listed = targets([{"name": "S", "kind": "star", "fgcm_id": "999", "mag_g": 19.0, "mag_i": 17.5, "mag_r": 18.0}])
    gi = np.linspace(0, 3, 20)
    zpstars = pd.DataFrame({"survey": "DES_Y6", "ref_id": [str(i) for i in range(20)], "expnum": 0, "detpos": "N4",
                            "gi": gi, "gray_term": 0.001 + 0.002 * gi, "x": 1.0, "y": 1.0})
    records, _ = assemble([fit_rows("S", np.array([adu(18.0)]), 1.0)], listed, zpstars=zpstars)
    assert records["gray_source"].iloc[0] == "colour"
    assert records["gray_term"].iloc[0] == pytest.approx(0.004)


def make_zero(err_scale=1.0, bias=0.0, n=100, n_epoch=30, seed=4):
    """Blanks and fakes without light; the true scatter is err_scale times the quoted error."""
    rng = np.random.default_rng(seed)
    frames, listed, truth = [], [], []
    for k in range(n):
        kind = "blank" if k % 2 else "fake"
        name, sigma = f"{kind}_{k}", 10.0
        rows = fit_rows(name, rng.normal(bias * sigma, err_scale * sigma, n_epoch), sigma)
        frames.append(rows)
        listed.append({"name": name, "kind": kind})
        if kind == "fake":
            truth.append(truth_rows(name, rows, np.zeros(n_epoch), sb_mag=20.5 + (k // 2) % 6))
    records, _ = assemble(frames, targets(listed), truth)
    return records


def test_zero_flux_error_scale_and_bias():
    result = gates.gate_zero_flux(make_zero(err_scale=1.3, bias=0.2), n_boot=NBOOT)
    rms = line(result, "r pull RMS on blank")
    within(rms["value"], rms["error"], np.sqrt(1.3 ** 2 + 0.2 ** 2), 4)
    mean = line(result, "r mean pull on blank")
    within(mean["value"], mean["error"], 0.2)
    assert rms["status"] == "fail" and mean["status"] == "fail"
    host = result["host"][result["host"]["band"] == "r"]
    assert set(host["bin"]) == {f"{m}-{m + 1}" for m in range(20, 26)}
    assert np.all(np.abs(host["rms"] - 1.3) < 4 * host["rms_err"])

    good = gates.gate_zero_flux(make_zero(), n_boot=NBOOT)
    assert line(good, "r pull RMS on blank")["status"] == "pass"
    assert line(good, "r mean pull on blank")["status"] == "pass"


def test_too_few_objects():
    result = gates.gate_zero_flux(make_zero(n=4), n_boot=20)
    assert line(result, "r pull RMS on blank")["status"] == "insufficient data"


def make_fakes(bias=0.008, cat_bias=-0.005, common=0.0, err_scale=1.0, n=150, n_epoch=20, seed=5):
    """Fakes whose light curves carry a fractional bias and, optionally, one error common to all their epochs."""
    rng = np.random.default_rng(seed)
    frames, listed, truth, covs = [], [], [], {}
    for k in range(n):
        name = f"FAKE_{k}"
        inject = "model" if k % 2 else "transplant"
        true = adu(rng.uniform(19, 24)) * np.ones(n_epoch)
        sigma, shared = 30.0, common * 30.0
        flux = true * (1 + bias) + rng.normal(0, err_scale * sigma, n_epoch) + rng.normal(0, shared) * np.ones(n_epoch)
        rows = fit_rows(name, flux, sigma)
        rows["FLUXERR_FIT"] = rows["FLUXCALERR"] = np.hypot(sigma, shared)
        cov = sigma ** 2 * np.eye(n_epoch) + shared ** 2
        covs[(name, "r")] = {"flux_cov": cov, "expnum": rows["EXPNUM"].to_numpy(), "ccdnum": np.full(n_epoch, 35)}
        frames.append(rows)
        listed.append({"name": name, "kind": "fake"})
        cat = true * (1 + bias) / (1 + cat_bias) if inject == "transplant" else None
        truth.append(truth_rows(name, rows, true, inject, sb_mag=22.5 if k % 4 < 2 else 25.5, cat=cat))
    records, _ = assemble(frames, targets(listed), truth)
    return records, covs


def test_fake_bias_both_truths_and_outliers():
    records, covs = make_fakes()
    records.loc[records.index[::100], "FLUXCAL"] += 1000.0
    result = gates.gate_fakes(records, covs, NBOOT)
    for inject in ("model", "transplant"):
        bias = line(result, f"r bias 19-24 mag, {inject} fakes, truth fluxcal")
        within(bias["value"], bias["error"], 0.008 * gates.MMAG)
        assert bias["status"] == "fail"
    bias = line(result, "r bias 19-24 mag, transplant fakes, truth fluxcal_cat")
    within(bias["value"], bias["error"], -0.005 * gates.MMAG)
    outliers = [
        x for x in result["lines"] if "5-sigma" in x["quantity"] and "model" in x["quantity"]][0]
    assert outliers["value"] == pytest.approx(0.01, abs=0.005) and outliers["status"] == "fail"
    assert not any(x["truth"] == "fluxcal_cat" and x["inject"] == "model"
                   for x in result["bias_mag"].to_dict("records"))


def test_fake_covariance_statistic():
    """With a common error per light curve, object pulls are unit only with the covariance."""
    records, covs = make_fakes(bias=0.0, common=1.0)
    full = gates.gate_fakes(records, covs, NBOOT)
    diagonal = gates.gate_fakes(records, {}, NBOOT)
    for result, unit in ((full, True), (diagonal, False)):
        summary = result["object_summary"]
        row = summary[(summary["inject"] == "model") & (summary["truth"] == "fluxcal") & (summary["band"] == "r")]
        row = row.iloc[0]
        within(row["bias_mmag"], row["bias_err_mmag"], 0.0)
        if unit:
            within(row["pull_rms"], row["pull_rms_err"], 1.0)
            assert row["n_diagonal_only"] == 0
        else:
            assert row["pull_rms"] > 2
    biased = gates.gate_fakes(*make_fakes(bias=0.01, common=1.0), n_boot=NBOOT)
    found = line(biased, "r covariance-weighted bias per light curve, model fakes, truth fluxcal")
    within(found["value"], found["error"], 0.01 * gates.MMAG)


def test_fake_error_scale_on_faint_hosts():
    records, covs = make_fakes(bias=0.0, err_scale=1.4)
    result = gates.gate_fakes(records, covs, NBOOT)
    rms = line(result, "all pull RMS on faint hosts, model")
    within(rms["value"], rms["error"], 1.4)
    assert rms["status"] == "fail"
    assert {"total", "fit only"} == set(result["pull_host"]["errors"])


def test_weights_do_not_bias_low_signal_to_noise():
    """Fitted errors that grow with the fitted flux must not pull the weighted bias down."""
    rng = np.random.default_rng(8)
    frames = []
    for k in range(200):
        true, fit = 500.0, 60.0
        src = np.sqrt(20 * true)
        flux = true + rng.normal(0, np.hypot(fit, src), 30)
        rows = fit_rows(f"F{k}", flux, fit)
        rows["FLUXERR_SRC"] = np.sqrt(20 * np.clip(flux, 0, None))
        rows["FLUXCALERR"] = np.hypot(fit, rows["FLUXERR_SRC"])
        frames.append(rows)
    listed = targets([{"name": f"F{k}", "kind": "fake"} for k in range(200)])
    truth = [truth_rows(f.name.iloc[0], f, np.full(30, 500.0)) for f in frames]
    records, _ = assemble(frames, listed, truth)
    stats = gates.weighted_bias(gates.fake_records(records, "fluxcal"), NBOOT)
    within(stats["bias_mmag"], stats["bias_err_mmag"], 0.0, 3)


def test_verdicts():
    assert gates.verdict(1.0, 0.5, 3.0, 10) == "pass"
    assert gates.verdict(6.0, 1.0, 3.0, 10) == "fail"
    assert gates.verdict(1.0, 2.0, 3.0, 10) == "insufficient data"
    assert gates.verdict(4.0, 1.0, 3.0, 10) == "insufficient data"
    assert gates.verdict(1.0, 0.01, 0.1, 10, nominal=1.0) == "pass"
    assert gates.verdict(1.0, 0.5, 3.0, 4) == "insufficient data"
    assert gates.fraction_verdict(0, 100, 2e-4, 50)[2] == "insufficient data"
    assert gates.fraction_verdict(0, 50000, 2e-4, 50)[2] == "pass"
    assert gates.fraction_verdict(100, 50000, 2e-4, 50)[2] == "fail"


def test_cli_reads_only_listed_non_supernova_targets(tmp_path, capsys):
    """Files of the real layout; unreadable supernova outputs beside them show they are never opened."""
    rng = np.random.default_rng(9)
    fits, truth_dir = tmp_path / "fits", tmp_path / "truth"
    fits.mkdir()
    truth_dir.mkdir()
    listed, truths = [], []
    for k in range(6):
        for kind in ("star", "blank", "fake"):
            name = f"{kind.upper()}_{k}"
            true = adu(20.0) if kind != "blank" else 0.0
            flux = true + rng.normal(0, 20, 8)
            flux[:2] = np.nan if kind == "fake" else flux[:2]
            rows = fit_rows(name, flux, 20.0)
            rows.loc[:1, "IN_WINDOW"] = kind != "fake"
            rows.drop(columns="name").to_parquet(fits / f"{name}_r.parquet", index=False)
            n = int(rows["IN_WINDOW"].sum())
            save_covariance(rows, 400.0 * np.eye(n), fits / f"{name}_r_cov.npz")
            (fits / f"{name}_r.json").write_text(json.dumps({"status": "done"}))
            listed.append({"name": name, "kind": kind, "ra": 1.0, "dec": 2.0})
            if kind == "fake":
                true_flux = np.where(np.arange(8) < 2, 0.0, true)
                status = np.where(true_flux == 0, "zero_flux", "injected").astype(object)
                status[7] = "no_donor"
                truths.append(truth_rows(name, rows, true_flux, status=status))
    listed.append({"name": "FAKE_FAILED", "kind": "fake", "ra": 1.0, "dec": 2.0})
    (fits / "FAKE_FAILED_r.json").write_text(json.dumps({"status": "failed", "message": "boom"}))
    listed.append({"name": "1234567", "kind": "sn", "ra": 1.0, "dec": 2.0})
    for suffix in (".parquet", "_cov.npz", ".json"):
        (fits / f"1234567_r{suffix}").write_text("not to be read")
    pd.DataFrame(listed).to_csv(tmp_path / "targets.csv", index=False)
    stars = [{"name": f"STAR_{k}", "kind": "star", "fgcm_id": k, "mag_r": 20.0, "default_use": True}
             for k in range(6)]
    pd.DataFrame(stars).to_csv(tmp_path / "stars.csv", index=False)
    for expnum, part in pd.concat(truths).groupby("expnum"):
        part.to_parquet(truth_dir / f"faketruth_{expnum}.parquet", index=False)

    out = tmp_path / "out"
    assert gates.main(["--fits", str(fits), "--targets", str(tmp_path / "targets.csv"), "--stars",
                       str(tmp_path / "stars.csv"), "--fake-truth", str(truth_dir), "--out-dir", str(out),
                       "--bands", "r", "--n-boot", "20"]) == 0
    text = (out / "gates_summary.txt").read_text()
    assert "no_donor" in text and "1234567" not in text
    table = pd.read_csv(out / "completeness.csv").set_index("kind")
    assert table.loc["fake", "listed"] == 7 and table.loc["fake", "failed"] == 1
    assert table.loc["fake", "usable_median"] == 5    # 8 epochs less 2 outside the window and 1 without a donor
    assert "sn" not in table.index
    for name in ("stars_floor_offset.png", "zero_flux_pull.png", "fakes_bias_mag.png", "completeness_epochs.png"):
        assert (out / name).stat().st_size > 0
    assert len(pd.read_parquet(out / "gates_summary.parquet")) == len(pd.read_csv(out / "gates_summary.csv"))


def quality_shard(path, names, expnum, zp_scatter, fwhm=4.0):
    from campari.decam.bundle import EPOCH_DTYPE
    import h5py

    epochs = np.zeros(len(names), dtype=EPOCH_DTYPE)
    epochs["name"], epochs["expnum"], epochs["ccdnum"], epochs["detpos"] = names, expnum, 35, "N4"
    epochs["xc"], epochs["yc"], epochs["exptime"], epochs["fwhm_px"] = 1000, 2000, 90, fwhm
    with h5py.File(path, "w") as f:
        f["epochs"] = epochs
        f.attrs["ledger"] = json.dumps({"ccds": {"N4": {"zp_scatter": zp_scatter}}})


def test_quality_cut_removes_the_bad_exposure(tmp_path):
    records = make_stars(n_star=20)
    bad = records["EXPNUM"] == 1003
    records.loc[bad, "FLUXCAL"] *= 1.4
    names = sorted(set(records["name"]))
    for expnum in sorted(set(records["EXPNUM"])):
        quality_shard(tmp_path / f"shard_{expnum}.h5", names + ["1234567"], expnum, 0.08 if expnum == 1003 else 0.01)
    quality = gates.read_epoch_quality(tmp_path, set(names))
    assert "1234567" not in set(quality["name"]) and len(quality) == len(records)
    records = gates.add_quality(records, quality)
    table = gates.quality_cuts(records, {"none": (), "scatter": (("ZP_SCATTER", ">", 0.04),)}, n_boot=20)
    table = table[(table["stars"] == "all") & (table["band"] == "all")].set_index("cut")
    assert table.loc["none", "n_outliers"] >= bad.sum() / 2
    assert table.loc["scatter", "n_outliers"] == 0
    assert table.loc["scatter", "frac_removed"] == pytest.approx(1 / 40)

    result = gates.gate_stars(records, 20)
    broken = gates.outlier_breakdown(records, result["epochs"], n_boot=20)
    worst = broken[broken["variable"] == "EXPNUM"].iloc[0]
    assert worst["value"] == "1003" and worst["n_outliers"] >= bad.sum() / 2
    definitions = gates.outlier_definitions(records, result["epochs"], result["floor"], n_boot=20)
    every = definitions[(definitions["magnitude"] == "all") & (definitions["stars"] == "all")].set_index("floor")
    assert every.loc["none", "n_outliers"] >= every.loc["bin", "n_outliers"]


def test_star_selection_by_gaia_offset():
    records = make_stars(n_star=8)
    for column in ("ra", "gaia_ra", "dec", "gaia_dec", "pmra", "pmdec"):
        records[column] = 0.0
    records["gaia_ref_epoch"] = 2016.0
    records.loc[records["name"] == "STAR_1", "gaia_dec"] = 0.5 / 3600          # 0.5 arcsec from the forced position
    records.loc[records["name"] == "STAR_2", "gaia_ra"] = np.nan              # no Gaia counterpart
    records.loc[records["name"] == "STAR_3", "pmra"] = 100.0                  # 0.1 arcsec per year
    records = gates.add_quality(records)
    kept = set(records.loc[gates.selected_stars(records), "name"])
    assert kept == {f"STAR_{k}" for k in (0, 4, 5, 6, 7)}
    assert records.loc[records["name"] == "STAR_1", "POS_OFFSET"].median() == pytest.approx(0.5)


def test_one_bad_light_curve_is_clipped_and_its_artefact_epoch_listed():
    records = make_zero(n=100)
    one = records["name"] == "blank_1"
    records.loc[one, "FLUXCAL"] += 30.0
    records.loc[records.index[one][3], "CHI2"] = 1e5
    result = gates.gate_zero_flux(records, n_boot=50)
    row = result["object_summary"].set_index("band").loc["all"]
    assert row["rms"] > 1.5 and row["n_clipped"] == 1 and row["clipped"] == "blank_1:r"
    within(row["rms_clipped"], row["rms_clipped_err"], 1.0)
    within(row["width"], row["width_err"], 1.0)
    assert list(result["bad_epochs"]["name"]) == ["blank_1"]


def test_chi2_ratio_allows_for_the_flux():
    rows = fit_rows("S", np.array([1e5, 10.0]), 10.0)
    rows["CHI2"], rows["NPIX"] = [100 * (1 + gates.CHI2_MODEL * 1e8), 1000.0], 100
    rows["FLUXERR_SRC"] = 0.0
    out = gates.add_quality(rows)
    assert out["CHI2_RATIO"].iloc[0] == pytest.approx(1.0)
    assert out["CHI2_RATIO"].iloc[1] == pytest.approx(10.0, rel=1e-3)
    assert list(gates.apply_cut(out, gates.RECOMMENDED_CUT)) == [False, True]


def test_object_host_sb_removes_the_noise_sorting():
    """Per-epoch host brightness shares the epoch's noise; binning by it fakes a bias that object values do not."""
    rng = np.random.default_rng(21)
    frames, listed, truth = [], [], []
    for k in range(300):
        name, sigma = f"F{k}", 10.0
        noise = rng.normal(0, 1, 30)
        rows = fit_rows(name, sigma * noise, sigma)
        rows.loc[:14, ["IN_WINDOW"]] = False
        rows.loc[:14, "FLUXCAL"] = np.nan
        level = 3.0 if k % 2 else 0.0                      # FLUXCAL / arcsec^2
        table = truth_rows(name, rows, np.zeros(30), sb_mag=25.0)
        table["host_sb_fluxcal"] = level + 1.0 * noise + rng.normal(0, 0.3, 30)
        table["host_sb_mag"] = 27.5 - 2.5 * np.log10(table["host_sb_fluxcal"].where(table["host_sb_fluxcal"] > 0))
        frames.append(rows)
        truth.append(table)
        listed.append({"name": name, "kind": "fake"})
    records, _ = assemble(frames, targets(listed), truth)
    records = gates.add_object_host_sb(records)
    one = records[records["name"] == "F1"]
    assert one["host_sb_obj_n"].eq(15).all() and one["host_sb_obj_fluxcal"].nunique() == 1
    dark = one.loc[~one["IN_WINDOW"], "host_sb_fluxcal"]
    assert one["host_sb_obj_fluxcal"].iloc[0] == pytest.approx(dark.mean())
    assert one["host_sb_obj_err"].iloc[0] == pytest.approx(dark.std(ddof=1) / np.sqrt(15))

    result = gates.gate_zero_flux(records, n_boot=50)
    per_epoch = result["host_epoch"][result["host_epoch"]["band"] == "r"]
    per_object = result["host"][result["host"]["band"] == "r"]
    assert np.abs(per_epoch["mean"]).max() > 0.5
    assert np.all(np.abs(per_object["mean"]) < 4 * per_object["mean_err"])


def test_object_host_sb_without_dark_epochs_leaves_the_epoch_out():
    rows = fit_rows("F", np.zeros(4), 1.0)
    table = truth_rows("F", rows, np.zeros(4))
    table["host_sb_fluxcal"] = [1.0, 2.0, 3.0, 6.0]
    records, _ = assemble([rows], targets([{"name": "F", "kind": "fake"}]), [table])
    out = gates.add_object_host_sb(records)
    np.testing.assert_allclose(out["host_sb_obj_fluxcal"], [11 / 3, 10 / 3, 3.0, 2.0])


def test_variant_comparison_on_common_epochs(tmp_path):
    """Variant B: fluxes 1 per cent higher, errors 1.1 times larger, one fit missing."""
    rng = np.random.default_rng(31)
    listed, truths, plan = [], [], []
    for folder in ("a", "b", "partial"):
        (tmp_path / folder).mkdir()
    for k in range(120):
        name = f"FAKE_{k}" if k < 110 else f"BLANK_{k}"
        true = np.where(np.arange(20) < 10, 0.0, adu(21.0) if k < 110 else 0.0)
        flux = true + rng.normal(0, 20, 20)
        rows = fit_rows(name, flux, 20.0)
        for folder, scale, inflate in (("a", 1.0, 1.0), ("b", 1.01, 1.1), ("partial", 1.0, 1.0)):
            if (folder == "b" and k == 0) or (folder == "partial" and k > 10):
                continue
            out = rows.drop(columns="name").assign(FLUXCAL=flux * scale)
            for column in ("FLUXCALERR", "FLUXERR_FIT"):
                out[column] *= inflate
            out.to_parquet(tmp_path / folder / f"{name}_r.parquet", index=False)
            (tmp_path / folder / f"{name}_r.json").write_text(json.dumps({"status": "done"}))
        listed.append({"name": name, "kind": "fake" if k < 110 else "blank"})
        if k < 110:
            table = truth_rows(name, rows, true, inject="model" if k % 2 else "transplant")
            truths.append(table)
            plan.append({"name": name, "position": "gradient" if k < 40 else "host", "offset_arcsec": float(k % 2)})
    (tmp_path / "truth").mkdir()
    for expnum, part in pd.concat(truths).groupby("expnum"):
        part.to_parquet(tmp_path / "truth" / f"faketruth_{expnum}.parquet", index=False)
    pd.DataFrame(listed + [{"name": "1234567", "kind": "sn"}]).to_csv(tmp_path / "targets.csv", index=False)
    (tmp_path / "a" / "1234567_r.parquet").write_text("not to be read")
    pd.DataFrame(plan).to_parquet(tmp_path / "plan.parquet", index=False)

    out = tmp_path / "out"
    assert gates.main(["--compare", f"A={tmp_path / 'a'}", f"B={tmp_path / 'b'}", f"C={tmp_path / 'partial'}",
                       "--targets", str(tmp_path / "targets.csv"), "--fake-truth", str(tmp_path / "truth"), "--plan",
                       str(tmp_path / "plan.parquet"), "--out-dir", str(out), "--bands", "r", "--n-boot", "50"]) == 0
    coverage = pd.read_csv(out / "variants_coverage.csv").set_index("variant")
    assert coverage.loc["B", "complete"] and not coverage.loc["C", "complete"]
    assert pd.read_csv(out / "variants_common.csv")["n_epochs"].iloc[0] == 119 * 20
    numbers = pd.read_csv(out / "variants_numbers.csv")
    everything = numbers[numbers["bin"] == "all"].set_index(["variant", "set"])
    assert everything.loc[("A", "model"), "n"] == everything.loc[("B", "model"), "n"] == 55 * 20
    shift = everything.loc[("B", "model"), "bias_mmag"] - everything.loc[("A", "model"), "bias_mmag"]
    assert shift == pytest.approx(0.01 * gates.MMAG, abs=0.5)
    ratio = pd.read_csv(out / "variants_error_ratio.csv")
    np.testing.assert_allclose(ratio.loc[ratio["variant"] == "B", "error_ratio"], 1.1)
    paired = pd.read_csv(out / "variants_paired.csv")
    lit = paired[(paired["set"] == "model") & (paired["bin"] == "all")].iloc[0]
    assert set(paired["variant"]) == {"B"}
    assert lit["mean"] == pytest.approx(0.5 * 0.01 * adu(21.0) / 20, rel=0.05)
    gradient = pd.read_csv(out / "variants_gradient.csv")
    assert set(gradient["offset_arcsec"]) == {0.0, 1.0} and set(gradient["set"]) == {"model", "transplant", "both"}
    assert (out / "variants_pull_host_total.png").stat().st_size > 0


def test_fake_cuts_and_common_error():
    """An error common to a light curve shows as between-object scatter; an artefact epoch is removed by chi2."""
    records, _ = make_fakes(bias=0.0, common=1.0)
    records["FLUXCALERR"] = records["FLUXERR_FIT"] = 30.0          # the reported error misses the common term
    table = gates.excess_error(records)
    row = table[(table["set"] == "model") & (table["bin"] == "all")].iloc[0]
    assert row["rms_within"] == pytest.approx(1.0, abs=0.05) and row["rms_common"] == pytest.approx(1.0, abs=0.2)
    assert row["rms_total"] == pytest.approx(np.sqrt(2), abs=0.12)

    bad = records.index[::97]
    records.loc[bad, "FLUXCAL"] += 3000.0
    records.loc[bad, "CHI2"] = 1e6
    cuts = gates.fake_quality_cuts(records, n_boot=20)
    every = cuts[cuts["bin"] == "all"].set_index(["cut", "set"])
    for name in ("model", "transplant"):
        assert every.loc[("none", name), "n_outliers"] > every.loc[("chi2 ratio > 3", name), "n_outliers"]
    context = gates.des_context(records, n_boot=20)
    assert list(context["sb_mag"]) == [20.5, 21.0, 22.0, 22.5, 24.5, 26.0, 26.5]
