import numpy as np
import pandas as pd
import pytest

from campari.decam import fakes as fk
from campari.decam import targets as tg
from campari.decam.tests.test_targets import ccd_header, target_table

SEASONS = [(56536.0, 56697.0), (56890.0, 57052.0)]
CONFIG = fk.FakeConfig(n_host=60, n_blank=30, n_gradient=16)


def header(detpos="N4", **kwargs):
    h = ccd_header(**kwargs)
    h["DETPOS"] = detpos
    return h


def sky_tables(rng, footprint, n=4000):
    """Sources, bright stars and real targets on one CCD."""
    plane = fk.TangentPlane(footprint.ra, footprint.dec)
    ra, dec = plane.inverse(rng.uniform(-600, 600, n), rng.uniform(-600, 600, n))
    mag = rng.uniform(16.5, 24, n)
    sources = pd.DataFrame({"id": [f"g{i}" for i in range(n)], "ra": ra, "dec": dec, "flux": 10 ** (0.4 * (22.5 - mag)),
                            "mag": mag, "radius": rng.uniform(0.3, 2.0, n), "e1": rng.uniform(-0.3, 0.3, n),
                            "e2": 0.0, "sersic": 1.0, "host": rng.uniform(size=n) < 0.7})
    sra, sdec = plane.inverse(rng.uniform(-500, 500, 5), rng.uniform(-500, 500, 5))
    stars = pd.DataFrame({"ra": sra, "dec": sdec, "clear": 40.0})
    avoid = target_table(*plane.inverse(rng.uniform(-500, 500, 20), rng.uniform(-500, 500, 20)))
    return sources, stars, avoid


@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(8)
    footprint = fk.Footprint([[header(), header("S7", dec=-0.6)]], excluded=("S7",))
    sources, stars, avoid = sky_tables(rng, footprint)
    positions = fk.draw_positions(np.random.default_rng(1), footprint, sources, stars, avoid, CONFIG, 0.2)
    return footprint, sources, stars, avoid, positions.assign(field="S1")


@pytest.fixture(scope="module")
def plan(field):
    return fk.FakePlan(fk.make_plan(field[-1], SEASONS, CONFIG, seed=4), 4, {"n_host": 60})


def test_tangent_plane_round_trip():
    plane = fk.TangentPlane(359.99, -28.0)
    east, north = np.array([0.0, 100.0, -3000.0]), np.array([0.0, -50.0, 2500.0])
    ra, dec = plane.inverse(east, north)
    np.testing.assert_allclose(plane.forward(ra, dec), [east, north], atol=1e-6)
    np.testing.assert_allclose(tg._separation(ra[1], dec[1], 359.99, -28.0) * 3600, np.hypot(100, 50), rtol=1e-6)


def test_positions_keep_their_distances(field):
    footprint, sources, stars, avoid, pos = field
    assert pos["position"].value_counts().to_dict() == {"host": 60, "blank": 30, "gradient": 16}
    sep = np.array([tg._separation(pos["ra"], pos["dec"], r, d) for r, d in zip(pos["ra"], pos["dec"])]) * 3600
    assert sep[~np.eye(len(pos), dtype=bool)].min() >= CONFIG.fake_separation - 0.01
    for table, limit in ((avoid, CONFIG.target_separation), (stars, 40.0)):
        assert min(tg._separation(table["ra"], table["dec"], r, d).min() * 3600
                   for r, d in zip(pos["ra"], pos["dec"])) >= limit - 0.01
    blank = pos[pos["position"] == "blank"]
    assert min(tg._separation(sources["ra"], sources["dec"], r, d).min() * 3600
               for r, d in zip(blank["ra"], blank["dec"])) >= CONFIG.blank_radius - 0.01
    assert footprint.contains(pos["ra"], pos["dec"], CONFIG.edge_px).all()


def test_hosts_and_offsets(field):
    _, sources, _, _, pos = field
    on = pos[pos["position"] != "blank"].merge(sources, left_on="host_id", right_on="id", suffixes=("", "_s"))
    assert on["host"].all() and on["host_id"].is_unique
    dist = [tg._separation(a, b, c, d) * 3600 for a, b, c, d in zip(on["ra"], on["dec"], on["ra_s"], on["dec_s"])]
    np.testing.assert_allclose(dist, on["offset_arcsec"], atol=2e-3)
    gradient = on[on["position"] == "gradient"]
    assert set(gradient["offset_arcsec"]) == set(CONFIG.gradient_offsets)
    assert gradient["host_mag_r"].between(*CONFIG.gradient_mag_range).all()
    # Hosts are drawn by flux: they are much brighter than the pool.
    host = on[on["position"] == "host"]
    assert host["host_mag_r"].median() < sources.loc[sources["host"], "mag"].median() - 1


@pytest.mark.parametrize("n", [1.0, 4.0])
def test_offsets_follow_the_light_profile(n):
    rng = np.random.default_rng(0)
    size = 40000
    e = 0.25                                            # axis ratio 0.6
    east, north, scaled = fk.draw_profile_offsets(rng, np.full(size, 2.0), np.full(size, e), np.zeros(size),
                                                  np.full(size, n), max_radii=50.0)
    assert abs((scaled < 1).mean() - 0.5) < 0.015       # half the light within the half-light radius
    np.testing.assert_allclose(np.hypot(east / 0.6, north), 2 * scaled, rtol=1e-9)   # major axis to the north
    inner = scaled < 3
    np.testing.assert_allclose(east[inner].std() / north[inner].std(), 0.6, rtol=0.03)
    assert fk.draw_profile_offsets(rng, np.full(size, 2.0), np.zeros(size), np.zeros(size), np.full(size, n),
                                   max_radii=4.0)[2].max() <= 4.0


def test_flux_is_zero_outside_the_window(plan):
    table = plan.table
    names = table["name"].to_numpy()
    assert ((table["mjd_start"] < table["on_start"]) & (table["on_end"] < table["mjd_end"])).all()
    for outside in (table["on_start"] - 1e-6, table["on_end"] + 1e-6, table["mjd_start"], table["mjd_end"]):
        assert np.isposinf(fk.fake_magnitudes(plan, names, outside.to_numpy(), "r")).all()
    peak = fk.fake_magnitudes(plan, names, table["t0"].to_numpy(), "g")
    np.testing.assert_allclose(peak, table["mag_peak"] + table["dm_g"], atol=1e-12)
    times = np.linspace(56400, 57500, 4000)
    curves = np.array([fk.relative_flux(table, t) for t in times])
    assert curves.max() <= 1 and curves.min() == 0
    transient = (table["lightcurve"] == "transient").to_numpy()
    assert np.abs(np.diff(curves[:, transient], axis=0)).max() < 0.05          # continuous
    assert set(np.unique(curves[:, ~transient])) == {0.0, 1.0}


def test_magnitude_distribution():
    rng = np.random.default_rng(2)
    curves = fk.draw_lightcurves(rng, 40000, SEASONS, CONFIG)
    count, _ = np.histogram(curves["mag_peak"], np.linspace(19, 24.5, 12))
    assert count.sum() == 40000
    np.testing.assert_allclose(count[-1] / count[0], 3 * (1 - 1 / 33) / (1 + 1 / 11), rtol=0.1)
    inside = np.zeros(len(curves), bool)
    for lo, hi in SEASONS:
        inside |= curves["t0"].between(lo, hi).to_numpy()
    assert inside.all()


def test_plan_is_reproducible_and_survives_the_disk(field, plan, tmp_path):
    again = fk.FakePlan(fk.make_plan(field[-1], SEASONS, CONFIG, seed=4), 4)
    assert again.digest == plan.digest
    assert fk.FakePlan(fk.make_plan(field[-1], SEASONS, CONFIG, seed=5), 5).digest != plan.digest
    paths = plan.write(tmp_path)
    back = fk.read_plan(tmp_path)
    pd.testing.assert_frame_equal(back.table, plan.table)
    assert (back.seed, back.settings, back.digest) == (plan.seed, plan.settings, plan.digest)
    targets = tg.read_targets(paths[0])
    assert set(targets["kind"]) == {"fake"} and list(targets["name"]) == list(plan.table["name"])
    assert list(pd.read_csv(paths[2]).columns) == ["name", "mjd_start", "mjd_end", "source"]


def test_rows_for_an_exposure(plan):
    hits = tg.targets_on_ccd(header(), (4094, 2046), plan.targets)
    rows = fk.fakes_for_exposure(plan, hits, 56600.0, "i")
    assert list(rows["name"]) == list(hits["name"])
    assert np.isposinf(rows["mag"]).any() and np.isfinite(rows["mag"]).any()
    with pytest.raises(KeyError):
        fk.fake_magnitudes(plan, ["nobody"], 56600.0, "i")
    with pytest.raises(ValueError):
        fk.fake_magnitudes(plan, hits["name"], 56600.0, "Y")


def test_exposure_dates_and_seasons():
    table = pd.DataFrame({"caldat": ["2013-08-31", "2013-10-01", "2014-09-01"],
                          "mjd_or_caldat_note": ["mjd_from_filename=56536.25712", "", "none"]})
    mjd = fk.exposure_mjds(table)
    np.testing.assert_allclose(mjd, [56536.25712, 56567.2, 56902.2])
    assert fk.observing_seasons(mjd) == [(mjd[0], mjd[1]), (mjd[2], mjd[2])]


# ----------------------------------------------------------------------------------------------------
# Plans per supernova
# ----------------------------------------------------------------------------------------------------
SITE = {"name": "2024abc", "field": "D2024abc", "ra": 150.0, "dec": -20.0, "run_start": 60300.0, "run_end": 60340.0,
        "mjd_start": 60240.0, "mjd_end": 60515.0}


@pytest.fixture(scope="module")
def site():
    """A supernova 7 arcsec from the nucleus of a large galaxy, with other galaxies around it."""
    rng = np.random.default_rng(3)
    plane = fk.TangentPlane(SITE["ra"], SITE["dec"])
    n = 120
    host_ra, host_dec = plane.inverse(5.0, 5.0)
    ra, dec = plane.inverse(rng.uniform(-300, 300, n), rng.uniform(-300, 300, n))
    mag = np.r_[14.5, rng.uniform(14.5, 21, n)]
    sources = pd.DataFrame({
        "id": [f"g{i}" for i in range(n + 1)], "ra": np.r_[host_ra, ra], "dec": np.r_[host_dec, dec],
        "flux": 10 ** (0.4 * (22.5 - mag)), "mag": mag, "radius": np.r_[8.0, 0.5 + 10 ** (0.2 * (17 - mag[1:]))],
        "e1": 0.2, "e2": -0.1, "sersic": 1.0, "host": True})
    pairs = pd.DataFrame({"name": SITE["name"], "x": np.r_[np.full(9, 1000.0), 1200.0], "y": 2000.0, "det": "N4",
                          "in_window": np.arange(10) < 5})
    return SITE | {"host_ra": float(host_ra), "host_dec": float(host_dec)}, sources, pairs


@pytest.fixture(scope="module")
def site_plan(site):
    row, sources, pairs = site
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fk, "load_sources", lambda *a: sources)
        patch.setattr(fk, "load_bright_stars", lambda *a: pd.DataFrame({"ra": [], "dec": [], "clear": []}, dtype=float))
        plane = fk.TangentPlane(row["ra"], row["dec"])
        avoid = target_table(*plane.inverse(np.array([0.0, 60.0]), np.array([0.0, 0.0])))
        avoid["name"] = [row["name"], "STAR"]
        return fk.build_site_plan(pd.DataFrame([row]), pairs, avoid, seed=5)


def test_ellipse_components_round_trip():
    q, pa = fk.ellipse(0.2, -0.1)
    east, north = fk.from_major_minor(*fk.to_major_minor(3.0, -2.0, q, pa), q, pa)
    np.testing.assert_allclose([east, north], [3.0, -2.0])


def test_surface_brightness_inverts_and_integrates():
    source = pd.DataFrame({"flux": [100.0], "radius": [4.0], "e1": [0.0], "e2": [0.0], "sersic": [1.0]})
    assert np.isnan(fk.radius_of_brightness(source, [18.0])[0])      # brighter than its centre
    for mag in (22.0, 24.0):
        r = float(fk.radius_of_brightness(source, [mag])[0]) * 4.0
        np.testing.assert_allclose(fk.surface_brightness(source, np.zeros((1, 2)), [(r, 0.0)], smear=1e-3), mag, atol=1e-3)
    r = np.arange(0.05, 60, 0.1)
    light = 10 ** (0.4 * (22.5 - fk.surface_brightness(source, np.zeros((1, 2)), [(v, 0.0) for v in r], smear=1e-3)))
    np.testing.assert_allclose((light * 2 * np.pi * r * 0.1).sum(), 100.0, rtol=0.01)
    assert np.isposinf(fk.surface_brightness(source, np.zeros((1, 2)), [(500.0, 0.0)]))


def test_site_footprint_follows_the_ccd():
    plane = fk.TangentPlane(150.0, -20.0)
    # Supernova 100 px from the low-x edge (north) and mid-way in y.
    foot = fk.SiteFootprint(150.0, -20.0, [100.0, 100.0], [2000.0, 2000.0], [True, False], (0.7, 0.5))
    ra, dec = plane.inverse(np.array([0.0, 0.0, 400.0, 600.0]), np.array([20.0, -100.0, 0.0, 0.0]))
    assert foot.contains(ra, dec, 50).tolist() == [False, True, True, False]


def test_site_fakes_sit_where_they_should(site, site_plan):
    row, _, _ = site
    config, table = fk.SiteConfig(), site_plan.table
    count = table["position"].value_counts()
    assert count["mirror"] == config.n_mirror and count["bright"] == config.n_bright and count["twin"] == config.n_twin
    from_sn = tg._separation(table["ra"], table["dec"], row["ra"], row["dec"]) * 3600
    close = table["position"].isin(["mirror", "twin", "bright"])
    assert from_sn[close].min() >= config.supernova_separation - 0.01
    assert from_sn[~close].min() >= config.target_separation - 0.01
    sep = np.array([tg._separation(table["ra"], table["dec"], r, d) for r, d in zip(table["ra"], table["dec"])]) * 3600
    assert sep[~np.eye(len(table), dtype=bool)].min() >= config.fake_separation - 0.01
    matched = table[table["position"].isin(["mirror", "twin"])]
    assert (matched["sb_model"] - matched["sb_supernova"]).abs().max() <= config.sb_tolerance
    assert (table.loc[table["position"] == "mirror", "host_id"] == "g0").all()
    bright = table.loc[table["position"] == "bright", "sb_model"]
    assert bright.between(config.bright_sb_range[0] - 0.4, config.bright_sb_range[1] + 0.4).all()


def test_site_light_curves_stay_in_the_window(site, site_plan):
    row, table = site[0], site_plan.table
    assert (table["mjd_start"] == row["mjd_start"]).all() and (table["mjd_end"] == row["mjd_end"]).all()
    assert (table["on_start"] > row["mjd_start"]).all() and (table["on_end"] < row["mjd_end"]).all()
    assert table["t0"].between(row["run_start"], row["run_end"]).all()
    names = table["name"].to_numpy()
    for outside in (row["mjd_start"], row["mjd_end"]):
        assert np.isposinf(fk.fake_magnitudes(site_plan, names, outside, "r")).all()
    assert np.isfinite(fk.fake_magnitudes(site_plan, names, table["t0"].to_numpy(), "r")).all()
    assert (table.loc[table["inject"] == "transplant", "mag_peak"] >= fk.SiteConfig().transplant_mag_min).all()
    with pytest.raises(ValueError):
        fk.make_site_table(table.iloc[:3], row | {"run_end": 60600.0}, fk.SiteConfig(), 1)
