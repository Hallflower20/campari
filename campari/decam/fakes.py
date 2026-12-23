"""Plan of fake sources: where they are, when they shine and how bright. No pixels are touched here.

A plan is one table with a row per fake. Staging asks it for magnitudes (`fakes_for_exposure`) and adds the sources
to the images (campari.decam.inject); the analysis asks it for the same magnitudes (`fake_magnitudes`).

Positions
---------
host      On a galaxy of Legacy Survey DR11, with probability proportional to surface brightness, as in DES (Kessler
          et al. 2015; Brout et al. 2019, Sec. 4.1): the galaxy is drawn with weight FLUX_R, the offset from its
          fitted light profile (TYPE, SHAPE_R, SHAPE_E1, SHAPE_E2, SERSIC). One fake per galaxy.
blank     Uniform on the CCDs, away from every catalogued source.
gradient  At fixed distances from the centres of bright galaxies, in a random direction.

Light curves
------------
With w = (t - t0) / t_fall after the peak and w = (t0 - t) / t_rise before it, relative flux is

    f(t) = (1 - w^2)^2 / (1 + s w^2)   for |w| < 1,   exactly 0 otherwise,

s = `tail` after the peak and 0 before. This is smooth, peaks at 1 and has compact support. Peak date, peak magnitude,
durations, tail and a constant magnitude offset per band are random and independent; nothing is fitted to a real
supernova. A `constant` fake has f = 1 during one observing season and 0 outside: a source that never switches off
could not be told apart from its host.

The source shines from on_start to on_end. The window of the fit, (mjd_start, mjd_end), is wider by
`window_pad_days`, so that it holds nights without light as the windows of real supernovae do (campari.decam.windows
pads by 60 d before and 200 d after the detected light). The true flux outside the window is exactly 0.

Command line::

    python -m campari.decam.fakes --exposures exposures.csv --avoid targets_all.csv --out-dir plan --seed 1
"""

import argparse
import dataclasses
import hashlib
import json
import pathlib
import re

import numpy as np
import pandas as pd

from campari.decam import targets as tg

BANDS = ("g", "r", "i", "z")
LS_COLUMNS = ("RELEASE", "BRICKID", "OBJID", "TYPE", "RA", "DEC", "FLUX_R", "SHAPE_R", "SHAPE_E1", "SHAPE_E2",
              "SERSIC", "MASKBITS")
# Legacy Survey MASKBITS that exclude a host: NPRIMARY, BRIGHT, SATUR_G/R/Z, BAILOUT, MEDIUM, GALAXY, CLUSTER, SATUR_I
LS_BAD_BITS = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x4000
SERSIC_INDEX = {"DEV": 4.0, "EXP": 1.0, "REX": 1.0}
PLAN_FILES = ("targets_fake.csv", "fakes.parquet", "windows_fake.csv")


@dataclasses.dataclass(frozen=True)
class FakeConfig:
    """Settings of a plan. Numbers of fakes are per field; distances are in arcsec."""

    n_host: int = 400
    n_blank: int = 150
    n_gradient: int = 100
    fraction_constant: float = 0.25
    fraction_transplant: float = 0.5
    jitter_px: float = 0.0            # applied to every fake
    psf_broaden: float = 0.0          # applied to model fakes
    mag_range: tuple = (19.0, 24.5)
    faint_weight: float = 3.0         # density of peak magnitudes at the faint end relative to the bright end
    rise_days: tuple = (15.0, 30.0)
    fall_days: tuple = (50.0, 150.0)
    tail: tuple = (3.0, 30.0)
    colour_spread: tuple = (0.6, 0.0, 0.3, 0.4)   # half-width of the uniform offset of each band (griz)
    window_pad_days: tuple = (50.0, 150.0)   # nights without light in the window before and after the source shines
    season_gap_days: float = 60.0
    host_mag_range: tuple = (16.0, 23.0)
    host_max_radii: float = 4.0       # largest offset from a host, in half-light radii
    gradient_mag_range: tuple = (16.0, 19.0)
    gradient_offsets: tuple = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    fake_separation: float = 15.0
    target_separation: float = 15.0
    blank_radius: float = 5.0         # no catalogued source this close to a blank position (plus 4 radii of galaxies)
    edge_px: float = 100.0
    star_g_max: float = 16.0
    excluded_detectors: tuple = ("S7", "S30", "N30")
    n_reference: int = 5              # exposures per field whose CCD footprints a position must satisfy


# ----------------------------------------------------------------------------------------------------
# Light curves
# ----------------------------------------------------------------------------------------------------
def relative_flux(params, mjd):
    """Relative flux (peak 1) of every row of a plan table at `mjd` (scalar or one value per row)."""
    mjd = np.broadcast_to(np.asarray(mjd, float), len(params))
    t0 = params["t0"].to_numpy(float)
    before = mjd < t0
    scale = np.where(before, params["t_rise"].to_numpy(float), params["t_fall"].to_numpy(float))
    w2 = ((mjd - t0) / scale) ** 2
    curve = np.clip(1 - w2, 0, None) ** 2 / (1 + np.where(before, 0.0, params["tail"].to_numpy(float)) * w2)
    top_hat = ((mjd >= params["on_start"].to_numpy(float)) & (mjd <= params["on_end"].to_numpy(float))).astype(float)
    return np.where((params["lightcurve"] == "constant").to_numpy(), top_hat, curve)


@dataclasses.dataclass
class FakePlan:
    """The table of fakes and the settings it was made with."""

    table: pd.DataFrame
    seed: int = 0
    settings: dict = dataclasses.field(default_factory=dict)

    @property
    def targets(self):
        """Target list in the shared format."""
        return self.table.assign(kind="fake").loc[:, list(tg.TARGET_COLUMNS)]

    @property
    def windows(self):
        return self.table[["name", "mjd_start", "mjd_end"]].assign(source="fake")

    @property
    def digest(self):
        """Identity of the plan, for shard attributes: hash of seed and table."""
        text = f"{self.seed}\n{self.table.to_csv(index=False, float_format='%.12g')}"
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def write(self, directory):
        """Write the target list, the parameter table and the windows. Returns their paths."""
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = [directory / name for name in PLAN_FILES]
        tg.write_targets(paths[0], self.targets)
        out = self.table.copy()
        out.attrs = {"seed": int(self.seed), "settings": json.dumps(self.settings), "digest": self.digest}
        out.to_parquet(paths[1], index=False)
        self.windows.to_csv(paths[2], index=False, float_format="%.6f")
        return paths


def read_plan(path):
    """Read a plan from its directory or its fakes.parquet."""
    path = pathlib.Path(path)
    table = pd.read_parquet(path / PLAN_FILES[1] if path.is_dir() else path)
    attrs, table.attrs = table.attrs, {}
    plan = FakePlan(table, int(attrs["seed"]), json.loads(attrs["settings"]))
    if plan.digest != attrs["digest"]:
        raise ValueError(f"{path}: the table does not match its digest")
    return plan


def _rows(plan, names):
    index = pd.Index(plan.table["name"]).get_indexer(np.asarray(names, dtype=object))
    if (index < 0).any():
        raise KeyError(f"not in the plan: {[str(n) for n in np.asarray(names)[index < 0][:5]]}")
    return plan.table.iloc[index].reset_index(drop=True)


def fake_magnitudes(plan, names, mjd, band):
    """Magnitude of each named fake at `mjd` (scalar or one per name) in one band; +inf where the flux is 0."""
    if band not in BANDS:
        raise ValueError(f"no fakes in band {band!r}")
    rows = _rows(plan, names)
    flux = relative_flux(rows, mjd)
    with np.errstate(divide="ignore"):
        return rows["mag_peak"].to_numpy(float) + rows["dm_" + band].to_numpy(float) - 2.5 * np.log10(flux)


def fakes_for_exposure(plan, hits, mjd, band):
    """The `fakes` argument of inject.inject_fakes for one exposure.

    `hits` is a table with name, x and y, e.g. the kind == "fake" rows returned by targets.targets_on_ccd.
    """
    rows = _rows(plan, hits["name"].to_numpy())
    return pd.DataFrame({
        "name": rows["name"], "x": hits["x"].to_numpy(float), "y": hits["y"].to_numpy(float),
        "mag": fake_magnitudes(plan, rows["name"].to_numpy(), mjd, band), "inject": rows["inject"],
        "jitter_px": rows["jitter_px"], "psf_broaden": rows["psf_broaden"]})


# ----------------------------------------------------------------------------------------------------
# Exposure dates
# ----------------------------------------------------------------------------------------------------
def exposure_mjds(exposures):
    """MJD of each row of an exposure list: the mjd column, else the note of the pilot lists, else caldat."""
    if "mjd" in exposures:
        return exposures["mjd"].to_numpy(float)
    from astropy.time import Time

    # A night with calendar date D ends around 0h UT of D + 1.
    mjd = Time([str(d) for d in exposures["caldat"]], format="iso").mjd + 1.2
    if "mjd_or_caldat_note" in exposures:
        for k, note in enumerate(exposures["mjd_or_caldat_note"]):
            m = re.search(r"mjd\w*=(\d+\.\d+)", str(note))
            if m:
                mjd[k] = float(m.group(1))
    return mjd


def observing_seasons(mjd, gap_days=60.0):
    """(first, last) MJD of each run of dates without a gap longer than gap_days."""
    mjd = np.sort(np.asarray(mjd, float))
    if not len(mjd):
        raise ValueError("no exposures")
    breaks = np.flatnonzero(np.diff(mjd) > gap_days)
    return list(zip(mjd[np.r_[0, breaks + 1]], mjd[np.r_[breaks, len(mjd) - 1]]))


# ----------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------
class TangentPlane:
    """East and north offsets in arcsec from a centre."""

    def __init__(self, ra, dec):
        self.ra, self.dec = float(ra), float(dec)
        self._a, self._d = np.radians([self.ra, self.dec])

    def forward(self, ra, dec):
        a, d = np.radians(np.asarray(ra, float)) - self._a, np.radians(np.asarray(dec, float))
        c = np.sin(self._d) * np.sin(d) + np.cos(self._d) * np.cos(d) * np.cos(a)
        east = np.cos(d) * np.sin(a) / c
        north = (np.cos(self._d) * np.sin(d) - np.sin(self._d) * np.cos(d) * np.cos(a)) / c
        return np.degrees(east) * 3600, np.degrees(north) * 3600

    def inverse(self, east, north):
        x, y = np.radians(np.asarray(east, float) / 3600), np.radians(np.asarray(north, float) / 3600)
        den = np.cos(self._d) - y * np.sin(self._d)
        ra = self._a + np.arctan2(x, den)
        dec = np.arctan2(np.sin(self._d) + y * np.cos(self._d), np.hypot(x, den))
        return np.degrees(ra) % 360.0, np.degrees(dec)


class Footprint:
    """CCDs of a few reference exposures of one field, from the WCS in the raw headers."""

    def __init__(self, exposures, excluded=()):
        """exposures: list of lists of CCD headers."""
        self.exposures = [[h for h in headers if str(h.get("DETPOS", "")).strip() not in excluded]
                          for headers in exposures]
        centres = np.array([tg.as_wcs(h).all_pix2world([[h["NAXIS1"] / 2, h["NAXIS2"] / 2]], 0)[0]
                            for h in self.exposures[0]])
        ra0 = centres[0, 0]
        self.ra = float((ra0 + np.mean((centres[:, 0] - ra0 + 180) % 360 - 180)) % 360)
        self.dec = float(centres[:, 1].mean())

    @classmethod
    def read(cls, image_paths, excluded=()):
        from astropy.io import fits
        from decam_cosmology.pixels.sky import sanitize_cunit

        exposures = []
        for path in image_paths:
            headers = []
            with fits.open(path, memmap=False) as hdul:
                for hdu in hdul[1:]:
                    header = hdu.header.copy()
                    if str(header.get("DETPOS", "")).strip():
                        sanitize_cunit(header)
                        headers.append(header)
            exposures.append(headers)
        return cls(exposures, excluded)

    def contains(self, ra, dec, margin_px):
        """True where a position lies at least margin_px inside a CCD in every reference exposure."""
        points = pd.DataFrame({"ra": np.atleast_1d(ra), "dec": np.atleast_1d(dec)})
        ok = np.ones(len(points), bool)
        for headers in self.exposures:
            on = np.zeros(len(points), bool)
            for h in headers:
                left = np.flatnonzero(ok & ~on)
                hits = tg.targets_on_ccd(h, (h["NAXIS2"], h["NAXIS1"]), points.iloc[left], -margin_px)
                on[hits.index] = True
            ok &= on
        return ok


def draw_profile_offsets(rng, radius, e1, e2, sersic, max_radii=4.0):
    """Offsets (east, north) and elliptical radius drawn from Sersic light profiles.

    Legacy Survey conventions: `radius` is the half-light radius along the major axis, |e| = (a - b) / (a + b), and
    the position angle 0.5 arctan2(e2, e1) runs from north through east.
    """
    from scipy.special import gammainc, gammaincinv

    radius, e1, e2, n = (np.asarray(v, float) for v in (radius, e1, e2, sersic))
    b = gammaincinv(2 * n, 0.5)
    light = rng.uniform(size=len(radius)) * gammainc(2 * n, b * max_radii ** (1 / n))
    scaled = (gammaincinv(2 * n, light) / b) ** n
    ellipticity = np.clip(np.hypot(e1, e2), 0, 0.99)
    axis_ratio = (1 - ellipticity) / (1 + ellipticity)
    pa = 0.5 * np.arctan2(e2, e1)
    phase = rng.uniform(0, 2 * np.pi, len(radius))
    major, minor = scaled * radius * np.cos(phase), scaled * radius * axis_ratio * np.sin(phase)
    return major * np.sin(pa) + minor * np.cos(pa), major * np.cos(pa) - minor * np.sin(pa), scaled


# ----------------------------------------------------------------------------------------------------
# Catalogues
# ----------------------------------------------------------------------------------------------------
def load_sources(ra, dec, radius_deg):
    """Every Legacy Survey DR11 source in a cone, with r magnitude, Sersic index and a flag for usable hosts."""
    from decam_cosmology.calibration import catalogs as cat

    raw = cat.read_cone(cat.root_path() / cat.LS11_CATALOG_RELATIVE, LS_COLUMNS, ra, dec, radius_deg, "RA", "DEC")
    kind = raw["TYPE"].astype(str).str.strip()
    raw = raw[(kind != "DUP") & ((raw["MASKBITS"].to_numpy(np.int64) & 1) == 0)]
    kind = raw["TYPE"].astype(str).str.strip().to_numpy()
    flux = raw["FLUX_R"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.nan)
    n = np.array([SERSIC_INDEX.get(k, np.nan) for k in kind])
    n = np.where(kind == "SER", raw["SERSIC"].to_numpy(float), n)
    size = raw["SHAPE_R"].to_numpy(float)
    host = np.isfinite(n) & (n > 0.3) & (size > 0) & ((raw["MASKBITS"].to_numpy(np.int64) & LS_BAD_BITS) == 0)
    ids = [f"{r}:{b}:{o}" for r, b, o in zip(raw["RELEASE"], raw["BRICKID"], raw["OBJID"])]
    return pd.DataFrame({
        "id": ids, "ra": raw["RA"].to_numpy(float), "dec": raw["DEC"].to_numpy(float), "flux": flux, "mag": mag,
        "radius": np.where(np.isfinite(size), size, 0.0), "e1": raw["SHAPE_E1"].to_numpy(float),
        "e2": raw["SHAPE_E2"].to_numpy(float), "sersic": n, "host": host & np.isfinite(mag)}).reset_index(drop=True)


def load_bright_stars(ra, dec, radius_deg, g_max):
    """Gaia DR4 stars brighter than g_max with the radius (arcsec) to keep clear around each.

    The radius is the Legacy Survey's own for its bright-star mask, 1630 * 1.396^-G arcsec, at least 10.
    """
    from decam_cosmology.calibration import catalogs as cat

    path = cat.root_path() / cat.gaia_release_info("dr4")["relative"]
    stars = cat.read_cone(path, ["ra", "dec", "phot_g_mean_mag"], ra, dec, radius_deg, "ra", "dec")
    g = stars["phot_g_mean_mag"].to_numpy(float)
    stars = stars[g < g_max]
    g = g[g < g_max]
    return pd.DataFrame({"ra": stars["ra"].to_numpy(float), "dec": stars["dec"].to_numpy(float),
                         "clear": np.maximum(10.0, 1630.0 * 1.396 ** (-g))})


# ----------------------------------------------------------------------------------------------------
# Building a plan
# ----------------------------------------------------------------------------------------------------
class _Sky:
    """Accepts positions of one field one batch at a time and keeps them apart from everything to be avoided."""

    def __init__(self, footprint, sources, stars, avoid, config):
        from scipy.spatial import cKDTree

        self.plane = TangentPlane(footprint.ra, footprint.dec)
        self.footprint, self.config = footprint, config
        self.sources = np.column_stack(self.plane.forward(sources["ra"], sources["dec"]))
        self.star_xy = np.column_stack(self.plane.forward(stars["ra"], stars["dec"]))
        self.star_clear = stars["clear"].to_numpy(float)
        near = tg._separation(avoid["ra"], avoid["dec"], footprint.ra, footprint.dec) < 3.0
        self.avoid = cKDTree(np.column_stack(self.plane.forward(avoid["ra"][near], avoid["dec"][near])).reshape(-1, 2))
        self.star_tree = cKDTree(self.star_xy.reshape(-1, 2))
        # Radius to keep clear around each source for a blank position.
        self.source_clear = config.blank_radius + 4 * np.clip(sources["radius"].to_numpy(float), 0, 10)
        self.source_tree = cKDTree(self.sources.reshape(-1, 2))
        self.taken = np.empty((0, 2))

    @staticmethod
    def _too_close(tree, points, clear, xy):
        if not len(points):
            return np.zeros(len(xy), bool)
        hits = tree.query_ball_point(xy, float(np.max(clear)))
        return np.array([bool(h) and bool((np.hypot(*(points[h] - p).T) < clear[h]).any())
                         for h, p in zip(hits, xy)], bool)

    def usable(self, xy, blank=False):
        """Everything but the mutual separation of fakes."""
        ok = np.isfinite(xy).all(axis=1)
        if self.avoid.n:
            ok &= self.avoid.query(np.where(ok[:, None], xy, 1e9))[0] >= self.config.target_separation
        ok &= ~self._too_close(self.star_tree, self.star_xy, self.star_clear, xy)
        if blank:
            ok &= ~self._too_close(self.source_tree, self.sources, self.source_clear, xy)
        idx = np.flatnonzero(ok)
        ok[idx] = self.footprint.contains(*self.plane.inverse(*xy[idx].T), self.config.edge_px)
        return ok

    def take(self, xy, limit):
        """Accept up to `limit` positions, in order, that keep their distance from all fakes. Returns indices."""
        kept = []
        for k, p in enumerate(xy):
            if len(kept) == limit:
                break
            if not len(self.taken) or np.hypot(*(self.taken - p).T).min() >= self.config.fake_separation:
                self.taken = np.vstack([self.taken, p])
                kept.append(k)
        return np.array(kept, int)


def draw_positions(rng, footprint, sources, stars, avoid, config, radius_deg):
    """Positions of the fakes of one field: ra, dec, position kind and the host they sit on."""
    sky = _Sky(footprint, sources, stars, avoid, config)
    parts = []

    def add(kind, xy, limit, host=None, offset=None, offset_radii=None):
        kept = sky.take(xy, limit)
        ra, dec = sky.plane.inverse(*xy[kept].T)
        part = pd.DataFrame({"ra": ra, "dec": dec, "position": kind, "host_id": "", "host_mag_r": np.nan,
                             "host_radius": np.nan, "host_sersic": np.nan, "offset_arcsec": np.nan,
                             "offset_radii": np.nan})
        if host is not None:
            h = host.iloc[kept]
            part["host_id"], part["host_mag_r"] = h["id"].to_numpy(), h["mag"].to_numpy()
            part["host_radius"], part["host_sersic"] = h["radius"].to_numpy(), h["sersic"].to_numpy()
            part["offset_arcsec"], part["offset_radii"] = offset[kept], offset_radii[kept]
        parts.append(part)
        return len(kept)

    def ranked_hosts(mag_range, weights):
        """Galaxies in a random order that amounts to weighted sampling without replacement."""
        pool = sources[sources["host"] & sources["mag"].between(*mag_range)]
        # Efraimidis-Spirakis keys.
        key = rng.exponential(size=len(pool)) / (pool["flux"].to_numpy(float) if weights else 1.0)
        return pool.iloc[np.argsort(key)]

    # The controlled set comes first: bright galaxies are few.
    if config.n_gradient:
        host = ranked_hosts(config.gradient_mag_range, False).iloc[:20 * config.n_gradient]
        offset = np.resize(np.asarray(config.gradient_offsets, float), len(host))
        angle = rng.uniform(0, 2 * np.pi, len(host))
        xy = (np.column_stack(sky.plane.forward(host["ra"], host["dec"]))
              + offset[:, None] * np.column_stack([np.sin(angle), np.cos(angle)]))
        ok = sky.usable(xy)
        host, offset, xy = host[ok], offset[ok], xy[ok]
        # Equal numbers at every offset: interleave the offsets.
        turn = pd.Series(offset).groupby(offset).cumcount().to_numpy()
        order = np.lexsort((offset, turn))
        host, offset, xy = host.iloc[order], offset[order], xy[order]
        add("gradient", xy, config.n_gradient, host, offset, offset / host["radius"].to_numpy())
    used = set(parts[0]["host_id"]) if parts else set()

    if config.n_host:
        host = ranked_hosts(config.host_mag_range, True)
        host = host[~host["id"].isin(used)].iloc[:20 * config.n_host]
        east, north, scaled = draw_profile_offsets(rng, host["radius"], host["e1"], host["e2"], host["sersic"],
                                                   config.host_max_radii)
        xy = np.column_stack(sky.plane.forward(host["ra"], host["dec"])) + np.column_stack([east, north])
        ok = sky.usable(xy)
        add("host", xy[ok], config.n_host, host[ok], np.hypot(east, north)[ok], scaled[ok])

    missing = config.n_blank
    for _ in range(50):
        if missing <= 0:
            break
        n = max(500, 20 * missing)
        r, angle = radius_deg * 3600 * np.sqrt(rng.uniform(size=n)), rng.uniform(0, 2 * np.pi, n)
        xy = np.column_stack([r * np.sin(angle), r * np.cos(angle)])
        missing -= add("blank", xy[sky.usable(xy, blank=True)], missing)
    return pd.concat(parts, ignore_index=True)


def draw_lightcurves(rng, n, seasons, config):
    """Random light-curve parameters of n fakes."""
    start, end = np.array(seasons, float).T
    length = np.maximum(end - start, 1.0)
    season = rng.choice(len(start), size=n, p=length / length.sum())
    t0 = rng.uniform(start[season], end[season])
    constant = rng.uniform(size=n) < config.fraction_constant
    rise, fall = rng.uniform(*config.rise_days, n), rng.uniform(*config.fall_days, n)
    tail = np.exp(rng.uniform(*np.log(config.tail), n))

    # Peak magnitudes: density rises linearly from 1 at the bright end to faint_weight at the faint end.
    u, k = rng.uniform(size=n), config.faint_weight - 1.0
    fraction = u if k == 0 else (np.sqrt(1 + u * k * (k + 2)) - 1) / k
    lo, hi = config.mag_range
    out = pd.DataFrame({
        "lightcurve": np.where(constant, "constant", "transient"), "mag_peak": lo + fraction * (hi - lo), "t0": t0,
        "t_rise": rise, "t_fall": fall, "tail": tail,
        "on_start": np.where(constant, start[season] - 1, t0 - rise),
        "on_end": np.where(constant, end[season] + 1, t0 + fall)})
    out["mjd_start"] = out["on_start"] - config.window_pad_days[0]
    out["mjd_end"] = out["on_end"] + config.window_pad_days[1]
    for band, spread in zip(BANDS, config.colour_spread):
        out["dm_" + band] = rng.uniform(-spread, spread, n)
    return out


def make_plan(positions, seasons, config, seed, start_index=0):
    """Attach light curves and injection settings to the positions of one field (column `field` required)."""
    rng = np.random.default_rng([int(seed), 1, start_index])
    n = len(positions)
    positions = positions.iloc[rng.permutation(n)].reset_index(drop=True)
    curves = draw_lightcurves(rng, n, seasons, config)
    transplant = rng.uniform(size=n) < config.fraction_transplant
    table = pd.concat([positions, curves], axis=1)
    table["inject"] = np.where(transplant, "transplant", "model")
    table["jitter_px"] = float(config.jitter_px)
    table["psf_broaden"] = np.where(transplant, 0.0, float(config.psf_broaden))
    table.insert(0, "name", [f"FAKE_{table['field'][i]}_{start_index + i:05d}" for i in range(n)])
    return table


def build_plan(exposures, avoid, config=None, seed=0, radius_deg=1.05):
    """Plan for every field of an exposure list.

    Parameters
    ----------
    exposures : exposure table (campari.decam.targets) with raw image paths; dates set the observing seasons
    avoid : target table of the real targets
    """
    config = config or FakeConfig()
    parts, index = [], 0
    for number, (field, rows) in enumerate(exposures.groupby("field", sort=True)):
        rng = np.random.default_rng([int(seed), 0, number])
        pick = np.unique(np.linspace(0, len(rows) - 1, config.n_reference).round().astype(int))
        footprint = Footprint.read(rows["image_path"].iloc[pick], config.excluded_detectors)
        sources = load_sources(footprint.ra, footprint.dec, radius_deg + 0.02)
        stars = load_bright_stars(footprint.ra, footprint.dec, radius_deg + 0.1, config.star_g_max)
        positions = draw_positions(rng, footprint, sources, stars, avoid, config, radius_deg)
        positions["field"] = str(field)
        seasons = observing_seasons(exposure_mjds(rows), config.season_gap_days)
        parts.append(make_plan(positions, seasons, config, seed, index))
        index += len(positions)
    settings = json.loads(json.dumps(dataclasses.asdict(config)))
    settings["host_catalogue"] = "Legacy Survey DR11 south"
    return FakePlan(pd.concat(parts, ignore_index=True), int(seed), settings)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.fakes", description=__doc__.split("\n")[0])
    parser.add_argument("--exposures", required=True, help="exposure list (CSV)")
    parser.add_argument("--avoid", required=True, help="target list of the real targets (CSV)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--settings", help="YAML file overriding FakeConfig fields")
    args = parser.parse_args(argv)
    options = {}
    if args.settings:
        import yaml

        options = yaml.safe_load(pathlib.Path(args.settings).read_text()) or {}
    options = {k: tuple(v) if isinstance(v, list) else v for k, v in options.items()}
    plan = build_plan(tg.read_exposures(args.exposures), tg.read_targets(args.avoid), FakeConfig(**options), args.seed)
    paths = plan.write(args.out_dir)
    print(plan.table.groupby(["field", "position", "inject", "lightcurve"]).size().to_string())
    print(f"plan {plan.digest}:", *paths)


if __name__ == "__main__":
    main()
