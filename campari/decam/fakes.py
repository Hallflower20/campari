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

Sites
-----
For a sample of isolated supernovae (DEBASS), each with its own few exposures, `build_site_plan` plans around every
supernova instead of over a wide field. Three more kinds of position put fakes where such supernovae are, on bright
extended galaxies:

mirror    On the supernova's own host, on the ellipse of the light profile that goes through the supernova: the same
          surface brightness on another side of the nucleus.
twin      On another galaxy near the supernova, where its surface brightness equals that at the supernova.
bright    On a galaxy, the supernova's host included, at a surface brightness drawn from `bright_sb_range`.

The source shines during the supernova's run of science epochs, and the window of the fit is the supernova's own, so
that the same exposures anchor the scene. SiteConfig holds the settings.

Command line::

    python -m campari.decam.fakes --exposures exposures.csv --avoid targets_all.csv --out-dir plan --seed 1
    python -m campari.decam.fakes --sites sites.csv --pairs pairs.csv --avoid targets_real.csv --out-dir plan --seed 1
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


@dataclasses.dataclass(frozen=True)
class SiteConfig(FakeConfig):
    """Settings of a plan made per supernova (build_site_plan). Numbers of fakes are per site."""

    n_host: int = 3
    n_blank: int = 2
    n_gradient: int = 3
    n_mirror: int = 3
    n_twin: int = 4                   # plus the mirror positions that could not be placed
    n_bright: int = 4
    mag_range: tuple = (15.5, 22.0)
    faint_weight: float = 1.5
    transplant_mag_min: float = 17.5  # brighter fakes rarely find an unsaturated donor star, and are model fakes
    host_mag_range: tuple = (14.0, 21.0)
    gradient_mag_range: tuple = (13.0, 18.0)
    bright_sb_range: tuple = (18.0, 21.0)     # r mag / arcsec^2
    sb_tolerance: float = 0.4         # largest difference between the wanted and the model surface brightness
    galaxy_min_radius: float = 1.0    # arcsec, half-light radius of galaxies for twin and bright positions
    reach: float = 400.0              # largest distance from the supernova
    fake_separation: float = 10.0
    supernova_separation: float = 8.0         # mirror, twin and bright; the others keep target_separation
    window_margin_days: float = 1.0   # the source is dark this close to the ends of the window
    min_coverage: tuple = (0.7, 0.5)  # share of the exposures in the window, and of the anchors, that hold a position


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


class SiteFootprint:
    """The CCD areas that the exposures of one supernova put around it.

    Every DECam CCD has x towards south and y towards east, at 0.263 arcsec per pixel, to about 5 pixels over the
    distances used here. The pixel positions of the supernova alone therefore say where any place near it falls.
    """

    PIXEL, SHAPE = 0.263, (2046, 4094)            # x, y

    def __init__(self, ra, dec, x, y, in_window, min_coverage):
        """x, y : 0-based position of the supernova in each exposure; in_window : exposure inside the light window"""
        self.ra, self.dec = float(ra), float(dec)
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.in_window = np.asarray(in_window, bool)
        self.min_coverage = min_coverage

    def coverage(self, ra, dec, margin_px):
        """Shares of the exposures in the window, and of the anchors, with a position on the supernova's CCD."""
        east, north = TangentPlane(self.ra, self.dec).forward(np.atleast_1d(ra), np.atleast_1d(dec))
        x = self.x[None, :] - north[:, None] / self.PIXEL
        y = self.y[None, :] + east[:, None] / self.PIXEL
        on = ((x >= margin_px) & (x <= self.SHAPE[0] - 1 - margin_px)
              & (y >= margin_px) & (y <= self.SHAPE[1] - 1 - margin_px))
        return tuple(on[:, rows].mean(axis=1) if rows.any() else np.ones(len(on))
                     for rows in (self.in_window, ~self.in_window))

    def contains(self, ra, dec, margin_px):
        window, anchors = self.coverage(ra, dec, margin_px)
        return (window >= self.min_coverage[0]) & (anchors >= self.min_coverage[1])


def ellipse(e1, e2):
    """(axis ratio, position angle in radians) of Legacy Survey ellipticity components."""
    e = np.clip(np.hypot(e1, e2), 0, 0.99)
    return (1 - e) / (1 + e), 0.5 * np.arctan2(e2, e1)


def to_major_minor(east, north, axis_ratio, pa):
    """Components along the major axis and along the minor axis, the latter stretched by 1 / axis_ratio."""
    return east * np.sin(pa) + north * np.cos(pa), (east * np.cos(pa) - north * np.sin(pa)) / axis_ratio


def from_major_minor(major, minor, axis_ratio, pa):
    """Inverse of to_major_minor."""
    minor = minor * axis_ratio
    return major * np.sin(pa) + minor * np.cos(pa), major * np.cos(pa) - minor * np.sin(pa)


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


def _sersic_scale(flux, radius, axis_ratio, n):
    """(b_n, surface brightness at the half-light radius, flux units per arcsec^2)."""
    from scipy.special import gamma, gammaincinv

    b = gammaincinv(2 * n, 0.5)
    return b, flux / (2 * np.pi * n * np.exp(b) * b ** (-2 * n) * gamma(2 * n) * axis_ratio * radius ** 2)


def surface_brightness(sources, xy, points, smear=0.5):
    """Model r surface brightness (mag / arcsec^2) of all extended sources at tangent-plane points; inf without any.

    sources : table of load_sources, with tangent-plane positions xy in arcsec
    smear : Gaussian sigma in arcsec that stands for the seeing
    """
    use = np.flatnonzero((sources["sersic"] > 0) & (sources["radius"] > 0) & (sources["flux"] > 0))
    s, centre = sources.iloc[use], xy[use]
    axis_ratio, pa = ellipse(s["e1"].to_numpy(float), s["e2"].to_numpy(float))
    radius, n = s["radius"].to_numpy(float), np.clip(s["sersic"].to_numpy(float), 0.5, 6.0)
    b, scale = _sersic_scale(s["flux"].to_numpy(float), radius, axis_ratio, n)
    # Gaussian quadrature: rings of equal weight.
    ring = smear * np.sqrt(-2 * np.log(1 - (np.arange(4) + 0.5) / 4))
    angle = np.arange(8) * np.pi / 4
    de, dn = (ring[:, None] * np.cos(angle)).ravel(), (ring[:, None] * np.sin(angle)).ravel()
    total = np.zeros(len(points))
    for k, (e, m) in enumerate(points):
        near = np.hypot(centre[:, 0] - e, centre[:, 1] - m) < 5 + 12 * radius
        a, c = to_major_minor(e + de[:, None] - centre[near, 0], m + dn[:, None] - centre[near, 1], axis_ratio[near],
                              pa[near])
        r = np.maximum(np.hypot(a, c), 0.05) / radius[near]
        total[k] = (scale[near] * np.exp(-b[near] * (r ** (1 / n[near]) - 1))).sum() / len(de)
    with np.errstate(divide="ignore"):
        return 22.5 - 2.5 * np.log10(total)


def radius_of_brightness(sources, mag):
    """Elliptical radius, in half-light radii, at which each galaxy's own profile has the given brightness, or NaN."""
    axis_ratio, _ = ellipse(sources["e1"].to_numpy(float), sources["e2"].to_numpy(float))
    n = np.clip(sources["sersic"].to_numpy(float), 0.5, 6.0)
    b, scale = _sersic_scale(sources["flux"].to_numpy(float), sources["radius"].to_numpy(float), axis_ratio, n)
    inner = 1 - np.log(10 ** (0.4 * (22.5 - np.asarray(mag, float))) / scale) / b
    return np.where(inner >= 0, np.maximum(inner, 0) ** n, np.nan)      # NaN: the centre is fainter than that


# ----------------------------------------------------------------------------------------------------
# Catalogues
# ----------------------------------------------------------------------------------------------------
def load_sources(ra, dec, radius_deg, bad_bits=LS_BAD_BITS):
    """Every Legacy Survey DR11 source in a cone, with r magnitude, Sersic index and a flag for usable hosts.

    Sources with any of the MASKBITS `bad_bits` are not usable as hosts.
    """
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
    host = np.isfinite(n) & (n > 0.3) & (size > 0) & ((raw["MASKBITS"].to_numpy(np.int64) & bad_bits) == 0)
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


def draw_positions(rng, footprint, sources, stars, avoid, config, radius_deg, sky=None, used=()):
    """Positions of the fakes of one field: ra, dec, position kind and the host they sit on.

    sky, used : for a field that already has some fakes, the _Sky that holds them and the galaxies they sit on
    """
    sky = _Sky(footprint, sources, stars, avoid, config) if sky is None else sky
    parts, used = [], set(used)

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
        host = ranked_hosts(config.gradient_mag_range, False)
        host = host[~host["id"].isin(used)].iloc[:20 * config.n_gradient]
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
    used |= set(parts[0]["host_id"]) if parts else set()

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


# ----------------------------------------------------------------------------------------------------
# Plans per supernova
# ----------------------------------------------------------------------------------------------------
# Many supernova hosts are in the Legacy Survey's mask of large galaxies, so its bit GALAXY is allowed here.
SITE_BAD_BITS = LS_BAD_BITS & ~0x1000
SITE_COLUMNS = ("name", "field", "ra", "dec", "run_start", "run_end", "mjd_start", "mjd_end")


def _site_positions(rng, footprint, sources, stars, avoid, site, config):
    """Positions around one supernova: columns of draw_positions, and the model surface brightness there."""
    sky = _Sky(footprint, sources, stars, avoid, config)
    source_xy = sky.sources.reshape(-1, 2)
    sb_here = float(surface_brightness(sources, source_xy, np.zeros((1, 2)))[0])
    table = sources.assign(row=np.arange(len(sources)))
    parts, used = [], set()

    own, own_id = table.iloc[:0], ""
    if np.isfinite(site.get("host_ra", np.nan)):
        distance = np.hypot(*(source_xy - np.array(sky.plane.forward(site["host_ra"], site["host_dec"]))).T)
        if distance.min() < 1.0:
            own = table.iloc[[int(np.argmin(distance))]]
            own_id = own["id"].iloc[0]

    def add(kind, xy, limit, host, scaled, wanted):
        """Accept positions in order, at most one per galaxy, except on the supernova's host. Returns their number."""
        distance = np.hypot(*xy.T)
        idx = np.flatnonzero((distance >= config.supernova_separation) & (distance <= config.reach))
        idx = idx[sky.usable(xy[idx])] if len(idx) else idx
        sb = surface_brightness(sources, source_xy, xy[idx])
        idx = idx[np.abs(sb - np.broadcast_to(wanted, len(xy))[idx]) <= config.sb_tolerance]
        n = 0
        for k in idx:
            h = host.iloc[k]
            if n == limit:
                break
            if (h["id"] in used and h["id"] != own_id) or not len(sky.take(xy[k:k + 1], 1)):
                continue
            used.add(h["id"])
            n += 1
            ra, dec = sky.plane.inverse(*xy[k])
            parts.append({
                "ra": float(ra), "dec": float(dec), "position": kind, "host_id": h["id"], "host_mag_r": h["mag"],
                "host_radius": h["radius"], "host_sersic": h["sersic"],
                "offset_arcsec": float(np.hypot(*(xy[k] - source_xy[h["row"]]))), "offset_radii": float(scaled[k])})
        return n

    n_mirror = 0
    if len(own):
        axis_ratio, pa = (float(v[0]) for v in ellipse(own["e1"].to_numpy(float), own["e2"].to_numpy(float)))
        centre = source_xy[own["row"].iloc[0]]
        major, minor = to_major_minor(*(-centre), axis_ratio, pa)
        r, here = np.hypot(major, minor), np.arctan2(minor, major)
        # The far side of the nucleus first, then the reflections in the two axes, then the rest of the ellipse.
        phase = np.r_[here + np.pi, -here, np.pi - here, here + rng.permutation(np.arange(1, 24)) * np.pi / 12]
        xy = centre + np.column_stack(from_major_minor(r * np.cos(phase), r * np.sin(phase), axis_ratio, pa))
        n_mirror = add("mirror", xy, config.n_mirror, own.iloc[np.zeros(len(xy), int)],
                       np.full(len(xy), r / own["radius"].iloc[0]), sb_here)

    pool = table[table["host"] & (table["radius"] >= config.galaxy_min_radius)]

    def on_isophotes(kind, limit, galaxies, wanted):
        """Fakes at a wanted surface brightness of given galaxies, in random directions."""
        scaled = radius_of_brightness(galaxies, wanted)
        ok = scaled <= config.host_max_radii
        galaxies, scaled, wanted = galaxies[ok], scaled[ok], wanted[ok]
        axis_ratio, pa = ellipse(galaxies["e1"].to_numpy(float), galaxies["e2"].to_numpy(float))
        phase, r = rng.uniform(0, 2 * np.pi, len(galaxies)), scaled * galaxies["radius"].to_numpy(float)
        offset = np.column_stack(from_major_minor(r * np.cos(phase), r * np.sin(phase), axis_ratio, pa))
        return add(kind, source_xy[galaxies["row"].to_numpy()] + offset, limit, galaxies, scaled, wanted)

    if config.n_bright and len(pool):
        # The supernova's host can take several. Among the others, large galaxies come first.
        order = np.argsort(-pool["radius"].to_numpy() * rng.uniform(0.5, 1, len(pool)))
        tries = pd.concat([own] * 30 + [pool.iloc[order]] * 6)
        on_isophotes("bright", config.n_bright, tries, rng.uniform(*config.bright_sb_range, len(tries)))
    if config.n_twin and len(pool) and np.isfinite(sb_here):
        size = own["radius"].iloc[0] if len(own) else 3.0
        order = np.argsort(np.abs(np.log(pool["radius"].to_numpy() / size)) + rng.uniform(0, 0.3, len(pool)))
        tries = pd.concat([pool.iloc[order]] * 6)
        on_isophotes("twin", config.n_twin + config.n_mirror - n_mirror, tries, np.full(len(tries), sb_here))

    parts = [pd.DataFrame(parts)] if parts else []
    # The other kinds keep the larger distance, from the supernova too.
    own_place = pd.DataFrame({"ra": [site["ra"]], "dec": [site["dec"]]})
    sky.avoid = _tree(sky.plane, pd.concat([avoid[["ra", "dec"]], own_place]))
    parts.append(draw_positions(rng, footprint, sources, stars, avoid, config, config.reach / 3600, sky, used))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    sb = surface_brightness(sources, source_xy, np.column_stack(sky.plane.forward(out["ra"], out["dec"])))
    out["sb_model"] = np.minimum(sb, 99.0)        # 99: no galaxy near
    out["sb_supernova"] = min(sb_here, 99.0)
    return out


def _tree(plane, table):
    from scipy.spatial import cKDTree

    return cKDTree(np.column_stack(plane.forward(table["ra"], table["dec"])).reshape(-1, 2))


def make_site_table(positions, site, config, seed, start_index=0):
    """Attach light curves and injection settings to the positions around one supernova."""
    rng = np.random.default_rng([int(seed), 1, start_index])
    n = len(positions)
    positions = positions.iloc[rng.permutation(n)].reset_index(drop=True)
    first, last = site["mjd_start"] + config.window_margin_days, site["mjd_end"] - config.window_margin_days
    if not first < site["run_start"] <= site["run_end"] < last:
        raise ValueError(f"{site['name']}: the science epochs do not lie inside the window")
    curves = draw_lightcurves(rng, n, [(site["run_start"], site["run_end"])], config)
    curves["t_rise"] = np.minimum(curves["t_rise"], curves["t0"] - first)
    curves["t_fall"] = np.minimum(curves["t_fall"], last - curves["t0"])
    transient = curves["lightcurve"] == "transient"
    curves["on_start"] = np.where(transient, curves["t0"] - curves["t_rise"], np.maximum(curves["on_start"], first))
    curves["on_end"] = np.where(transient, curves["t0"] + curves["t_fall"], np.minimum(curves["on_end"], last))
    curves["mjd_start"], curves["mjd_end"] = float(site["mjd_start"]), float(site["mjd_end"])
    transplant = (rng.uniform(size=n) < config.fraction_transplant) & (curves["mag_peak"] >= config.transplant_mag_min)
    table = pd.concat([positions, curves], axis=1)
    table["inject"] = np.where(transplant, "transplant", "model")
    table["jitter_px"] = float(config.jitter_px)
    table["psf_broaden"] = np.where(transplant, 0.0, float(config.psf_broaden))
    table["field"], table["site"] = str(site["field"]), str(site["name"])
    table.insert(0, "name", [f"FAKE_{site['field']}_{start_index + i:05d}" for i in range(n)])
    return table


def build_site_plan(sites, pairs, avoid, config=None, seed=0, progress=None):
    """Plan with fakes around every supernova of a list.

    Parameters
    ----------
    sites : one row per supernova with SITE_COLUMNS and optionally host_ra, host_dec. run_start and run_end are its first
        and last science epoch, mjd_start and mjd_end the window of its fit
    pairs : one row per supernova and exposure: name, x, y (0-based pixel position), det (CCD), in_window
    avoid : target table of all real targets
    progress : optional callable, given a line of text for every site

    Sites without exposures, or without any Legacy Survey source around them, get no fakes.
    """
    config = config or SiteConfig()
    missing = [c for c in SITE_COLUMNS if c not in sites]
    if missing:
        raise ValueError(f"sites: missing columns {missing}")
    exposures = dict(tuple(pairs[~pairs["det"].isin(config.excluded_detectors)].groupby("name")))
    avoid = avoid.reset_index(drop=True)[["name", "ra", "dec"]]
    parts, index = [], 0
    for number, site in enumerate(sites.sort_values("name").to_dict("records")):
        if site["name"] not in exposures:
            continue
        rng = np.random.default_rng([int(seed), 0, number])
        seen = exposures[site["name"]]
        footprint = SiteFootprint(site["ra"], site["dec"], seen["x"], seen["y"], seen["in_window"], config.min_coverage)
        others = pd.concat([avoid, *(p[["name", "ra", "dec"]] for p in parts)], ignore_index=True)
        near = tg._separation(others["ra"], others["dec"], site["ra"], site["dec"]) < 0.5
        others = others[near & (others["name"] != site["name"])].reset_index(drop=True)
        sources = load_sources(site["ra"], site["dec"], config.reach / 3600 + 0.02, SITE_BAD_BITS)
        if not len(sources):
            continue
        stars = load_bright_stars(site["ra"], site["dec"], config.reach / 3600 + 0.1, config.star_g_max)
        stars = stars[~_is_nucleus(stars, sources)]
        positions = _site_positions(rng, footprint, sources, stars, others, site, config)
        if len(positions):
            parts.append(make_site_table(positions, site, config, seed, index))
            index += len(positions)
        if progress is not None:
            progress(f"{number + 1}/{len(sites)} {site['name']}: {len(positions)} fakes")
    settings = json.loads(json.dumps(dataclasses.asdict(config)))
    settings |= {"host_catalogue": "Legacy Survey DR11 south", "mode": "sites"}
    return FakePlan(pd.concat(parts, ignore_index=True), int(seed), settings)


def _is_nucleus(stars, sources, tolerance=1.5):
    """True for Gaia sources that are the nuclei of extended Legacy Survey galaxies."""
    big = sources[(sources["sersic"] > 0) & (sources["radius"] > 1.5)]
    return np.array([len(big) > 0 and tg._separation(big["ra"], big["dec"], r, d).min() * 3600 < tolerance
                     for r, d in zip(stars["ra"], stars["dec"])], bool)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.fakes", description=__doc__.split("\n")[0])
    parser.add_argument("--exposures", help="exposure list (CSV): plan per field")
    parser.add_argument("--sites", help="supernovae with their science epochs and windows (CSV): plan per supernova")
    parser.add_argument("--pairs", help="with --sites: position of each supernova in its exposures (CSV)")
    parser.add_argument("--avoid", required=True, help="target list of the real targets (CSV)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--settings", help="YAML file overriding fields of FakeConfig, or of SiteConfig with --sites")
    args = parser.parse_args(argv)
    if (args.exposures is None) == (args.sites is None) or (args.sites is None) != (args.pairs is None):
        parser.error("give either --exposures, or --sites and --pairs")
    options = {}
    if args.settings:
        import yaml

        options = yaml.safe_load(pathlib.Path(args.settings).read_text()) or {}
    options = {k: tuple(v) if isinstance(v, list) else v for k, v in options.items()}
    avoid = tg.read_targets(args.avoid)
    if args.sites:
        pairs = pd.read_csv(args.pairs, usecols=["name", "x", "y", "det", "in_window"], dtype={"name": str})
        plan = build_site_plan(pd.read_csv(args.sites, dtype={"name": str, "field": str}), pairs, avoid,
                               SiteConfig(**options), args.seed, lambda line: print(line, flush=True))
    else:
        plan = build_plan(tg.read_exposures(args.exposures), avoid, FakeConfig(**options), args.seed)
    paths = plan.write(args.out_dir)
    groups = ["position", "inject", "lightcurve"]
    print(plan.table.groupby(groups if args.sites else ["field", *groups]).size().to_string())
    print(f"plan {plan.digest}:", *paths)


if __name__ == "__main__":
    main()
