"""Differential chromatic refraction (DCR) of the transient.

The atmosphere lifts a source towards the zenith by an amount that depends on its spectrum and is proportional to
tan(z), z being the zenith distance. A CCD is registered to Gaia with stars of many colours and no colour term, so what
is left for one source is its refraction minus that of the mean star:

    position on epoch e = p0 + a_band * tan(z_e) * u_e

with u_e the unit vector (east, north) from the source to the zenith. a_band is positive for a source bluer than the
stars. Stars of DES fields S1 and C3 give the values of AMPLITUDE_PX; Pickles (1998) spectra through the DECam bands
reproduce r, i and z to about 10% and g to about 0.03 px (0.07 px for the reddest stars).

Off by default (DCRSettings.mode "none"), and then nothing of this module takes part in a fit. "colour" fixes a_band
from a supplied g-i. "fit" fits one a_band per band together with the position (campari.decam.position), with a
Gaussian prior around the value of the supplied colour, or around 0, the mean star, without one.

Only the transient is moved. The host has its own refraction, which the static scene does not model. Refraction also
smears a source inside the band; the PSF model does that for the mean star, and nothing here corrects it for colour.
"""

from dataclasses import dataclass, field

import numpy as np

CTIO = dict(lat=-30.16606, lon=-70.80639, height=2215.0)  # degrees, degrees, m; the Blanco telescope
SECONDS_PER_DAY = 86400.0

# Offset towards the zenith in pixels per tan(z), against the registered WCS, of stars by g-i (DES system). Centroids of
# calibration stars with S/N > 50 on 4,122 exposures of S1 and C3; statistical errors 0.001 to 0.002 px.
AMPLITUDE_GI = (-0.20, 0.23, 0.38, 0.52, 0.67, 0.82, 1.00, 1.20, 1.45, 1.76, 2.06, 2.35, 2.64, 2.95, 3.36)
AMPLITUDE_PX = {
    "g": (0.242, 0.187, 0.163, 0.126, 0.096, 0.071, 0.049, 0.027, -0.001,
          -0.031, -0.061, -0.087, -0.111, -0.138, -0.182),
    "r": (0.073, 0.051, 0.049, 0.043, 0.037, 0.032, 0.028, 0.025, 0.014,
          0.008, -0.003, -0.016, -0.033, -0.053, -0.071),
    "i": (0.030, 0.023, 0.025, 0.023, 0.020, 0.018, 0.017, 0.016, 0.010,
          0.007, 0.001, -0.007, -0.016, -0.025, -0.036),
    "z": (0.006, 0.008, 0.009, 0.008, 0.006, 0.005, 0.005, 0.005, 0.001,
          0.003, 0.000, -0.001, -0.004, -0.008, -0.013),
}
MODES = ("none", "colour", "fit")

# Typical size of a_band over stars of all colours, pixels per tan(z). The ratios between bands are about those of a
# blue star.
TYPICAL_PX = {"g": 0.20, "r": 0.05, "i": 0.025, "z": 0.008}


def amplitude_of_colour(band, gi):
    """a_band in pixels per tan(z) for a source with the spectrum of a star of colour g-i. Constant beyond the table."""
    if not np.isfinite(gi):
        raise ValueError(f"g-i is {gi}")
    return float(np.interp(gi, AMPLITUDE_GI, AMPLITUDE_PX[band]))


@dataclass(frozen=True)
class DCRSettings:
    """How a fit treats refraction.

    mode : "none", "colour" or "fit", see the module docstring
    gi : g-i of the source. Needed for "colour", optional for "fit"
    prior_sigma_px : width of the prior of a_band per band in pixels per tan(z), for "fit". The defaults are about the
        spread of a_band over stars of all colours
    validation_px : FOR VALIDATION ONLY. The model's source is displaced so that one without refraction looks as if it
        had this amplitude in g, and in the other bands this times their ratio of TYPICAL_PX to g. (The same amplitude
        in all bands would contradict the priors, and the shared position would take up part of it.)
    """

    mode: str = "none"
    gi: float | None = None
    prior_sigma_px: dict = field(default_factory=lambda: dict(TYPICAL_PX))
    validation_px: float = 0.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"DCR mode must be one of {MODES}, not {self.mode!r}")
        if self.mode == "colour" and (self.gi is None or not np.isfinite(self.gi)):
            raise ValueError("DCR mode 'colour' needs a finite g-i")
        if any(not value > 0 for value in self.prior_sigma_px.values()):
            raise ValueError("prior_sigma_px must be positive")

    @property
    def enabled(self):
        return self.mode != "none" or self.validation_px != 0

    def amplitude(self, band):
        """Fixed amplitude, or the centre of its prior, in pixels per tan(z)."""
        if self.mode == "none" or self.gi is None or not np.isfinite(self.gi):
            return 0.0
        return amplitude_of_colour(band, self.gi)

    def validation(self, band):
        """The displacement given to the source for validation in one band, pixels per tan(z)."""
        return self.validation_px * TYPICAL_PX[band] / TYPICAL_PX["g"] if self.validation_px else 0.0


def zenith_radec(mjd):
    """ICRS (ra, dec) in degrees of the zenith of the Blanco telescope at UTC mjd (scalar or array)."""
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    location = EarthLocation.from_geodetic(CTIO["lon"] * u.deg, CTIO["lat"] * u.deg, CTIO["height"] * u.m)
    mjd = np.atleast_1d(np.asarray(mjd, float))
    # Compute nodes have no network. The tables that come with astropy are good to far better than an arcsecond.
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("iers_degraded_accuracy", "warn"):
        frame = AltAz(obstime=Time(mjd, format="mjd", scale="utc"), location=location)
        zenith = SkyCoord(alt=np.full(len(mjd), 90.0) * u.deg, az=np.zeros(len(mjd)) * u.deg, frame=frame).icrs
    return zenith.ra.deg, zenith.dec.deg


def direction_to(ra, dec, ra_to, dec_to):
    """(tan of the separation, east, north) from (ra, dec) to (ra_to, dec_to), all in degrees.

    east and north are the components of the unit vector in the tangent plane at (ra, dec).
    """
    ra, dec, ra_to, dec_to = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra_to, dec_to))
    east = np.cos(dec_to) * np.sin(ra_to - ra)
    north = np.cos(dec) * np.sin(dec_to) - np.sin(dec) * np.cos(dec_to) * np.cos(ra_to - ra)
    along = np.sin(dec) * np.sin(dec_to) + np.cos(dec) * np.cos(dec_to) * np.cos(ra_to - ra)
    length = np.hypot(east, north)
    safe = np.where(length > 0, length, 1.0)
    return length / along, east / safe, north / safe


def mid_exposure(mjd, exptime):
    """MJD of the middle of an exposure. The MJD of a stamp bundle is the header's MJD-OBS, the start."""
    return np.asarray(mjd, float) + np.asarray(exptime, float) / 2 / SECONDS_PER_DAY


def zenith_vectors(ra, dec, mjd, exptime):
    """(n, 2) array: tan(z) times the unit vector (east, north) from (ra, dec) to the zenith, at mid-exposure."""
    tan_z, east, north = direction_to(ra, dec, *zenith_radec(mid_exposure(mjd, exptime)))
    return np.column_stack([tan_z * east, tan_z * north])


class Refraction:
    """Refraction of the transient in one campari.run_one_object.BlockFit made with movable=True.

    Constructing one changes how that BlockFit places its transient. `evaluate` then accepts two kinds of offset:

    (east, north) : refraction with the amplitude `amplitude`, held fixed; shape terms for the position only
    (east, north, a) : refraction with amplitude a; shape terms for the position and a

    Everything is in arcsec, and amplitudes in arcsec per tan(z).

    vectors : (n, 2) array for the BlockFit's images in order, see zenith_vectors
    prior_sigma : width of the prior if the amplitude is to be fitted, else None
    """

    def __init__(self, problem, vectors, amplitude=0.0, prior_sigma=None, validation=0.0):
        self.vectors = np.asarray(vectors, float)
        if self.vectors.shape != (len(problem.images), 2) or not np.all(np.isfinite(self.vectors)):
            raise ValueError("One finite vector per image is needed")
        self.centre = self.amplitude = float(amplitude)
        self.prior_sigma, self.validation = prior_sigma, float(validation)
        self._columns, self._adopt, self._problem = problem._transient_columns, problem.adopt, problem
        problem._transient_columns, problem.adopt = self.transient_columns, self.adopt

    @property
    def free(self):
        return self.prior_sigma is not None

    def displacement(self, i, amplitude=None):
        """(east, north) in arcsec by which image i's transient is moved, without the validation error."""
        return (self.amplitude if amplitude is None else amplitude) * self.vectors[i]

    def transient_columns(self, i, offset, step):
        """BlockFit._transient_columns with refraction."""
        amplitude = offset[2] if len(offset) == 3 else self.amplitude
        east, north = self.displacement(i, amplitude - self.validation)
        transient, derivative = self._columns(i, (offset[0] + east, offset[1] + north), step)
        if len(offset) == 3:
            derivative = np.column_stack([derivative, derivative @ self.vectors[i]])
        return transient, derivative

    def adopt(self, solution):
        """BlockFit.adopt. The offset of the BlockFit stays the position without refraction."""
        self._adopt(solution)
        if len(solution.offset) == 3:
            self.amplitude = solution.offset[2]
            self._problem.offset = tuple(solution.offset[:2])
