"""One epoch of a DECam stamp bundle, presented to campari as an image.

The "whole chip" that campari sees is the stamp itself: pixel (0, 0) of the image is stamp pixel [0, 0], and the
WCS is the registered full-CCD WCS with CRPIX moved by the stamp origin. That shift is exact for TPV, because the
distortion polynomial acts on coordinates relative to CRPIX.
"""

import numpy as np
from astropy.io import fits
from astropy.nddata import Cutout2D
from decam_cosmology.calibration.psf import DEFAULT_PHOT_STAMP
from snappl.image import Numpy2DImage
from snappl.wcs import AstropyWCS

from campari.decam.bundle import MASK_NOCOVER
from campari.decam.psf import PSFHandle

# CP data-quality codes that do not make a pixel bad. Code 7 (CP "difference detection") fires on real
# transients and on star cores.
DEFAULT_IGNORED_DQ_CODES = (7,)


def bad_pixel_mask(data, mask, ignored_dq_codes=DEFAULT_IGNORED_DQ_CODES):
    """True where a pixel must not be used: non-finite, off the CCD, or any nonzero DQ code not ignored."""
    mask = np.asarray(mask).astype(np.int64)
    flagged = (mask != 0) & ~np.isin(mask, list(ignored_dq_codes))
    return flagged | ((mask & MASK_NOCOVER) != 0) | ~np.isfinite(data)


def shifted_header(header, dx, dy):
    """A copy of a WCS header for the sub-image whose pixel (0, 0) is pixel (dx, dy) of the original."""
    header = header.copy()
    header["CRPIX1"] = header["CRPIX1"] - dx
    header["CRPIX2"] = header["CRPIX2"] - dy
    return header


def parse_header_text(text):
    """FITS header from text, as 80-character cards either run together or separated by newlines."""
    header = fits.Header.fromstring(text, sep="\n" if "\n" in text else "")
    if not header.get("RADESYS"):
        header["RADESYS"] = "ICRS"  # snappl's AstropyWCS needs an explicit frame
    return header


class DECamStampImage(Numpy2DImage):
    """snappl image held in memory, with a FITS-header WCS, a zeropoint and a PSF model.

    Parameters
    ----------
    data, noise : (S, S) float arrays. noise is the 1-sigma noise, +inf on bad pixels (never 0: campari turns
        noise into 1/noise^2 weights).
    flags : (S, S) int array, 0 on good pixels
    header : astropy Header whose WCS maps to the pixels of `data`
    zeropoint : float, mag = -2.5 log10(sum of data) + zeropoint
    psf_handle : campari.decam.psf.PSFHandle
    """

    def __init__(self, data=None, noise=None, flags=None, header=None, zeropoint=None, psf_handle=None, **kwargs):
        # snappl insists on a path. There is no file behind this image, so the path is only a label.
        label = f"/decam_stamp/{kwargs.get('observation_id')}_{kwargs.get('sca')}"
        kwargs = {"no_base_path": True, "full_filepath": label, **kwargs}
        super().__init__(data=data, noise=noise, flags=flags, height=data.shape[0], width=data.shape[1], **kwargs)
        self._header = header
        self._zeropoint_ab = float(zeropoint)
        self.psf_handle = psf_handle

    @classmethod
    def from_stampset(cls, stampset, index, stamp_mode=DEFAULT_PHOT_STAMP,
                      ignored_dq_codes=DEFAULT_IGNORED_DQ_CODES):
        """Build the image of row `index` of a campari.decam.bundle.StampSet."""
        epoch = stampset.epochs[index]
        sigma = float(epoch["sky_sigma"])
        zeropoint = float(epoch["zp"])
        label = f"expnum {epoch['expnum']} ccdnum {epoch['ccdnum']}"
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"{label}: sky_sigma must be positive, got {sigma}")
        if not np.isfinite(zeropoint):
            raise ValueError(f"{label}: zeropoint is not finite")

        data = stampset.image[index].astype(np.float64)
        bad = bad_pixel_mask(data, stampset.mask[index], ignored_dq_codes)
        # Bad pixels have zero weight, but campari's starting guess reads their values, so they must be finite.
        data[~np.isfinite(data)] = 0.0
        header = shifted_header(parse_header_text(stampset.wcs[index]), int(epoch["x0"]), int(epoch["y0"]))
        return cls(data=data, noise=np.where(bad, np.inf, sigma), flags=bad.astype(np.int64), header=header,
                   zeropoint=zeropoint,
                   psf_handle=PSFHandle(stampset.psf_grid[index], epoch["psf_samp"], epoch["psf_fwhm"],
                                        mode=stamp_mode),
                   band=epoch["band"].decode(), mjd=float(epoch["mjd"]), observation_id=str(epoch["expnum"]),
                   sca=int(epoch["ccdnum"]), exptime=float(epoch["exptime"]))

    def __getstate__(self):
        # The WCS is rebuilt from the header on demand, so pickles (campari's worker pools) stay exact and small.
        state = self.__dict__.copy()
        state["_wcs"] = None
        return state

    def get_fits_header(self):
        return self._header

    def get_wcs(self, wcsclass=None):
        if wcsclass not in (None, "AstropyWCS"):
            raise TypeError(f"{self.__class__.__name__} only provides AstropyWCS, not {wcsclass}")
        if self._wcs is None:
            self._wcs = AstropyWCS.from_header(self._header)
        return self._wcs

    def get_zeropoint(self, x=None, y=None, sed=None):
        return self._zeropoint_ab

    def get_data(self, which="all", always_reload=False, cache=False):
        planes = {"data": self._data, "noise": self._noise, "flags": self._flags}
        if which != "all" and which not in planes:
            raise ValueError(f"Unknown which {which}, must be all, data, noise, or flags")
        arrays = list(planes.values()) if which == "all" else [planes[which]]
        if any(a is None for a in arrays):
            raise RuntimeError("The pixels of this DECamStampImage were freed; build it again from the bundle")
        return arrays

    def get_cutout(self, x, y, xsize, ysize=None, mode="strict", fill_value=np.nan):
        """Cutout centred on integer pixel (x, y). Pixels outside the stamp get fill_value, inf noise and flag 1."""
        ysize = xsize if ysize is None else ysize
        if not all(isinstance(v, (int, np.integer)) for v in (x, y, xsize, ysize)):
            raise TypeError("x, y, xsize and ysize must be integers")
        if xsize % 2 != 1 or ysize % 2 != 1:
            raise ValueError(f"Size must be odd for a well defined central pixel, got {xsize, ysize}")
        if mode not in ("strict", "partial"):
            raise ValueError(f"mode must be 'strict' or 'partial', got {mode!r}")

        def cut(array, fill):
            return Cutout2D(array, (x, y), size=(ysize, xsize), mode=mode, fill_value=fill, copy=True).data

        data, noise, flags = self.get_data("all")
        header = shifted_header(self._header, x - xsize // 2, y - ysize // 2)
        cutout = self.__class__(data=cut(data, fill_value), noise=cut(noise, np.inf), flags=cut(flags, 1),
                                header=header, zeropoint=self._zeropoint_ab, psf_handle=self.psf_handle,
                                band=self.band, mjd=self.mjd, observation_id=self.observation_id, sca=self.sca,
                                exptime=self.exptime)
        cutout._is_cutout = True
        return cutout

    def get_ra_dec_cutout(self, ra, dec, xsize, ysize=None, mode="strict", fill_value=np.nan):
        x, y = self.get_wcs().world_to_pixel(ra, dec)
        return self.get_cutout(int(np.floor(x + 0.5)), int(np.floor(y + 0.5)), xsize, ysize, mode=mode,
                               fill_value=fill_value)
