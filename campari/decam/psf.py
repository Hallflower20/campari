"""PSFEx-grid PSF for campari's model builder.

`PSFExGridPSF` renders the per-epoch oversampled PSFEx grid carried by a stamp bundle, using
`decam_cosmology.calibration.psf.psf_stamps_batch` (the DECam pipeline's own Lanczos-3 renderer), and places the
result in the stamp frame that campari asks for.

Coordinates: campari and snappl use 0-based pixels with centres at integers; the package takes 1-based FITS
coordinates and returns 0-based corner pixels.

Making the class known to snappl: `snappl.psf.PSF.get_psf_object` looks class names up in a dict that is local to
the method, so there is nothing to register with. `register_psf_class` therefore wraps that class method once, at
import of this module: names registered here are built directly, every other name goes to the original method.
"""

import numbers

import numpy as np
from decam_cosmology.calibration.psf import DEFAULT_PHOT_STAMP, PSFExModel, parse_stamp_mode, psf_stamps_batch

from campari.decam.deferred import defer_unused

defer_unused()  # before the first import of snappl.psf, which would otherwise contact github.com

from snappl.psf import PSF  # noqa: E402

_REGISTERED = {}


class PSFHandle:
    """The PSF model of one epoch: an oversampled grid plus what is needed to render it.

    Parameters
    ----------
    psf_grid : (M, M) array, PSFEx model evaluated at the target position
    psf_samp : float, native pixels per grid step (PSF_SAMP)
    psf_fwhm : float, PSF_FWHM in native pixels; sets the truncation radius of the "trunc<k>" modes
    mode : package stamp mode, e.g. "trunc2.5" or "clip"
    """

    def __init__(self, psf_grid, psf_samp, psf_fwhm, mode=DEFAULT_PHOT_STAMP):
        self.psf_grid = np.asarray(psf_grid, dtype=np.float64)
        if self.psf_grid.ndim != 2 or self.psf_grid.shape[0] != self.psf_grid.shape[1]:
            raise ValueError(f"psf_grid must be square, got shape {self.psf_grid.shape}")
        if not np.all(np.isfinite(self.psf_grid)):
            raise ValueError("psf_grid has non-finite values")
        self.psf_samp = float(psf_samp)
        self.psf_fwhm = float(psf_fwhm)
        self.mode = mode

    def model(self):
        """A degree-0 (position-independent) package PSFExModel holding this grid."""
        model = PSFExModel.__new__(PSFExModel)  # the constructor only reads .psf files
        model.path = "<bundle psf_grid>"
        model.cube = self.psf_grid[None]
        model.sampling = self.psf_samp
        model.fwhm = self.psf_fwhm
        model.degree = 0
        model.origin = np.zeros(2)
        model.scale = np.ones(2)
        return model


class PSFExGridPSF(PSF):
    """snappl PSF backed by the `psf_handle` of the image it is built for.

    Extra constructor arguments (settable through photometry.campari.psf.*_kwargs):
      stamp_size : odd int, side of the returned stamps
      stamp_mode : package stamp mode; overrides the mode in the handle
      sed : accepted because campari passes one, and ignored
    """

    def __init__(self, stamp_size=None, stamp_mode=None, sed=None, _parent_class=False, **kwargs):
        super().__init__(_parent_class=True, **kwargs)
        self._warn_unknown_kwargs(kwargs, _parent_class=_parent_class)
        handle = getattr(self._image, "psf_handle", None)
        if handle is None:
            raise ValueError("PSFExGridPSF needs an image with a psf_handle (see campari.decam.image)")
        if stamp_size is None or int(stamp_size) != stamp_size or stamp_size < 1 or stamp_size % 2 != 1:
            raise ValueError(f"stamp_size must be an odd positive integer, got {stamp_size}")
        self._stamp_size = int(stamp_size)
        self._mode = parse_stamp_mode(handle.mode if stamp_mode is None else stamp_mode)
        self._model = handle.model()

    @property
    def stamp_size(self):
        return self._stamp_size

    def get_stamps(self, xs, ys, x0, y0):
        """Unit-flux stamps for point sources at (xs, ys), all centred on pixel (x0, y0).

        Returns an array (stamp_size**2, n); column k is the flattened [y, x] stamp of source k. Flux that falls
        outside the stamp is lost, so a column sums to the enclosed fraction.
        """
        if not (isinstance(x0, numbers.Integral) and isinstance(y0, numbers.Integral)):
            raise TypeError(f"x0 and y0 must be integers, got {type(x0)} and {type(y0)}")
        xs = np.atleast_1d(np.asarray(xs, dtype=np.float64)).ravel()
        ys = np.atleast_1d(np.asarray(ys, dtype=np.float64)).ravel()
        size = self._stamp_size
        stamps, ix0, iy0, valid = psf_stamps_batch(self._model, xs + 1.0, ys + 1.0, mode=self._mode,
                                                   backend="numpy")
        if not np.all(valid):
            raise ValueError(f"PSF rendering failed for {np.sum(~valid)} of {len(xs)} positions")

        out = np.zeros((len(xs), size, size))
        width = stamps.shape[1]
        # Offset of each rendered stamp's corner within the output frame.
        off_x = ix0 - (int(x0) - size // 2)
        off_y = iy0 - (int(y0) - size // 2)
        for k, (ox, oy) in enumerate(zip(off_x, off_y)):
            left, right = max(ox, 0), min(ox + width, size)
            bottom, top = max(oy, 0), min(oy + width, size)
            if left < right and bottom < top:
                out[k, bottom:top, left:right] = stamps[k, bottom - oy:top - oy, left - ox:right - ox]
        return out.reshape(len(xs), size * size).T

    def get_stamp(self, x=None, y=None, x0=None, y0=None, flux=1.):
        """See snappl.psf.PSF.get_stamp."""
        x = self._x if x is None else float(x)
        y = self._y if y is None else float(y)
        x0 = int(np.floor(x + 0.5)) if x0 is None else x0
        y0 = int(np.floor(y + 0.5)) if y0 is None else y0
        return self.get_stamps([x], [y], x0, y0)[:, 0].reshape(self._stamp_size, self._stamp_size) * flux


def register_psf_class(name, psf_class):
    """Make PSF.get_psf_object(name, ...) return a psf_class instance. Safe to call repeatedly."""
    _REGISTERED[name] = psf_class
    if getattr(PSF.get_psf_object, "_campari_decam_wrapper", False):
        return
    original = PSF.get_psf_object  # bound to PSF

    def get_psf_object(cls, psfclass, *args, **kwargs):
        if psfclass not in _REGISTERED:
            return original(psfclass, *args, **kwargs)
        # Same positional order as the snappl method.
        kwargs.update(zip(("x", "y", "band", "observation_id", "sca", "image", "seed"), args))
        return _REGISTERED[psfclass](_called_from_get_psf_object=True, **kwargs)

    get_psf_object.__doc__ = original.__doc__
    get_psf_object._campari_decam_wrapper = True
    PSF.get_psf_object = classmethod(get_psf_object)


register_psf_class("PSFExGridPSF", PSFExGridPSF)
