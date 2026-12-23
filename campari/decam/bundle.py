"""Stamp-bundle file format for DECam scene-modelling photometry.

Two HDF5 file kinds share one layout:

* an **exposure shard** holds every stamp cut from one exposure (all CCDs, all targets). Staging writes
  one shard per exposure, so parallel staging workers never write to the same file;
* an **object bundle** holds every stamp of one target (all exposures, all bands). `merge_shards` builds
  bundles from shards, and the fit stage reads bundles.

Layout (N = number of stamps in the file, S = stamp size in pixels, M = PSFEx grid size)::

    /            attrs: schema, kind ("shard" | "bundle"), stamp_size, recipe (staging recipe id),
                        plus for a bundle: name, ra, dec, target_kind
                        plus for a shard:  expnum, band, ledger (JSON: per-CCD status and failure reasons)
    /epochs      (N,)       structured table, dtype EPOCH_DTYPE
    /image       (N, S, S)  float32  sky-subtracted pixels, ADU, native (never resampled)
    /mask        (N, S, S)  int16    NOIRLab CP data-quality codes after the package's translation
                                     (0 = good); pixels off the CCD carry MASK_NOCOVER
    /psf_grid    (N, M, M)  float32  PSFEx model evaluated at the target position: the oversampled grid
                                     that `decam_cosmology.calibration.psf` renders with Lanczos-3
    /wcs         (N,)       str      FITS header text of the registered full-CCD WCS (TPV)
    /long_attrs  group      str      file attributes too long for an HDF5 attribute (read back as attrs)

Conventions
-----------
* Pixel coordinates are 0-based with pixel centres at integers (the snappl convention). The package's PSF
  functions take 1-based FITS coordinates: add 1.
* `image[k, j, i]` is full-CCD pixel `(x0[k] + i, y0[k] + j)`.
* Fluxes are in ADU of the whole exposure. `mag = -2.5 log10(flux_adu) + zp`.
* The stamp is small (tens of arcsec), so one PSF evaluated at the target position stands for the whole
  stamp. Calibration stars are measured at staging time with the full spatially varying model.
* Per-pixel variance for the fit is sky-only: `sky_sigma**2` on good pixels. Source and host Poisson noise
  are added to the reported errors afterwards, from `gain`, `sky_level` and the fitted model.
"""

import json
import os
import pathlib

import numpy as np

SCHEMA = "CAMPARI_DECAM_BUNDLE_V1"

# Mask value for stamp pixels that fall off the CCD. Matches decam_cosmology.pixels.masks.NOCOVER.
MASK_NOCOVER = 128

# Bits of the per-epoch `status` column. 0 means usable.
STATUS_PARTIAL = 1       # stamp runs off the CCD edge
STATUS_ZP_FAILED = 2     # no scene-model-PSF zeropoint for this CCD
STATUS_AST_POOR = 4      # astrometric registration worse than the staging gate
STATUS_MASKED_CORE = 8   # masked pixels within the core of the target

EPOCH_DTYPE = np.dtype([
    ("name", "S32"),          # target name (same for every row of a bundle)
    ("expnum", "i8"),
    ("ccdnum", "i4"),
    ("detpos", "S4"),         # CCD name, e.g. N10
    ("band", "S1"),
    ("mjd", "f8"),            # same convention as the MJD column of the decam_cosmology points tables
    ("night", "i4"),          # floor(mjd - 0.5), the package's NIGHT_INT
    ("exptime", "f4"),
    ("airmass", "f4"),
    ("propid", "S16"),
    ("plver", "S16"),         # CP processing version
    ("x0", "i4"),             # full-CCD pixel of stamp pixel [0, 0]
    ("y0", "i4"),
    ("xc", "f8"),             # target position on the full CCD through the registered WCS
    ("yc", "f8"),
    ("gain", "f4"),           # e-/ADU
    ("rdnoise", "f4"),        # e-
    ("sky_level", "f4"),      # ADU, the sky that was subtracted at the target
    ("sky_sigma", "f4"),      # ADU per pixel, robust sky noise of the CCD
    ("fwhm_px", "f4"),        # seeing FWHM from the star catalogue
    ("psf_fwhm", "f4"),       # PSFEx PSF_FWHM, the scale the stamp mode truncates on
    ("psf_samp", "f4"),       # PSFEx PSF_SAMP, native pixels per grid step
    ("zp", "f8"),             # scene-model-PSF zeropoint at the target, NaN if unsolved
    ("zp_err", "f8"),
    ("zp_nstar", "i4"),
    ("zp_ladder", "S32"),     # reference-catalogue ladder the zeropoint is tied to
    ("zp_pipe", "f8"),        # the package's own native zeropoint, for reference only
    ("astrms", "f4"),         # registration RMS against Gaia, pixels
    ("i10obs", "f4"),         # passband first moments, for downstream chromatic corrections
    ("i10std", "f4"),
    ("status", "i4"),
])

_REQUIRED_STACKS = ("image", "mask", "psf_grid")

# File attributes longer than this are stored as datasets under _LONG_ATTR_GROUP and read back as attributes.
_MAX_ATTR_BYTES = 32000

# Shard attributes that describe one exposure. Every other attribute that is identical in all the shards merged
# into a bundle (recipe, stamp mode, fit radius, software digests) is copied to the bundle.
_PER_SHARD_ATTRS = ("schema", "kind", "stamp_size", "expnum", "band", "ledger")
_LONG_ATTR_GROUP = "long_attrs"


def _as_str(value):
    return value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)


class StampSet:
    """Stamps and their per-epoch metadata, as held in one shard or one bundle.

    Attributes
    ----------
    epochs : numpy structured array, dtype EPOCH_DTYPE, shape (N,)
    image : float32 array (N, S, S)
    mask : int16 array (N, S, S)
    psf_grid : float32 array (N, M, M)
    wcs : list of N str, FITS header text
    attrs : dict of file-level attributes
    """

    def __init__(self, epochs, image, mask, psf_grid, wcs, attrs=None):
        self.epochs = np.asarray(epochs, dtype=EPOCH_DTYPE)
        self.image = np.asarray(image, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=np.int16)
        self.psf_grid = np.asarray(psf_grid, dtype=np.float32)
        self.wcs = [_as_str(w) for w in wcs]
        self.attrs = dict(attrs or {})
        self._check()

    def _check(self):
        n = len(self.epochs)
        for label, arr in (("image", self.image), ("mask", self.mask), ("psf_grid", self.psf_grid)):
            if arr.ndim != 3 or arr.shape[0] != n or arr.shape[1] != arr.shape[2]:
                raise ValueError(f"{label} must have shape (N, k, k) with N={n}, got {arr.shape}")
        if self.image.shape != self.mask.shape:
            raise ValueError(f"image {self.image.shape} and mask {self.mask.shape} differ in shape")
        if len(self.wcs) != n:
            raise ValueError(f"wcs has {len(self.wcs)} entries for {n} epochs")

    def __len__(self):
        return len(self.epochs)

    @property
    def stamp_size(self):
        return int(self.image.shape[1])

    def select(self, keep):
        """A StampSet holding the rows picked by a boolean mask or an index array."""
        keep = np.asarray(keep)
        idx = np.flatnonzero(keep) if keep.dtype == bool else keep
        return StampSet(self.epochs[idx], self.image[idx], self.mask[idx], self.psf_grid[idx],
                        [self.wcs[i] for i in idx], attrs=self.attrs)

    def band(self, band):
        """The rows of one band, sorted by MJD."""
        sub = self.select(self.epochs["band"] == np.bytes_(band))
        return sub.select(np.argsort(sub.epochs["mjd"], kind="stable"))

    @staticmethod
    def concatenate(sets, attrs=None):
        sets = [s for s in sets if len(s) > 0]
        if not sets:
            raise ValueError("No stamps to concatenate")
        sizes = {s.stamp_size for s in sets}
        grids = {s.psf_grid.shape[1] for s in sets}
        if len(sizes) != 1 or len(grids) != 1:
            raise ValueError(f"Cannot concatenate stamp sizes {sizes} / PSF grid sizes {grids}")
        return StampSet(np.concatenate([s.epochs for s in sets]),
                        np.concatenate([s.image for s in sets]),
                        np.concatenate([s.mask for s in sets]),
                        np.concatenate([s.psf_grid for s in sets]),
                        [w for s in sets for w in s.wcs],
                        attrs=attrs)


def write_stampset(path, stampset, kind, **attrs):
    """Write a StampSet to `path` atomically (temporary file in the same directory, then rename).

    kind is "shard" or "bundle". Extra keyword arguments become file attributes; dict values are stored
    as JSON text.
    """
    import h5py

    if kind not in ("shard", "bundle"):
        raise ValueError(f"kind must be 'shard' or 'bundle', got {kind!r}")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    all_attrs = {**stampset.attrs, **attrs}
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["schema"] = SCHEMA
            f.attrs["kind"] = kind
            f.attrs["stamp_size"] = stampset.stamp_size if len(stampset) else 0
            for key, value in all_attrs.items():
                if key in ("schema", "kind", "stamp_size"):
                    continue
                if isinstance(value, (dict, list)):
                    value = json.dumps(value)
                elif isinstance(value, (bytes, np.bytes_, np.str_)):
                    value = _as_str(value)
                elif isinstance(value, np.generic):
                    value = value.item()
                if isinstance(value, str) and len(value.encode()) > _MAX_ATTR_BYTES:
                    # HDF5 attributes are limited to 64 KiB; long text (e.g. a ledger) goes in a dataset.
                    f.create_dataset(f"{_LONG_ATTR_GROUP}/{key}", data=value,
                                     dtype=h5py.string_dtype(encoding="utf-8"))
                else:
                    f.attrs[key] = value
            f.create_dataset("epochs", data=stampset.epochs)
            n = len(stampset)
            for label in _REQUIRED_STACKS:
                arr = getattr(stampset, label)
                chunks = (1,) + arr.shape[1:] if n else None
                f.create_dataset(label, data=arr, chunks=chunks, compression="gzip" if n else None,
                                 compression_opts=1 if n else None, shuffle=bool(n))
            f.create_dataset("wcs", data=np.array(stampset.wcs, dtype=object),
                             dtype=h5py.string_dtype(encoding="utf-8"))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_stampset(path):
    """Read a shard or a bundle written by `write_stampset`."""
    import h5py

    with h5py.File(path, "r") as f:
        if _as_str(f.attrs.get("schema", "")) != SCHEMA:
            raise ValueError(f"{path} is not a {SCHEMA} file")
        attrs = {}
        for key, value in f.attrs.items():
            attrs[key] = _as_str(value) if isinstance(value, (bytes, np.bytes_, str)) else value
        if _LONG_ATTR_GROUP in f:
            for key, dset in f[_LONG_ATTR_GROUP].items():
                attrs[key] = _as_str(dset[()])
        return StampSet(f["epochs"][()], f["image"][()], f["mask"][()], f["psf_grid"][()],
                        [_as_str(w) for w in f["wcs"][()]], attrs=attrs)


def merge_shards(shard_paths, out_dir, targets, target_kind="sn", names=None):
    """Build one object bundle per target from exposure shards.

    Parameters
    ----------
    shard_paths : iterable of paths to exposure shards
    out_dir : directory for `<name>.h5` bundles
    targets : mapping name -> (ra_deg, dec_deg)
    target_kind : "sn", "star", "fake" or "blank"; stored in each bundle
    names : optional subset of target names to write

    Returns
    -------
    dict name -> path of the bundle written. Targets with no stamp in any shard are omitted.

    Shard attributes that are identical in every contributing shard (e.g. recipe, stamp mode, fit radius) are
    copied to the bundles. Rows are sorted by (band, mjd, expnum, ccdnum). A (expnum, ccdnum) pair that appears more than once
    for a target is an error: it means two shards of the same exposure were given.
    """
    wanted = set(targets if names is None else names)
    per_target = {}
    recipes = set()
    shared = None
    for sp in shard_paths:
        shard = read_stampset(sp)
        if len(shard) == 0:
            continue
        recipes.add(str(shard.attrs.get("recipe", "")))
        common = {k: v for k, v in shard.attrs.items() if k not in _PER_SHARD_ATTRS}
        shared = common if shared is None else {k: v for k, v in shared.items() if k in common and common[k] == v}
        row_names = np.char.decode(shard.epochs["name"])
        for name in (str(n) for n in np.unique(row_names)):
            if name in wanted:
                per_target.setdefault(name, []).append(shard.select(row_names == name))
    if len(recipes) > 1:
        raise ValueError(f"Shards were staged with different recipes: {sorted(recipes)}")
    recipe = recipes.pop() if recipes else ""

    out_dir = pathlib.Path(out_dir)
    written = {}
    for name, parts in per_target.items():
        merged = StampSet.concatenate(parts)
        order = np.lexsort((merged.epochs["ccdnum"], merged.epochs["expnum"], merged.epochs["mjd"],
                            merged.epochs["band"]))
        merged = merged.select(order)
        keys = merged.epochs[["expnum", "ccdnum"]]
        if len(np.unique(keys)) != len(keys):
            raise ValueError(f"Target {name} has duplicate (expnum, ccdnum) stamps; were shards of one "
                             "exposure given twice?")
        ra, dec = targets[name]
        merged.attrs = dict(shared or {})
        written[name] = write_stampset(out_dir / f"{name}.h5", merged, "bundle", name=name, ra=float(ra),
                                       dec=float(dec), target_kind=target_kind, recipe=recipe)
    return written
