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


def _read_attrs(f):
    attrs = {}
    for key, value in f.attrs.items():
        attrs[key] = _as_str(value) if isinstance(value, (bytes, np.bytes_, str)) else value
    if _LONG_ATTR_GROUP in f:
        for key, dset in f[_LONG_ATTR_GROUP].items():
            attrs[key] = _as_str(dset[()])
    return attrs


def read_stampset(path, rows=None):
    """Read a shard or a bundle written by `write_stampset`.

    rows, if given, is a strictly increasing sequence of row indices: only those stamps are read.
    """
    import h5py

    with h5py.File(path, "r") as f:
        if _as_str(f.attrs.get("schema", "")) != SCHEMA:
            raise ValueError(f"{path} is not a {SCHEMA} file")
        attrs = _read_attrs(f)
        if rows is None:
            sel = ()
        else:
            sel = np.asarray(rows, dtype=np.int64)
            if sel.size > 1 and np.any(np.diff(sel) <= 0):
                raise ValueError("rows must be strictly increasing")
        return StampSet(f["epochs"][sel], f["image"][sel], f["mask"][sel], f["psf_grid"][sel],
                        [_as_str(w) for w in np.atleast_1d(f["wcs"][sel])], attrs=attrs)


class ShardIndex:
    """Which target has a stamp in which row of which shard, without the pixels.

    Built once by `index_shards` (it reads only the epoch table of every shard), then used by `merge_shards`
    to read just the rows of the targets being merged, so that merging can be split over many processes and
    never holds more than a few targets' stamps in memory.

    Attributes
    ----------
    shards : list of str, shard paths
    attrs : list of dict, the file attributes of each shard without the per-exposure ones
    shard_id, row : int arrays, one entry per stamp
    name : str array, the target of each stamp
    """

    def __init__(self, shards, attrs, shard_id, row, name):
        self.shards = [str(x) for x in shards]
        self.attrs = list(attrs)
        self.shard_id = np.asarray(shard_id, dtype=np.int64)
        self.row = np.asarray(row, dtype=np.int64)
        self.name = np.asarray(name, dtype=str)

    def __len__(self):
        return len(self.row)

    @property
    def recipes(self):
        return sorted({str(a.get("recipe", "")) for a in self.attrs})

    @property
    def shared_attrs(self):
        """Attributes with the same value in every indexed shard."""
        shared = None
        for a in self.attrs:
            shared = dict(a) if shared is None else {k: v for k, v in shared.items() if k in a and a[k] == v}
        return shared or {}

    @property
    def digest(self):
        """Identifies the set of shards (names and recipes), so a bundle can tell whether it is up to date."""
        import hashlib

        text = json.dumps(sorted((pathlib.Path(sh).name, str(a.get("recipe", "")), str(a.get("fake_plan", "")))
                                 for sh, a in zip(self.shards, self.attrs)))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def names(self):
        return np.unique(self.name)

    def rows_for(self, names):
        """dict shard_id -> increasing row indices holding stamps of the given targets."""
        keep = np.flatnonzero(np.isin(self.name, np.asarray(list(names), dtype=str)))
        if keep.size == 0:
            return {}
        sid, row = self.shard_id[keep], self.row[keep]
        order = np.lexsort((row, sid))
        sid, row = sid[order], row[order]
        starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
        ends = np.r_[starts[1:], sid.size]
        return {int(sid[a]): row[a:b] for a, b in zip(starts, ends)}

    def save(self, path):
        path = pathlib.Path(path)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
        np.savez_compressed(tmp, shards=np.asarray(self.shards, dtype=str), attrs=json.dumps(self.attrs, default=str),
                            shard_id=self.shard_id, row=self.row, name=self.name)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["shards"].tolist(), json.loads(str(z["attrs"])), z["shard_id"], z["row"], z["name"])


def index_shards(shard_paths):
    """Build a ShardIndex from shard files. Reads only attributes and the epoch table of each shard."""
    import h5py

    shards, attrs, shard_id, row, name = [], [], [], [], []
    for sp in shard_paths:
        with h5py.File(sp, "r") as f:
            if _as_str(f.attrs.get("schema", "")) != SCHEMA:
                raise ValueError(f"{sp} is not a {SCHEMA} file")
            a = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in _read_attrs(f).items()
                 if k not in _PER_SHARD_ATTRS}
            names = np.char.decode(f["epochs"]["name"]) if f["epochs"].shape[0] else np.array([], dtype=str)
        if len(names) == 0:
            continue
        sid = len(shards)
        shards.append(str(sp))
        attrs.append(a)
        shard_id.append(np.full(len(names), sid, dtype=np.int64))
        row.append(np.arange(len(names), dtype=np.int64))
        name.append(names)
    if not shards:
        return ShardIndex([], [], [], [], np.array([], dtype=str))
    return ShardIndex(shards, attrs, np.concatenate(shard_id), np.concatenate(row), np.concatenate(name))


def merge_shards(shards, out_dir, targets, target_kind="sn", names=None, overwrite=True,
                 allow_mixed_recipes=False, deduplicate=False):
    """Build one object bundle per target from exposure shards.

    Parameters
    ----------
    shards : a ShardIndex, or an iterable of paths to exposure shards (indexed on the fly)
    out_dir : directory for `<name>.h5` bundles
    targets : mapping name -> (ra_deg, dec_deg)
    target_kind : "sn", "star", "fake" or "blank" for every target, or a mapping name -> kind; stored in
        each bundle
    names : optional subset of target names to write. Only their stamps are read.
    overwrite : if False, a bundle already present and built from the same set of shards is left alone

    Returns
    -------
    dict name -> path of the bundle written (or kept). Targets with no stamp in any shard are omitted.

    Shard attributes that are identical in every indexed shard (e.g. recipe, stamp mode, fit radius) are
    copied to the bundles, together with `shard_set`, a digest of the shards merged. A target of kind "fake"
    must have all its stamps from shards staged with one and the same fake plan, which its bundle records. Rows are sorted by
    (band, mjd, expnum, ccdnum). A (expnum, ccdnum) pair that appears more than once for a target is an error:
    it means two shards of the same exposure were given.
    """
    index = shards if isinstance(shards, ShardIndex) else index_shards(shards)
    if len(index.recipes) > 1 and not allow_mixed_recipes:
        raise ValueError(f"Shards were staged with different recipes: {index.recipes}")
    if len(index.recipes) > 1:
        for critical in ("stamp_mode", "r_fit", "ignored_dq_codes"):
            vals = {str(a.get(critical, "")) for a in index.attrs if critical in a}
            if len(vals) > 1:
                raise ValueError(f"Cannot mix shards with different {critical}: {sorted(vals)}")
    recipe = "+".join(index.recipes) if len(index.recipes) > 1 else (index.recipes[0] if index.recipes else "")
    shared = index.shared_attrs
    shard_set = index.digest

    wanted = set(str(n) for n in (targets if names is None else names))
    wanted &= set(index.names().tolist())
    out_dir = pathlib.Path(out_dir)

    written = {}
    if not overwrite:
        import h5py

        for name in sorted(wanted):
            path = out_dir / f"{name}.h5"
            if path.exists():
                try:
                    with h5py.File(path, "r") as f:
                        same = _as_str(f.attrs.get("shard_set", "")) == shard_set
                except OSError:
                    same = False
                if same:
                    written[name] = path
        wanted -= set(written)

    per_target, fake_plans = {}, {}
    for sid, rows in index.rows_for(wanted).items():
        part = read_stampset(index.shards[sid], rows=rows)
        row_names = np.char.decode(part.epochs["name"])
        for name in (str(n) for n in np.unique(row_names)):
            if name in wanted:
                per_target.setdefault(name, []).append(part.select(row_names == name))
                fake_plans.setdefault(name, set()).add(str(index.attrs[sid].get("fake_plan", "")))

    for name, parts in per_target.items():
        merged = StampSet.concatenate(parts)
        order = np.lexsort((merged.epochs["ccdnum"], merged.epochs["expnum"], merged.epochs["mjd"],
                            merged.epochs["band"]))
        merged = merged.select(order)
        keys = merged.epochs[["expnum", "ccdnum"]]
        if len(np.unique(keys)) != len(keys):
            if not deduplicate:
                raise ValueError(f"Target {name} has duplicate (expnum, ccdnum) stamps; were shards of one "
                                 "exposure given twice?")
            ep = merged.epochs
            best = {}
            for idx_row in range(len(ep)):
                k_ec = (int(ep["expnum"][idx_row]), int(ep["ccdnum"][idx_row]))
                st_i = int(ep["status"][idx_row])
                rank = (bool(np.isfinite(ep["zp"][idx_row])), st_i == 0, -st_i.bit_count())
                if k_ec not in best or rank > best[k_ec][0]:
                    best[k_ec] = (rank, idx_row)
            keep_idx = sorted(v[1] for v in best.values())
            merged = merged.select(np.asarray(keep_idx, dtype=np.int64))
        ra, dec = targets[name]
        kind = target_kind.get(name, "sn") if isinstance(target_kind, dict) else target_kind
        merged.attrs = dict(shared)
        if kind == "fake":
            # Real targets do not depend on the fake plan, but a fake's stamps mean nothing without it.
            plans = fake_plans[name]
            if len(plans) != 1 or "" in plans:
                raise ValueError(f"Fake target {name} has stamps from shards with fake plans {sorted(plans)}; "
                                 "every shard must have been staged with the same plan")
            merged.attrs["fake_plan"] = next(iter(plans))
        written[name] = write_stampset(out_dir / f"{name}.h5", merged, "bundle", name=name, ra=float(ra),
                                       dec=float(dec), target_kind=kind, recipe=recipe, shard_set=shard_set)
    return written


def _read_target_table(path):
    """name -> (ra, dec) and name -> kind from a target list CSV (columns name, ra, dec, kind)."""
    import csv

    positions, kinds = {}, {}
    with open(path, newline="") as f:
        for rec in csv.DictReader(f):
            positions[rec["name"]] = (float(rec["ra"]), float(rec["dec"]))
            kinds[rec["name"]] = rec.get("kind", "sn") or "sn"
    return positions, kinds


def main(argv=None):
    """`index`: scan a shard directory. `merge`: build bundles for all, or a slice, of the targets."""
    import argparse
    import time

    parser = argparse.ArgumentParser(prog="python -m campari.decam.bundle", description=main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="index the shards of one or more directories")
    p_index.add_argument("--shards", required=True, nargs="+", help="directory/directories holding shard_<expnum>.h5")
    p_index.add_argument("--out", required=True, help="index file to write (.npz)")
    p_merge = sub.add_parser("merge", help="build object bundles")
    p_merge.add_argument("--index", required=True, help="index file from the index command")
    p_merge.add_argument("--targets", required=True, nargs="+", help="target list(s), CSV with name, ra, dec, kind")
    p_merge.add_argument("--out-dir", required=True)
    p_merge.add_argument("--slice", default="0/1", help="i/n: this process handles chunks i, i+n, ... of the targets")
    p_merge.add_argument("--chunk", type=int, default=25, help="targets read from the shards together")
    p_merge.add_argument("--overwrite", action="store_true", help="rebuild bundles that are already up to date")
    p_merge.add_argument("--allow-mixed-recipes", action="store_true",
                         help="allow merging shards from compatible recipes (identical stamp_mode, r_fit, DQ rule)")
    p_merge.add_argument("--deduplicate", action="store_true",
                         help="deduplicate repeated (expnum, ccdnum) stamps, keeping highest-quality stamp")
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.command == "index":
        paths = []
        for sdir in args.shards:
            paths.extend(sorted(pathlib.Path(sdir).glob("shard_*.h5")))
        index = index_shards(paths)
        index.save(args.out)
        print(f"indexed {len(index.shards)} shards with stamps (of {len(paths)} files), {len(index)} stamps, "
              f"{len(index.names())} targets, recipes {index.recipes}, shard set {index.digest}, "
              f"{time.time() - t0:.0f} s", flush=True)
        return 0

    index = ShardIndex.load(args.index)
    positions, kinds = {}, {}
    for path in args.targets:
        pos, kind = _read_target_table(path)
        clash = set(pos) & set(positions)
        if clash:
            raise SystemExit(f"{len(clash)} target names appear in more than one target list, e.g. {sorted(clash)[:3]}")
        positions.update(pos)
        kinds.update(kind)
    present = set(index.names().tolist())
    # Neighbouring targets fall on the same CCDs of the same exposures: order by sky cell so a chunk is local.
    todo = sorted((n for n in positions if n in present),
                  key=lambda n: (round(positions[n][1] / 0.15), positions[n][0]))
    chunks = [todo[i:i + args.chunk] for i in range(0, len(todo), args.chunk)]
    part, nparts = (int(x) for x in args.slice.split("/"))
    mine = chunks[part::nparts]
    done = 0
    for k, chunk in enumerate(mine):
        written = merge_shards(index, args.out_dir, positions, target_kind=kinds, names=chunk,
                               overwrite=args.overwrite, allow_mixed_recipes=args.allow_mixed_recipes,
                               deduplicate=args.deduplicate)
        done += len(written)
        print(f"chunk {k + 1}/{len(mine)}: {len(written)} bundles, total {done}, {time.time() - t0:.0f} s",
              flush=True)
    print(f"slice {args.slice}: {done} bundles for {sum(len(c) for c in mine)} targets with stamps "
          f"({len(positions) - len(todo)} listed targets have no stamp), {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
