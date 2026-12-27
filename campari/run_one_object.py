# Standard Library
from collections import deque
import copy
import pathlib
import warnings

# Common Library

import numpy as np
from numpy.linalg import LinAlgError
import multiprocessing
import scipy.sparse as sp
from scipy import ndimage
import sys
from types import SimpleNamespace

# Astronomy Library
from astropy.utils.exceptions import AstropyWarning
from erfa import ErfaWarning

# SN-PIT
from campari.data_construction import construct_images, prep_data_for_fit
from campari.model_building import (
    _parse_psf_kwargs,
    generate_guess,
    make_grid,
    build_model_for_one_image,
)
from campari.plotting import plot_cutouts
from campari.solver import SceneAccumulator, smoothness_regulariser
from campari.utils import (banner, calculate_local_surface_brightness, campari_lightcurve_model,
                           convert_band_name, get_weights, in_transient_window)
from snappl.config import Config
from snappl.logger import SNLogger
from snappl.psf import PSF

# This supresses a warning because the Open Universe Simulations dates are not
# FITS compliant.
warnings.simplefilter("ignore", category=AstropyWarning)
# Because the Open Universe Sims have dates from the future, we supress a
# warning about using future dates.
warnings.filterwarnings("ignore", category=ErfaWarning)

r"""
Cole Meldorf 2025
Adapted from code by Pedro Bernardinelli

                    ___
                   / _ \___  __ _  ___ ____
                  / , _/ _ \/  ' \/ _ `/ _ \
                 /_/|_|\___/_/_/_/\_,_/_//_/
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢠⣔⣴⣦⣔⣠⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣼⣿⣭⣿⣟⣿⣿⣿⣅⢀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣾⣷⣾⣿⣿⣿⣿⣿⣿⣿⡶⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣄⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡇⠄⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⣠⠤⢤⣄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⠀⡠⢒⣿⣿⣿⣠⠋⠀⠀⠀⠀⠀⠀⣀⣀⠤⠶⠿⠿⠛⠿⠿⠿⢻⢿⣿⣿⣿⠿⠟⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠀⡞⢀⣿⣿⣿⡟⠃⠀⠀⠀⣀⡰⠶⠛⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⠀⠃⠘⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⠀⠀⠀⠀⠀⠀⠀⠘⢧⣤⣈⣡⣤⠤⠴⠒⠊⠉⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀


                 _____  __     ___  __________
                / __/ |/ /    / _ \/  _/_  __/
               _\ \/    /    / ___// /  / /
              /___/_/|_/    /_/  /___/ /_/


"""


def _build_model_for_one_image_worker(index, kwarg_dict):
    image = _shared_image_list[index]
    whole_sca_wcs = _shared_whole_sca_wcs_list[index]
    return build_model_for_one_image(image=image, image_index=index, whole_sca_wcs=whole_sca_wcs, **kwarg_dict)


def _count_transient_free(diaobj, mjd):
    """(pre, post): images before the transient window, and all other images without a free flux.

    With mjd_intervals, images in the gaps count as post, so that pre + post is always the number of images without the
    transient.
    """
    mjd = np.asarray(mjd, dtype=float)
    pre = np.sum(mjd < diaobj.mjd_start)
    return pre, np.sum(~in_transient_window(diaobj, mjd)) - pre


def _iterate_models(indices, cutout_image_list, whole_sca_wcs_list, kwarg_dict, nprocs):
    """Yield (index, grid array, transient array) from build_model_for_one_image for each index, in order.

    At most 2 * nprocs results exist at any time, so memory does not grow with the number of images.
    """
    if nprocs > 1:
        global _shared_image_list, _shared_whole_sca_wcs_list
        _shared_image_list = cutout_image_list
        _shared_whole_sca_wcs_list = whole_sca_wcs_list
        with multiprocessing.get_context("fork").Pool(nprocs) as pool:
            pending = deque()
            for i in indices:
                if len(pending) == 2 * nprocs:
                    j, result = pending.popleft()
                    yield j, *result.get()
                pending.append((i, pool.apply_async(_build_model_for_one_image_worker, args=(i, kwarg_dict))))
            while pending:
                j, result = pending.popleft()
                yield j, *result.get()
    else:
        for i in indices:
            yield i, *build_model_for_one_image(image=cutout_image_list[i], image_index=i,
                                                whole_sca_wcs=whole_sca_wcs_list[i], **kwarg_dict)


def _scene_regulariser(smoothness, reference_image, ra_grid, dec_grid):
    """Penalty matrix for photometry.campari.solver_options.smoothness, or None if it is 0 or there is no grid.

    The penalty is smoothness * integral of (d2 f/dx2)^2 + (d2 f/dy2)^2, where f is the scene's flux per square pixel,
    in the units of the common zeropoint, and x, y are pixels of reference_image, on which the grid was defined. So
    1 / sqrt(smoothness) is roughly the largest curvature of f left alone, whatever the grid spacing.
    """
    if not (np.isfinite(smoothness) and smoothness >= 0):
        raise ValueError(f"photometry.campari.solver_options.smoothness must be 0 or positive, not {smoothness}.")
    if smoothness == 0 or np.size(ra_grid) == 0:
        return None
    x, y = reference_image.get_wcs().world_to_pixel(ra_grid, dec_grid)
    steps = np.diff(np.sort(x))
    spacing = steps[steps > 0.01].min()  # smaller steps are WCS rounding within a column of the grid
    # A grid point holds flux f * spacing^2, a second difference is spacing^2 times a second derivative, and each
    # point stands for an area spacing^2: (spacing^2 * spacing^2)^-2 * spacing^2 = spacing^-6.
    return smoothness_regulariser(x, y, smoothness / spacing**6, spacing=spacing)


class BlockFit:
    """The scene model of one object in one band, fitted with campari.solver one image at a time, without building the
    global design matrix.

    The images must be sorted with the detection images last, as in run_one_object. The sky constant of
    subtract_background_method == "fit" is a parameter private to each image here.

    The model images need the design arrays again after the solution is known. They are kept in memory
    up to photometry.campari.solver_cache_gb (default 2), and rebuilt for the images beyond that.

    Settings under photometry.campari.solver_options, both optional:
    rcond: relative eigenvalue cut of the scene solution, see SceneAccumulator.solve. Default null, the solver's own.
    smoothness: strength of the curvature penalty on the scene, see _scene_regulariser. Default 0, no penalty. Needs a
        regular grid.

    With movable=True the transient's position can be changed, see `evaluate`. The pixels, their weights and the grid
    stay those of the input position, so that solutions at different positions minimise the same function. The grid
    arrays of the detection images are then always kept, whatever the cache size.

    With reweightable=True (which implies movable) the pixel weights can be changed too, see `set_weights`. The grid
    arrays of all images are then kept, in single precision, whose rounding is far below any other error of the PSF
    model. Only the pixels with weight and their direct neighbours are kept, which halves the memory: a deep field has
    thousands of images. Models are 0 on the other pixels.
    """

    def __init__(self, cutout_image_list, whole_sca_wcs_list, weights, num_detect_images, kwarg_dict, nprocs,
                 movable=False, reweightable=False):
        movable = movable or reweightable
        self.images = cutout_image_list
        self.wcs_list = whole_sca_wcs_list
        self.weights = self.initial_weights = weights
        self.num_detect_images = num_detect_images
        self.num_dark = len(cutout_image_list) - num_detect_images
        self.nprocs = nprocs
        self.fit_sky = kwarg_dict["subtract_background_method"] == "fit"
        self.grid_size = np.size(kwarg_dict["ra_grid"])
        self.prebuilt_psf = kwarg_dict["prebuilt_psf_matrix"]
        self.prebuilt_sn = kwarg_dict["prebuilt_sn_matrix"]
        num_images = len(cutout_image_list)
        if self.prebuilt_psf is not None and \
                self.prebuilt_psf.shape[1] not in (self.grid_size, self.grid_size + num_images * self.fit_sky):
            raise ValueError(f"The prebuilt PSF matrix has {self.prebuilt_psf.shape[1]} columns, but the grid has "
                             f"{self.grid_size} points.")
        if movable and self.prebuilt_sn is not None:
            raise ValueError("The position cannot be fitted with a prebuilt transient matrix.")
        # The model builder would append a sky column for every image to every image's array.
        self.kwarg_dict = kwarg_dict | {"subtract_background_method": None}

        self.data = [im.data.flatten() for im in cutout_image_list]
        # Pixels whose grid arrays are kept, for each image.
        self.rows = [self._rows_to_keep(i) if reweightable else slice(None) for i in range(num_images)]
        cache_bytes = Config.get().value("photometry.campari.solver_cache_gb", default=2) * 1e9
        self.cache = {}
        options = Config.get().value("photometry.campari.solver_options", default=None) or {}
        unknown = set(options) - {"rcond", "smoothness"}
        if unknown:
            raise ValueError(f"Unknown photometry.campari.solver_options: {sorted(unknown)}")
        rcond = options.get("rcond")
        # float() because YAML reads numbers like 1e-10 as strings.
        self.rcond = None if rcond is None else float(rcond)
        regulariser = _scene_regulariser(float(options.get("smoothness") or 0), cutout_image_list[0],
                                         kwarg_dict["ra_grid"], kwarg_dict["dec_grid"])
        self.regulariser = regulariser

        config = Config.get()
        raw_backend = config.value("photometry.campari.backend", default="cpu")
        backend = str("cpu" if raw_backend is None else raw_backend).strip().lower()
        if backend not in ("cpu", "cupy", "auto"):
            raise ValueError(f"photometry.campari.backend must be 'cpu', 'cupy', or 'auto', not {raw_backend!r}.")
        self.backend = backend
        self._gpu = False
        self._gpu_solver_only = False
        self._cupy = None
        self._psf_gpu = None
        self._solver_gpu = None

        self.offset = (0.0, 0.0)
        self.solution = None
        self.movable, self.reweightable = movable, reweightable
        self._last_columns = {}
        self._gpu_last_det = None
        self._fixed_det_transients_gpu = None
        self._adopted_det_transients_gpu = None
        self._det_x0 = []
        self._det_y0 = []
        self._det_gather_idx_gpu = None
        self._r_det_max = 0
        self._L_anchor_gpu = None
        self._transient_stamp_mode = None
        self._transients = None

        if backend != "cpu":
            from campari import solver_gpu
            from campari.decam import psf_gpu
            avail = psf_gpu.is_cupy_available()
            if backend == "cupy" and not avail:
                raise RuntimeError("photometry.campari.backend='cupy' requested, but no CUDA GPU / CuPy runtime "
                                   "is available")
            if avail:
                import cupy as cp
                self._cupy = cp
                self._psf_gpu = psf_gpu
                self._solver_gpu = solver_gpu
                galaxy_class = config.value("photometry.campari.psf.galaxy_class")
                transient_class = config.value("photometry.campari.psf.transient_class")
                galaxy_kwargs = _parse_psf_kwargs(config.value("photometry.campari.psf.galaxy_kwargs", default=[]))
                transient_kwargs = _parse_psf_kwargs(config.value("photometry.campari.psf.transient_kwargs",
                                                                     default=[]))
                if psf_gpu.can_use_gpu_psf(cutout_image_list, galaxy_class, transient_class,
                                           galaxy_kwargs=galaxy_kwargs, transient_kwargs=transient_kwargs,
                                           prebuilt_psf=self.prebuilt_psf, prebuilt_sn=self.prebuilt_sn):
                    self._gpu = True
                    self._init_gpu_full(cutout_image_list, whole_sca_wcs_list, kwarg_dict,
                                        galaxy_kwargs, transient_kwargs, regulariser)
                    return
                self._gpu_solver_only = True
                self.accumulator = solver_gpu.GpuSceneAccumulator(self.grid_size, regulariser=regulariser)
            else:
                self.accumulator = SceneAccumulator(self.grid_size, regulariser=regulariser)
        else:
            self.accumulator = SceneAccumulator(self.grid_size, regulariser=regulariser)

        for i, bg_model, transient_model in _iterate_models(range(num_images), cutout_image_list, whole_sca_wcs_list,
                                                            self.kwarg_dict, nprocs):
            A, L, names = self._design(i, bg_model, transient_model)
            if reweightable:
                A = np.asarray(A[self.rows[i]], dtype=np.float32)
            keep = reweightable or (movable and i >= self.num_dark)
            if not (movable and i >= self.num_dark):
                self._add_image(self.accumulator, i, A, L, names)
            # Slices of a prebuilt matrix cost nothing to keep.
            cache_bytes -= A.nbytes if self.prebuilt_psf is None else 0
            if cache_bytes >= 0 or keep:
                self.cache[i] = (A, L)

        if movable:
            self._transients = [self._transient_psf(i) for i in range(self.num_dark, num_images)]

    def _init_gpu_full(self, cutout_image_list, whole_sca_wcs_list, kwarg_dict, galaxy_kwargs, transient_kwargs,
                       regulariser):
        """Build static design matrices and pack data/weights on GPU without populating self.cache."""
        cp = self._cupy
        psf_gpu = self._psf_gpu
        solver_gpu = self._solver_gpu
        num_images = len(cutout_image_list)
        stamp_size = int(kwarg_dict["size"])
        a_dtype = "float32" if self.reweightable else "float64"

        self._A_pad_gpu, self._row_counts = psf_gpu.render_static_scene_gpu(
            cutout_image_list, whole_sca_wcs_list,
            kwarg_dict["ra"], kwarg_dict["dec"],
            kwarg_dict["ra_grid"], kwarg_dict["dec_grid"],
            stamp_size, self.rows,
            galaxy_stamp_mode=galaxy_kwargs.get("stamp_mode"),
            dtype=a_dtype,
        )
        r_max = self._A_pad_gpu.shape[1]
        self._r_max = r_max
        self._valid_mask_gpu = solver_gpu.make_valid_slot_mask_gpu(self._row_counts, r_max=r_max)
        self._d_pad_gpu = solver_gpu.pack_padded_rows_gpu(self.data, self.rows, self._row_counts, dtype=np.float64,
                                                          r_max=r_max)
        self._w_pad_gpu = solver_gpu.pack_padded_rows_gpu(self.weights, self.rows, self._row_counts, dtype=np.float64,
                                                          r_max=r_max)
        self._transient_stamp_mode = transient_kwargs.get("stamp_mode")

        # Precompute detection stamp integer centers without instantiating PSFExGridPSF objects.
        for i in range(self.num_dark, num_images):
            x, y = whole_sca_wcs_list[i].world_to_pixel(kwarg_dict["ra"], kwarg_dict["dec"])
            self._det_x0.append(int(np.floor(x + 0.5)))
            self._det_y0.append(int(np.floor(y + 0.5)))

        if self.num_detect_images > 0:
            det_counts = np.asarray(self._row_counts[self.num_dark:], dtype=np.int64)
            self._r_det_max = int(det_counts.max()) if det_counts.size else 0
            if self.reweightable and self._r_det_max > 0:
                gather = np.zeros((self.num_detect_images, self._r_det_max), dtype=np.int32)
                for j in range(self.num_detect_images):
                    idx = np.flatnonzero(self.rows[self.num_dark + j])
                    gather[j, :len(idx)] = idx
                self._det_gather_idx_gpu = cp.asarray(gather)

        self.accumulator = solver_gpu.GpuSceneAccumulator(self.grid_size, regulariser=regulariser)
        if self.num_dark > 0:
            if self.fit_sky:
                self._L_anchor_gpu = cp.ones((self.num_dark, r_max, 1), dtype=cp.float64)
            else:
                self._L_anchor_gpu = cp.zeros((self.num_dark, r_max, 0), dtype=cp.float64)
            self.accumulator.add_batch(
                self._A_pad_gpu[:self.num_dark],
                self._L_anchor_gpu,
                self._d_pad_gpu[:self.num_dark],
                self._w_pad_gpu[:self.num_dark],
                self._valid_mask_gpu[:self.num_dark],
                labels=("sky",) * self.fit_sky,
                start_id=0,
            )

        if not self.movable and self.num_detect_images > 0:
            step = 0.1 * float(Config.get().value("photometry.campari.pixel_scale", default=0.263))
            transients_gpu, _ = self._render_det_transient_gpu((0.0, 0.0), step, ref=None)
            self._fixed_det_transients_gpu = transients_gpu
            r_det = self._r_det_max
            trans_pad = self._pack_det_gpu(transients_gpu)
            if self.fit_sky:
                ones = cp.ones((self.num_detect_images, r_det, 1), dtype=cp.float64)
                L_det_gpu = cp.concatenate([trans_pad[:, :, None], ones], axis=2)
            else:
                L_det_gpu = trans_pad[:, :, None]
            self.accumulator.add_batch(
                self._A_pad_gpu[self.num_dark:, :r_det, :],
                L_det_gpu,
                self._d_pad_gpu[self.num_dark:, :r_det],
                self._w_pad_gpu[self.num_dark:, :r_det],
                self._valid_mask_gpu[self.num_dark:, :r_det],
                labels=("sn",) + ("sky",) * self.fit_sky,
                start_id=self.num_dark,
            )
        # Return temporary PSF-rendering and batch-accumulation scratch blocks before building sibling bands.
        cp.get_default_memory_pool().free_all_blocks()

    def _active_refraction(self):
        """Return (is_plain, refraction_obj) describing whether _transient_columns is unpatched, Refraction, or custom."""
        owner = getattr(self._transient_columns, "__self__", None)
        if owner is self:
            return True, None
        if owner is not None and hasattr(owner, "vectors") and hasattr(owner, "displacement"):
            return False, owner
        return False, None

    def _render_det_transient_gpu(self, offset, step, ref=None):
        """Render unit-flux transient stamps and sky-offset derivatives for all detection images on GPU."""
        cp = self._cupy
        n_det = self.num_detect_images
        xs_5 = np.empty((n_det, 5), dtype=np.float64)
        ys_5 = np.empty((n_det, 5), dtype=np.float64)
        stencil_e = step * np.array([0.0, 1.0, -1.0, 0.0, 0.0])
        stencil_n = step * np.array([0.0, 0.0, 0.0, 1.0, -1.0])
        amplitude = offset[2] if (ref is not None and len(offset) == 3) else (ref.amplitude if ref is not None else 0.0)
        for j in range(n_det):
            i = self.num_dark + j
            if ref is not None:
                de, dn = ref.displacement(i, amplitude - ref.validation)
                e0, n0 = offset[0] + de, offset[1] + dn
            else:
                e0, n0 = offset[0], offset[1]
            ra_5, dec_5 = self.moved_position((e0 + stencil_e, n0 + stencil_n))
            xs_5[j], ys_5[j] = self.wcs_list[i].world_to_pixel(ra_5, dec_5)
        transients_gpu, derivatives_gpu = self._psf_gpu.render_transient_batch_gpu(
            self.images[self.num_dark:],
            self._det_x0,
            self._det_y0,
            xs_5,
            ys_5,
            int(self.kwarg_dict["size"]),
            step=step,
            transient_stamp_mode=self._transient_stamp_mode,
        )
        if ref is not None and len(offset) == 3:
            vecs_gpu = cp.asarray(ref.vectors[self.num_dark:], dtype=cp.float64)
            deriv_3 = cp.einsum("npj,nj->np", derivatives_gpu, vecs_gpu)[:, :, None]
            derivatives_gpu = cp.concatenate([derivatives_gpu, deriv_3], axis=2)
        return transients_gpu, derivatives_gpu

    def _get_det_transient_batch_gpu(self, offset, step):
        """Cached GPU transient stamps (N_det, npix) and derivatives (N_det, npix, m) for all detection images."""
        is_plain, ref = self._active_refraction()
        if is_plain:
            key = ("plain", tuple(float(v) for v in offset), float(step))
        elif ref is not None:
            amplitude = offset[2] if len(offset) == 3 else ref.amplitude
            key = ("refraction", tuple(float(v) for v in offset), float(step), float(amplitude), float(ref.validation))
        else:
            key = None

        if key is not None and self._gpu_last_det is not None and self._gpu_last_det[0] == key:
            return self._gpu_last_det[1], self._gpu_last_det[2]

        if is_plain or ref is not None:
            transients_gpu, derivatives_gpu = self._render_det_transient_gpu(offset, step, ref=ref)
            self._gpu_last_det = (key, transients_gpu, derivatives_gpu)
            return transients_gpu, derivatives_gpu

        # Unknown custom monkey-patch on _transient_columns: evaluate per image and stack onto GPU.
        cp = self._cupy
        cols = [self._transient_columns(i, offset, step) for i in range(self.num_dark, len(self.images))]
        transients_gpu = cp.asarray(np.stack([np.asarray(c[0], dtype=np.float64) for c in cols], axis=0))
        derivatives_gpu = cp.asarray(np.stack([np.asarray(c[1], dtype=np.float64) for c in cols], axis=0))
        return transients_gpu, derivatives_gpu

    def _pack_det_gpu(self, arr_gpu, r_pad=None):
        """Pack (N_det, npix, ...) detection tensor into (N_det, r_pad, ...) matching A_pad_gpu."""
        cp = self._cupy
        if not self.reweightable:
            packed = arr_gpu
        elif self._r_det_max == 0:
            packed = cp.zeros((arr_gpu.shape[0], 0, *arr_gpu.shape[2:]), dtype=arr_gpu.dtype)
        else:
            valid = self._valid_mask_gpu[self.num_dark:, :self._r_det_max]
            if arr_gpu.ndim == 2:
                out = cp.take_along_axis(arr_gpu, self._det_gather_idx_gpu, axis=1)
                packed = cp.where(valid, out, 0.0)
            else:
                out = cp.take_along_axis(arr_gpu, self._det_gather_idx_gpu[:, :, None], axis=1)
                packed = cp.where(valid[:, :, None], out, 0.0)
        if r_pad is None or packed.shape[1] == r_pad:
            return packed
        pad_width = [(0, 0), (0, r_pad - packed.shape[1])] + [(0, 0)] * (packed.ndim - 2)
        return cp.pad(packed, pad_width, mode="constant", constant_values=0.0)

    def _release_gpu(self):
        """Explicitly release GPU tensors and return blocks to CuPy's memory pools."""
        cp = self._cupy
        for attr in ("_A_pad_gpu", "_d_pad_gpu", "_w_pad_gpu", "_valid_mask_gpu", "_L_anchor_gpu",
                     "_det_gather_idx_gpu", "_fixed_det_transients_gpu", "_adopted_det_transients_gpu",
                     "_gpu_last_det", "accumulator"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _rows_to_keep(self, i):
        shape = self.images[i].image_shape
        return ndimage.binary_dilation(self.weights[i].reshape(shape) > 0, structure=np.ones((3, 3))).ravel()

    def _add_image(self, accumulator, i, A, L, names, shape_derivative=None):
        rows = self.rows[i]
        accumulator.add_image(A, L[rows], self.data[i][rows], self.weights[i][rows], names,
                              shape_derivative=None if shape_derivative is None else shape_derivative[rows])

    def _times_grid(self, i, vector):
        """Image i's grid array times one value (or a row of values) per grid point; 0 for pixels that are not kept."""
        A = self.cache[i][0]
        out = np.zeros((len(self.data[i]), *np.shape(vector)[1:]))
        out[self.rows[i]] = A @ vector.astype(A.dtype)
        return out

    def _design(self, i, bg_model, transient_model):
        npix = self.images[i].data.size
        if self.prebuilt_psf is not None:
            bg_model = self.prebuilt_psf[i * npix:(i + 1) * npix, :self.grid_size]
        columns = [np.ones(npix)] if self.fit_sky else []
        sn_index = i - self.num_dark
        if sn_index >= 0:
            sn_model = self.prebuilt_sn[sn_index] if self.prebuilt_sn is not None else transient_model
            columns.insert(0, np.asarray(sn_model, dtype=float).ravel())
        return bg_model, np.array(columns).reshape(-1, npix).T, \
            ("sn",) * (sn_index >= 0) + ("sky",) * self.fit_sky

    def moved_position(self, offset):
        """(ra, dec) in degrees of the input position moved by offset = (east, north) in arcsec."""
        ra, dec = self.kwarg_dict["ra"], self.kwarg_dict["dec"]
        east, north = (np.asarray(v, dtype=float) / 3600 for v in offset)
        return ra + east / np.cos(np.radians(dec)), dec + north

    def _transient_psf(self, i):
        """(PSF object, x0, y0) as in build_model_for_one_image, for rendering image i's transient anywhere."""
        config = Config.get()
        image, wcs = self.images[i], self.wcs_list[i]
        stub = SimpleNamespace(get_wcs=lambda wcsclass=None: wcs, band=image.band, sca=image.sca,
                               observation_id=image.observation_id, psf_handle=getattr(image, "psf_handle", None))
        kwargs = _parse_psf_kwargs(config.value("photometry.campari.psf.transient_kwargs", default=[]))
        psf = PSF.get_psf_object(config.value("photometry.campari.psf.transient_class"), image=stub, sca=image.sca,
                                 observation_id=image.observation_id, stamp_size=self.kwarg_dict["size"],
                                 sed=self.kwarg_dict["sedlist"][i - self.num_dark], **kwargs)
        # The stamp stays centred on the cutout, whose centre is the pixel of the input position.
        x, y = wcs.world_to_pixel(self.kwarg_dict["ra"], self.kwarg_dict["dec"])
        return psf, int(np.floor(x + 0.5)), int(np.floor(y + 0.5))

    def _transient_columns(self, i, offset, step):
        """Unit-flux transient of image i at an offset, and its derivatives with respect to (east, north) per arcsec.

        Central differences over +/- step arcsec on the sky, so the image's WCS takes care of scale and orientation. The
        last result of each image is kept, since refits with other weights need it again.
        """
        key = (tuple(offset), step)
        if i in self._last_columns and self._last_columns[i][0] == key:
            return self._last_columns[i][1]
        if self._transients is None:
            self._transients = [self._transient_psf(j) for j in range(self.num_dark, len(self.images))]
        east = offset[0] + step * np.array([0, 1, -1, 0, 0])
        north = offset[1] + step * np.array([0, 0, 0, 1, -1])
        xs, ys = self.wcs_list[i].world_to_pixel(*self.moved_position((east, north)))
        psf, x0, y0 = self._transients[i - self.num_dark]
        if hasattr(psf, "get_stamps"):
            stamps = psf.get_stamps(xs, ys, x0=x0, y0=y0)
        else:
            stamps = np.array([psf.get_stamp(x=x, y=y, x0=x0, y0=y0, flux=1.0).ravel() for x, y in zip(xs, ys)]).T
        columns = stamps[:, 0], (stamps[:, [1, 3]] - stamps[:, [2, 4]]) / (2 * step)
        self._last_columns[i] = (key, columns)
        return columns

    def evaluate(self, offset, step, flux_widths=None):
        """Fit everything with the transient moved by offset = (east, north) arcsec from the input position.

        flux_widths : one per detection image, the width of a Gaussian prior around 0 on its flux; inf for none. It
            shrinks the fluxes, and so the weight of images with little flux in the shape terms. Such a solution serves
            to find the offset, and must not be passed to `adopt`. Its chi2_total contains the prior.

        Returns a SceneSolution whose shape_terms() describe the dependence on the offset, in arcsec. step is the
        half-width of the finite differences, in arcsec. Does not change the state, see `adopt`.
        """
        if not self.movable:
            raise ValueError("This fit was not set up with movable=True")
        accumulator = self.accumulator.copy()
        if self._gpu:
            if self.num_detect_images > 0:
                cp = self._cupy
                transients_gpu, derivatives_gpu = self._get_det_transient_batch_gpu(offset, step)
                trans_pad = self._pack_det_gpu(transients_gpu)
                K_det_gpu = self._pack_det_gpu(derivatives_gpu)
                r_det = self._r_det_max
                if self.fit_sky:
                    ones = cp.ones((self.num_detect_images, r_det, 1), dtype=cp.float64)
                    L_det_gpu = cp.concatenate([trans_pad[:, :, None], ones], axis=2)
                else:
                    L_det_gpu = trans_pad[:, :, None]
                accumulator.add_batch(
                    self._A_pad_gpu[self.num_dark:, :r_det, :],
                    L_det_gpu,
                    self._d_pad_gpu[self.num_dark:, :r_det],
                    self._w_pad_gpu[self.num_dark:, :r_det],
                    self._valid_mask_gpu[self.num_dark:, :r_det],
                    labels=("sn",) + ("sky",) * self.fit_sky,
                    start_id=self.num_dark,
                    shape_derivative_gpu=K_det_gpu,
                    flux_widths=flux_widths,
                )
            solution = accumulator.solve(rcond=self.rcond)
            solution.offset, solution.step, solution.rate = tuple(offset), step, None
            return solution
        for i in range(self.num_dark, len(self.images)):
            transient, derivative = self._transient_columns(i, offset, step)
            A, L, names = self._design(i, self.cache[i][0], transient)
            width = np.inf if flux_widths is None else flux_widths[i - self.num_dark]
            if np.isinf(width):
                self._add_image(accumulator, i, A, L, names, shape_derivative=derivative)
            else:  # the prior is one more datum: flux / width = 0 +- 1
                rows, size = self.rows[i], max(float(width), 1e-6)
                accumulator.add_image(np.vstack([A, np.zeros((1, A.shape[1]), A.dtype)]),
                                      np.vstack([L[rows], np.eye(1, L.shape[1]) / size]),
                                      np.append(self.data[i][rows], 0.0), np.append(self.weights[i][rows], 1.0), names,
                                      shape_derivative=np.vstack([derivative[rows], np.zeros(derivative.shape[1])]))
        solution = accumulator.solve(rcond=self.rcond)
        solution.offset, solution.step, solution.rate = tuple(offset), step, None
        return solution

    def set_weights(self, weights):
        """Replace the inverse variances of all pixels: a list with one flat array per image.

        Solutions made before this call must not be passed to `adopt` any more.
        """
        if not self.reweightable:
            raise ValueError("This fit was not set up with reweightable=True")
        weights = [np.asarray(w, dtype=float) for w in weights]
        for i, weight in enumerate(weights):
            # Such a pixel would be left out of the fit without a word.
            if np.any(weight[~self.rows[i]] > 0):
                raise ValueError(f"Image {i}: weight on pixels whose grid arrays were not kept, because they and "
                                 "their neighbours had no weight when the fit was set up")
        self.weights = weights
        if self._gpu:
            self._w_pad_gpu = self._solver_gpu.pack_padded_rows_gpu(weights, self.rows, self._row_counts,
                                                                    dtype=np.float64, r_max=self._r_max)
            self.accumulator = self._solver_gpu.GpuSceneAccumulator(self.grid_size, regulariser=self.regulariser)
            if self.num_dark > 0:
                self.accumulator.add_batch(
                    self._A_pad_gpu[:self.num_dark],
                    self._L_anchor_gpu,
                    self._d_pad_gpu[:self.num_dark],
                    self._w_pad_gpu[:self.num_dark],
                    self._valid_mask_gpu[:self.num_dark],
                    labels=("sky",) * self.fit_sky,
                    start_id=0,
                )
            self._cupy.get_default_memory_pool().free_all_blocks()
            return
        if self._gpu_solver_only:
            self.accumulator = self._solver_gpu.GpuSceneAccumulator(self.grid_size, regulariser=self.regulariser)
        else:
            self.accumulator = SceneAccumulator(self.grid_size, regulariser=self.regulariser)
        for i in range(self.num_dark):
            A, L = self.cache[i]
            self._add_image(self.accumulator, i, A, L, ("sky",) * self.fit_sky)

    def components(self, solution, i):
        """Models of image i as flat arrays, for a solution from `evaluate`.

        Returns (transient, slope, static, sky): the transient with its fitted flux, the size of the change of transient
        plus static scene per arcsec of offset, the static scene, and the sky constant. An error of the offset also
        changes the scene, which then disagrees with the images without the transient, so slope is not 0 for them.

        An image without any weight has no fitted sky and flux. They are then the best ones for the solution's scene and
        the weights given to the constructor, so that the image can still be compared with the model.
        """
        if self._gpu:
            cache_key = (tuple(solution.offset), solution.step)
            cached = getattr(solution, "_gpu_static_cache", None)
            if cached is None or cached[0] != cache_key:
                full_npix = len(self.data[0])
                if self.grid_size:
                    static_all = self._solver_gpu.batch_times_grid_gpu(
                        self._A_pad_gpu, self.rows, self._row_counts, full_npix, solution.grid
                    )
                else:
                    static_all = np.zeros((len(self.images), full_npix), dtype=np.float64)
                rate_all = None
                if self.grid_size and self.num_detect_images:
                    if solution.rate is None:
                        solution.rate = solution.scene_rate()
                    rate_all = self._solver_gpu.batch_times_grid_gpu(
                        self._A_pad_gpu, self.rows, self._row_counts, full_npix, solution.rate
                    )
                det_trans_host = None
                det_deriv_host = None
                if self.num_detect_images > 0:
                    trans_gpu, deriv_gpu = self._get_det_transient_batch_gpu(solution.offset, solution.step)
                    det_trans_host = self._cupy.asnumpy(trans_gpu)
                    det_deriv_host = self._cupy.asnumpy(deriv_gpu)
                cached = (cache_key, static_all, rate_all, det_trans_host, det_deriv_host)
                solution._gpu_static_cache = cached
            _, static_all, rate_all, det_trans_host, det_deriv_host = cached
            static = static_all[i]
            columns, derivative = [np.ones(len(static))] * self.fit_sky, None
            if i >= self.num_dark:
                j = i - self.num_dark
                transient_col, derivative = det_trans_host[j], det_deriv_host[j]
                columns.insert(0, transient_col)
            L = np.array(columns).reshape(-1, len(static)).T
            theta = solution.theta[i]
            if solution.npix_per_image[i] == 0 and L.shape[1] > 0:
                root = np.sqrt(self.initial_weights[i])
                data = np.where(root > 0, self.data[i], 0.0)
                theta = np.linalg.lstsq(L * root[:, None], (data - static) * root, rcond=None)[0]
            sky = theta[-1] if self.fit_sky else 0.0
            m = derivative.shape[1] if derivative is not None else (rate_all.shape[2] if rate_all is not None else 2)
            change = np.zeros((len(static), m)) if derivative is None else theta[0] * derivative
            if rate_all is not None:
                change = change + rate_all[i]
            transient = np.zeros(len(static)) if derivative is None else theta[0] * L[:, 0]
            return transient, np.hypot(*change.T), static, sky
        static = self._times_grid(i, solution.grid)
        columns, derivative = [np.ones(len(static))] * self.fit_sky, None
        if i >= self.num_dark:
            transient, derivative = self._transient_columns(i, solution.offset, solution.step)
            columns.insert(0, transient)
        L = np.array(columns).reshape(-1, len(static)).T
        theta = solution.theta[i]
        if solution.npix_per_image[i] == 0 and L.shape[1] > 0:
            root = np.sqrt(self.initial_weights[i])
            data = np.where(root > 0, self.data[i], 0.0)
            theta = np.linalg.lstsq(L * root[:, None], (data - static) * root, rcond=None)[0]
        sky = theta[-1] if self.fit_sky else 0.0
        change = np.zeros((len(static), 2)) if derivative is None else theta[0] * derivative
        if self.grid_size and self.num_detect_images:
            if solution.rate is None:
                solution.rate = solution.scene_rate()
            change = change + self._times_grid(i, solution.rate)
        transient = np.zeros(len(static)) if derivative is None else theta[0] * L[:, 0]
        return transient, np.hypot(*change.T), static, sky

    def adopt(self, solution):
        """Make a solution from `evaluate` the final one."""
        self.solution, self.offset = solution, solution.offset
        if self._gpu:
            if self.num_detect_images > 0:
                transients_gpu, _ = self._get_det_transient_batch_gpu(solution.offset, solution.step)
                self._adopted_det_transients_gpu = transients_gpu
            return
        for i in range(self.num_dark, len(self.images)):
            transient, _ = self._transient_columns(i, solution.offset, solution.step)
            A, L, _ = self._design(i, self.cache[i][0], transient)
            self.cache[i] = (A, L)

    def results(self):
        """Dict of campari_lightcurve_model arguments.

        best_fit_model_values has the same layout as in the dense solver: grid, then one sky per image if the sky is
        fit, then one flux per image (0 if not a detection image). Frees the cached arrays, so call it only once.
        """
        num_images, num_detect_images = len(self.images), self.num_detect_images
        data, weights, cache = self.data, self.weights, self.cache
        if self._gpu:
            try:
                if self.solution is None:
                    if self.movable:
                        raise ValueError("adopt() a solution first")
                    self.solution = self.accumulator.solve(rcond=self.rcond)
                solution = self.solution
                diagnostics = solution.diagnostics | {
                    "flux_flag": solution.flux_flag,
                    "sky_flag": solution.params["sky"].flag if self.fit_sky else None,
                    "n_images_rebuilt": 0,
                }
                SNLogger.debug(f"Block solver diagnostics: {diagnostics}")
                if np.any(solution.flux_flag):
                    SNLogger.warning(f"{np.sum(solution.flux_flag != 0)} of {num_detect_images} fluxes are poorly or "
                                     "not at all determined by the data. See flux_flag in solver_diagnostics and "
                                     "campari.solver.")

                trans_det_pad_gpu = None
                if num_detect_images > 0:
                    trans_det_full_gpu = (self._adopted_det_transients_gpu if self.movable
                                          else self._fixed_det_transients_gpu)
                    if trans_det_full_gpu is not None:
                        trans_det_pad_gpu = self._pack_det_gpu(trans_det_full_gpu, r_pad=self._r_max)
                model_images_1d, galaxy_only_1d = self._solver_gpu.batch_evaluate_models_gpu(
                    self._A_pad_gpu, self.rows, self._row_counts, len(data[0]),
                    self._d_pad_gpu, self._w_pad_gpu, self._valid_mask_gpu,
                    trans_det_pad_gpu, self.fit_sky, self.num_dark, solution,
                )
            finally:
                self._release_gpu()

            images = np.concatenate(data)
            wgt_matrix = np.sqrt(np.concatenate(weights))
            wgt_matrix[np.isnan(images)] = 0
            images[np.isnan(images)] = 0

            sky = solution.params.get("sky")
            sn_values = np.concatenate([np.zeros(num_images - num_detect_images), solution.flux])
            return {
                "flux": solution.flux if num_detect_images > 0 else None,
                "sigma_flux": solution.flux_sigma if num_detect_images > 0 else None,
                "flux_cov": solution.flux_cov if num_detect_images > 0 else None,
                "images": images,
                "wgt_matrix": wgt_matrix,
                "model_images": np.asarray(model_images_1d, dtype=np.float64),
                "galaxy_only_model_images": np.asarray(galaxy_only_1d, dtype=np.float64),
                "best_fit_model_values": np.concatenate([solution.grid, sky.value if self.fit_sky else [], sn_values]),
                "chi2_per_image": solution.chi2_per_image,
                "npix_per_image": solution.npix_per_image,
                "sky_fit": sky.value if self.fit_sky else None,
                "sky_fit_err": sky.sigma if self.fit_sky else None,
                "solver_diagnostics": diagnostics,
            }

        if self.solution is None:
            if self.movable:
                raise ValueError("adopt() a solution first")
            self.solution = self.accumulator.solve(rcond=self.rcond)
        solution = self.solution
        diagnostics = solution.diagnostics | {
            "flux_flag": solution.flux_flag,
            "sky_flag": solution.params["sky"].flag if self.fit_sky else None,
            "n_images_rebuilt": num_images - len(cache),
        }
        SNLogger.debug(f"Block solver diagnostics: {diagnostics}")
        if np.any(solution.flux_flag):
            SNLogger.warning(f"{np.sum(solution.flux_flag != 0)} of {num_detect_images} fluxes are poorly or not at "
                             "all determined by the data. See flux_flag in solver_diagnostics and campari.solver.")

        # Model images.
        model_images = [None] * num_images
        galaxy_only_model_images = [None] * num_images

        def store_models(i, A, L):
            rows = self.rows[i]
            model_images[i], galaxy_only_model_images[i] = np.zeros((2, len(data[i])))
            model_images[i][rows] = solution.evaluate_image(i, A, L[rows], data[i][rows], weights[i][rows])
            galaxy_only_model_images[i][rows] = solution.image_model(i, A, L[rows], exclude=("sn",))

        rebuild = [i for i in range(num_images) if i not in cache]
        for i in list(cache):
            store_models(i, *cache.pop(i))
        for i, bg_model, transient_model in _iterate_models(rebuild, self.images, self.wcs_list, self.kwarg_dict,
                                                            self.nprocs):
            store_models(i, *self._design(i, bg_model, transient_model)[:2])
        if self._gpu_solver_only:
            self._release_gpu()

        # As in the dense solver, NaN pixels are returned as 0 with zero weight, and wgt_matrix is the square root of
        # the weights.
        images = np.concatenate(data)
        wgt_matrix = np.sqrt(np.concatenate(weights))
        wgt_matrix[np.isnan(images)] = 0
        images[np.isnan(images)] = 0

        sky = solution.params.get("sky")
        sn_values = np.concatenate([np.zeros(num_images - num_detect_images), solution.flux])
        return {
            "flux": solution.flux if num_detect_images > 0 else None,
            "sigma_flux": solution.flux_sigma if num_detect_images > 0 else None,
            "flux_cov": solution.flux_cov if num_detect_images > 0 else None,
            "images": images,
            "wgt_matrix": wgt_matrix,
            "model_images": np.concatenate(model_images),
            "galaxy_only_model_images": np.concatenate(galaxy_only_model_images),
            "best_fit_model_values": np.concatenate([solution.grid, sky.value if self.fit_sky else [], sn_values]),
            "chi2_per_image": solution.chi2_per_image,
            "npix_per_image": solution.npix_per_image,
            "sky_fit": sky.value if self.fit_sky else None,
            "sky_fit_err": sky.sigma if self.fit_sky else None,
            "solver_diagnostics": diagnostics,
        }


# Global variables
huge_value = 1e32
SNLogger.set_level("DEBUG")
# Set in run_one_object before forking workers for model building.
_shared_image_list = None
_shared_whole_sca_wcs_list = None


def run_one_object(diaobj=None, object_type=None, image_list=None, size=None, band=None, fetch_SED=None, sedlist=None,
                   subtract_background_method=None,
                   make_initial_guess=None, initial_flux_guess=None, weighting=None, method=None,
                   grid_type=None, pixel=None, noise=None,
                   spacing=None, percentiles=None,
                   save_model=False, prebuilt_psf_matrix=None,
                   prebuilt_sn_matrix=None, gaussian_var=None,
                   cutoff=None, error_floor=None, subsize=None,
                   nprocs=None, skip_common_zpting=False, allowed_pixel_flags=None, prepare_only=False,
                   reweightable=False):
    """Fit one object in one band. Returns a campari_lightcurve_model.

    With prepare_only=True (block solver only), stop before the solution and return (fit, finish): a movable
    BlockFit, and a function without arguments that returns the campari_lightcurve_model, to be called after
    fit.adopt(...). This is how campari.decam.position fits the transient's position. finish() must run under the same
    config. reweightable=True also lets the pixel weights change (BlockFit.set_weights), for campari.decam.reject.
    """
    psf_matrix = []
    sn_matrix = []

    percentiles = []

    # "dense" stacks all images into one matrix. "block" eliminates each image's own parameters first (see
    # campari.solver), and is needed when there are too many images for the dense matrix to fit in memory.
    solver = Config.get().value("photometry.campari.solver", default="dense")
    if solver not in ("dense", "block"):
        raise ValueError(f"photometry.campari.solver must be 'dense' or 'block', not {solver!r}.")
    if reweightable and not prepare_only:
        raise ValueError("reweightable needs prepare_only")
    if prepare_only and solver != "block":
        raise ValueError("prepare_only needs photometry.campari.solver: block")

    # Grab the WCS of each whole SCA before we throw away the full images. The cutouts only carry a cutout WCS,
    # but the PSFs must be evaluated at the object's location on the full SCA. get_wcs() only reads the header,
    # so this does not load any pixel data.
    whole_sca_wcs_list = [img.get_wcs() for img in image_list]

    # We switched from using different lettered (R062, Y106) bands to F + number bands (F062, F106) in the code at
    # some point, so this catches those cases.
    band = convert_band_name(band)

    cutout_image_list, image_list, sky_background, original_zpts, common_zpt = construct_images(image_list, diaobj,
                                                                     size, band=band,
                                                                     subtract_background_method=subtract_background_method,
                                                                     nprocs=nprocs,
                                                                     skip_common_zpting=skip_common_zpting)
    del image_list  # Save memory

    len_before = len(cutout_image_list)
    # construct_images preserves input order (with None for skipped images), so filter the WCS list with the
    # same mask to keep it aligned with the cutouts.
    keep = [i for i, a in enumerate(cutout_image_list) if a is not None]
    cutout_image_list = [cutout_image_list[i] for i in keep]
    whole_sca_wcs_list = [whole_sca_wcs_list[i] for i in keep]
    len_after = len(cutout_image_list)
    if len_before != len_after:
        SNLogger.warning(f"Removed {len_before - len_after} images from the cutout list because they were None.")
    if len_after == 0:
        raise ValueError("No images in the given image list or paths matched the requested band")
    sky_background = [a for a in sky_background if a is not None]

    # Non detection images first, then detection images, each sorted by MJD. Done on indices so that the same
    # reordering is applied to the whole SCA WCS list.
    in_window = in_transient_window(diaobj, [a.mjd for a in cutout_image_list])
    detect_idx = [i for i, w in enumerate(in_window) if w]
    nondetect_idx = [i for i, w in enumerate(in_window) if not w]
    detect_idx = [detect_idx[j] for j in np.argsort([cutout_image_list[i].mjd for i in detect_idx])]
    nondetect_idx = [nondetect_idx[j] for j in np.argsort([cutout_image_list[i].mjd for i in nondetect_idx])]
    num_detect_images = len(detect_idx)

    order = nondetect_idx + detect_idx
    cutout_image_list = [cutout_image_list[i] for i in order]
    whole_sca_wcs_list = [whole_sca_wcs_list[i] for i in order]
    sky_background = [sky_background[i] for i in order]

    noise_maps = [im.noise for im in cutout_image_list]

    if Config.get().value("photometry.campari.preplot_cutouts"):
        plot_cutouts(cutout_image_list, diaobj.ra, diaobj.dec, diaobj=diaobj,
                     output_path=pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) /
                     f"cutouts_{diaobj.name}.png")

    sim_galra = None
    sim_galdec = None
    galaxy_images = None

    # Build the background grid
    if not grid_type == "none":
        if object_type == "star":
            SNLogger.warning("For fitting stars, you probably dont want a grid.")
        ra_grid, dec_grid = make_grid(grid_type, cutout_image_list, diaobj.ra, diaobj.dec,
                                      percentiles=percentiles, single_ra=sim_galra,
                                      single_dec=sim_galdec, spacing=spacing,
                                      subsize=subsize)
    else:
        ra_grid = np.array([])
        dec_grid = np.array([])

    # Using the images, hazard an initial guess.
    # The num_total_images - num_detect_images check is to ensure we have
    # pre-detection images. Otherwise, initializing the model guess does not
    # make sense.
    num_total_images = len(cutout_image_list)
    num_nondetect_images = num_total_images - num_detect_images
    if solver == "dense" and make_initial_guess and num_nondetect_images != 0 and grid_type != "none":
        SNLogger.debug("Making initial guess for the model")
        x0test = generate_guess(cutout_image_list[:num_nondetect_images],
                                ra_grid, dec_grid)
        x0_vals_for_sne = np.full(num_total_images, initial_flux_guess)
        x0test = np.concatenate([x0test, x0_vals_for_sne], axis=0)
        SNLogger.debug(f"setting initial guess to {initial_flux_guess}")

    else:
        x0test = None

    banner("Building Model")

    # Pixel scale in arcsec/pixel, used only for the local surface brightness. Defaults to the Roman WFI
    # value; set photometry.campari.pixel_scale for other instruments (e.g. 0.263 for DECam).
    pixel_scale = Config.get().value("photometry.campari.pixel_scale", default=0.11)
    no_transient_cutouts = cutout_image_list[:num_nondetect_images]
    if len(no_transient_cutouts) > 0:
        LSB = calculate_local_surface_brightness(no_transient_cutouts, cutout_pix=2, zp=common_zpt,
                                                 pixel_scale=pixel_scale)
    else:
        # This is used for stars only, essentially. LSB just can't be None.
        LSB = calculate_local_surface_brightness(cutout_image_list, cutout_pix=2, zp=common_zpt,
                                                 pixel_scale=pixel_scale)

    # Build the backgrounds loop
    model_results = []
    kwarg_dict = {"ra": diaobj.ra, "dec": diaobj.dec, "grid_type": grid_type,
                  "ra_grid": ra_grid, "dec_grid": dec_grid, "size": size, "pixel": pixel,
                  "band": band,
                  "sedlist": sedlist,
                  "num_total_images": num_total_images,
                  "num_detect_images": num_detect_images, "prebuilt_psf_matrix": prebuilt_psf_matrix,
                  "prebuilt_sn_matrix": prebuilt_sn_matrix, "subtract_background_method": subtract_background_method}

    if solver == "block":
        if save_model:
            SNLogger.warning("save_model is ignored by the block solver, which never builds the full matrices.")
        if weighting:
            weights = get_weights(cutout_image_list, diaobj.ra, diaobj.dec, gaussian_var=gaussian_var,
                                  cutoff=cutoff, error_floor=error_floor, allowed_pixel_flags=allowed_pixel_flags)
        else:
            weights = [np.ones(size**2)] * num_total_images
        fit = BlockFit(cutout_image_list, whole_sca_wcs_list, weights, num_detect_images, kwarg_dict, nprocs,
                       movable=prepare_only, reweightable=reweightable)
        num_pre, num_post = _count_transient_free(diaobj, [im.mjd for im in cutout_image_list])

        def finish():
            results = fit.results()
            fitted_obj = diaobj
            if fit.offset != (0.0, 0.0):
                fitted_obj = copy.copy(diaobj)
                fitted_obj.ra, fitted_obj.dec = (float(v) for v in fit.moved_position(fit.offset))
            sca_xs, sca_ys = map(list, zip(*[wcs.world_to_pixel(fitted_obj.ra, fitted_obj.dec)
                                             for wcs in whole_sca_wcs_list]))
            return campari_lightcurve_model(
                ra_grid=ra_grid, dec_grid=dec_grid, LSB=LSB, sca_x_locations=sca_xs, sca_y_locations=sca_ys,
                cutout_image_list=cutout_image_list, galaxy_images=np.array(galaxy_images),
                noise_maps=np.array(noise_maps), diaobj=fitted_obj, object_type=object_type,
                sky_background=sky_background, pre_transient_images=num_pre, post_transient_images=num_post,
                original_zpts=original_zpts, common_zpt=common_zpt, **results)

        return (fit, finish) if prepare_only else finish()

    if nprocs > 1:
        SNLogger.debug(f"Using {nprocs} processes for model building")
        global _shared_image_list, _shared_whole_sca_wcs_list
        _shared_image_list = cutout_image_list
        _shared_whole_sca_wcs_list = whole_sca_wcs_list
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(nprocs) as pool:
            for i, image in enumerate(cutout_image_list):
                model_results.append(pool.apply_async(_build_model_for_one_image_worker,
                                                      args=(i, kwarg_dict)))
            pool.close()
            pool.join()

    else:
        print("Total len of cutout_image_list:", len(cutout_image_list))
        for i, image in enumerate(cutout_image_list):
            print("starting image:", i)
            model_results.append(build_model_for_one_image(**{"image": image, "image_index": i,
                                                              "whole_sca_wcs": whole_sca_wcs_list[i], **kwarg_dict}))

    for result in model_results:
        if nprocs > 1:
            bg_model, transient_model = result.get()
        else:
            bg_model, transient_model = result
        psf_matrix.append(bg_model)
        if transient_model is not None:
            sn_matrix.append(transient_model)

    banner("Lin Alg Section")
    if prebuilt_psf_matrix is None:
        psf_matrix = np.vstack(np.array(psf_matrix))
        SNLogger.debug(f"{psf_matrix.shape} psf matrix shape")
    else:
        psf_matrix = prebuilt_psf_matrix
        SNLogger.debug(f"Using prebuilt PSF matrix of shape {psf_matrix.shape}")

    if prebuilt_sn_matrix is not None:
        sn_matrix = prebuilt_sn_matrix
        SNLogger.debug(f"Using prebuilt SN matrix of shape {sn_matrix.shape}")

    # Add in the supernova images to the matrix in the appropriate location
    # so that it matches up with the image it represents.
    # All others should be zero.

    # Get the weights

    if weighting:
        wgt_matrix = get_weights(cutout_image_list, diaobj.ra, diaobj.dec, gaussian_var=gaussian_var,
                                 cutoff=cutoff, error_floor=error_floor,
                                 allowed_pixel_flags=allowed_pixel_flags)
    else:
        wgt_matrix = np.ones(psf_matrix.shape[0])

    galaxy_psfclass = Config.get().value("photometry.campari.psf.galaxy_class")
    sn_psfclass = Config.get().value("photometry.campari.psf.transient_class")
    if save_model:
        psf_matrix_path = pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) \
            / f"psf_matrix_{galaxy_psfclass}_{diaobj.name}_{num_total_images}_images{psf_matrix.shape[1]}_points.npy"
        np.save(psf_matrix_path, psf_matrix)

        sn_matrix_path = pathlib.Path(Config.get().value("photometry.campari_io.debug_dir")) \
            / f"sn_matrix_{sn_psfclass}_{diaobj.name}_{num_total_images}_images.npy"
        np.save(sn_matrix_path, sn_matrix)

        SNLogger.debug(f"Saved PSF matrix to {psf_matrix_path}")
        SNLogger.debug(f"Saved SN matrix to {sn_matrix_path}")

    images, err, sn_matrix, wgt_matrix =\
        prep_data_for_fit(cutout_image_list, sn_matrix, wgt_matrix, diaobj)
    # Combine the background model and the supernova model into one matrix.

    psf_matrix = np.hstack([psf_matrix, sn_matrix])

    # Calculate amount of the PSF cut out by setting a distance cap
    test_sn_matrix = np.copy(sn_matrix)
    test_sn_matrix[np.where(wgt_matrix == 0), :] = 0
    SNLogger.debug(f"SN PSF Norms Pre Distance Cut:{np.sum(sn_matrix, axis=0)}")
    SNLogger.debug("SN PSF Norms Post Distance Cut:"
                   f"{np.sum(test_sn_matrix, axis=0)}")

    # this is where the hstack was before

    banner("Solving Photometry")

    num_pre_transient_images, num_post_transient_images = \
        _count_transient_free(diaobj, [im.mjd for im in cutout_image_list])

    # These if statements can definitely be written more elegantly.
    if not make_initial_guess:
        x0test = np.zeros(psf_matrix.shape[1])

    if subtract_background_method == "fit":
        x0test = np.concatenate([x0test, np.zeros(num_total_images)], axis=0)

    SNLogger.debug(f"shape psf_matrix: {psf_matrix.shape}")
    SNLogger.debug(f"psf matrix size: {sys.getsizeof(psf_matrix) / 1e6:.4f} MB")
    SNLogger.debug(f"shape wgt_matrix: {wgt_matrix.reshape(-1, 1).shape}")
    SNLogger.debug(f"wgt matrix size: {sys.getsizeof(wgt_matrix) / 1e6:.4f} MB")
    SNLogger.debug(f"image shape: {images.shape}")
    SNLogger.debug(f"images size: {sys.getsizeof(images) / 1e6:.4f} MB")

    wgt_matrix = np.sqrt(wgt_matrix)
    lsqr = sp.linalg.lsqr(psf_matrix * wgt_matrix.reshape(-1, 1),
                            images * wgt_matrix, atol=1e-12, x0=x0test,
                            btol=1e-12, iter_lim=300000, conlim=1e10)
    X, istop, itn, r1norm = lsqr[:4]
    SNLogger.debug(f"Stop Condition {istop}, iterations: {itn}," +
                    f"r1norm: {r1norm}")

    flux = X[-num_detect_images:] if num_detect_images > 0 else None

    w2 = wgt_matrix ** 2
    inv_cov = (psf_matrix * w2[:, np.newaxis]).T @ psf_matrix

    try:
        cov = np.linalg.inv(inv_cov)
    except LinAlgError:
        cov = np.linalg.pinv(inv_cov, rtol=None, hermitian=True)

    if num_detect_images > 0:
        SNLogger.debug(f"flux: {np.array2string(flux, separator=', ')}")
    sigma_flux = np.sqrt(np.diag(cov)[-num_detect_images:]) if num_detect_images > 0 else None

    SNLogger.debug(f"sigma flux: {sigma_flux}")

    # Using the values found in the fit, construct the model images.
    pred = X * psf_matrix
    model_images = np.sum(pred, axis=1)

    galaxy_only_model_images = np.sum(X[:-num_detect_images] * psf_matrix[:, :-num_detect_images], axis=1) \
        if num_detect_images > 0 else np.sum(X * psf_matrix, axis=1)

    # Object location on each whole SCA, aligned with cutout_image_list.
    all_sca_xs, all_sca_ys = map(list, zip(*[wcs.world_to_pixel(diaobj.ra, diaobj.dec)
                                             for wcs in whole_sca_wcs_list]))

    lightcurve_model = campari_lightcurve_model(
            flux=flux, sigma_flux=sigma_flux, images=images, model_images=model_images,
            ra_grid=ra_grid, dec_grid=dec_grid, wgt_matrix=wgt_matrix,
            galaxy_only_model_images=galaxy_only_model_images,
            LSB=LSB, best_fit_model_values=X, sca_x_locations=all_sca_xs,
            sca_y_locations=all_sca_ys,
            cutout_image_list=cutout_image_list, galaxy_images=np.array(galaxy_images), noise_maps=np.array(noise_maps),
            diaobj=diaobj, object_type=object_type, sky_background=sky_background,
            pre_transient_images=num_pre_transient_images,
            post_transient_images=num_post_transient_images,
            original_zpts=original_zpts, common_zpt=common_zpt
        )

    return lightcurve_model
