r"""IEEE float64 GPU backend for campari's block-elimination (Schur complement) scene solver.

This module is the CuPy/CUDA counterpart to :mod:`campari.solver`. CuPy is imported lazily
inside functions/methods so importing this module never initializes a CUDA context (safe on
CPU-only hosts and before ``fork()`` in multiprocessing workers).
"""

import numpy as np

from campari.solver import (
    FLAG_NO_DATA,
    FLAG_OK,
    FLAG_UNIDENTIFIABLE,
    FLAG_WEAK,
    LocalParameter,
    SceneAccumulator,
    SceneSolution,
    _ImageBlock,
    _LOCAL_RCOND,
    _SCALE_FLOOR,
    _ShapeBlock,
)

# Lazily constructed CuPy kernels (keyed per device / process after first GPU use).
_APPLY_SQRT_W_KERNEL = None
_SUM_SQ_KERNEL = None


def _get_cupy():
    import cupy as cp
    return cp


def _get_kernels():
    global _APPLY_SQRT_W_KERNEL, _SUM_SQ_KERNEL
    cp = _get_cupy()
    if _APPLY_SQRT_W_KERNEL is None:
        _APPLY_SQRT_W_KERNEL = cp.ElementwiseKernel(
            "T a, float64 sw, bool u",
            "float64 out",
            "out = u ? ((double)a * sw) : 0.0;",
            "campari_apply_sqrt_w",
        )
    if _SUM_SQ_KERNEL is None:
        _SUM_SQ_KERNEL = cp.ReductionKernel(
            "float64 x",
            "float64 y",
            "x * x",
            "a + b",
            "y = a",
            "0.0",
            "campari_sum_sq",
        )
    return _APPLY_SQRT_W_KERNEL, _SUM_SQ_KERNEL


def make_valid_slot_mask_gpu(row_counts, r_max=None):
    """Build a ``(N, R_max)`` boolean GPU mask marking valid (non-padded) pixel slots."""
    cp = _get_cupy()
    counts = np.asarray(row_counts, dtype=np.int64).ravel()
    n_images = counts.size
    if r_max is None:
        r_max = int(counts.max()) if n_images > 0 else 0
    else:
        r_max = int(r_max)
    if n_images == 0 or r_max == 0:
        return cp.zeros((n_images, r_max), dtype=cp.bool_)
    counts_gpu = cp.asarray(counts, dtype=cp.int64)
    return cp.arange(r_max, dtype=cp.int64)[None, :] < counts_gpu[:, None]


def pack_padded_rows_gpu(arrays_list, rows_list, row_counts, dtype=np.float64, r_max=None):
    """Pack ``N`` 1D host arrays into a contiguous ``(N, R_max)`` GPU array (0-padded).

    Parameters
    ----------
    arrays_list : sequence of 1D array-like
        Host arrays (e.g. cutout data or inverse-variance weights) for each image.
    rows_list : sequence of slice or 1D boolean mask
        Kept-row selector for each image.
    row_counts : array-like of int64, length N
        Number of kept rows per image.
    dtype : numpy dtype, default np.float64
        Target dtype for the packed GPU array.
    r_max : int or None
        Optional explicit padded width; defaults to ``max(row_counts)`` (or 0 if empty).
    """
    cp = _get_cupy()
    counts = np.asarray(row_counts, dtype=np.int64).ravel()
    n_images = counts.size
    if len(arrays_list) != n_images or len(rows_list) != n_images:
        raise ValueError(
            f"Inconsistent lengths: arrays_list={len(arrays_list)}, "
            f"rows_list={len(rows_list)}, row_counts={n_images}."
        )
    if r_max is None:
        r_max = int(counts.max()) if n_images > 0 else 0
    else:
        r_max = int(r_max)
    if n_images == 0 or r_max == 0:
        return cp.zeros((n_images, r_max), dtype=dtype)
    packed = np.zeros((n_images, r_max), dtype=dtype)
    for i in range(n_images):
        rc = int(counts[i])
        if rc > 0:
            vals = np.asarray(arrays_list[i], dtype=dtype).ravel()[rows_list[i]]
            if vals.size != rc:
                raise ValueError(f"Image {i}: selected {vals.size} rows, expected row_counts[{i}]={rc}.")
            packed[i, :rc] = vals
    return cp.asarray(packed)


def _batched_local_orthonormalize(Lw, sum_sq_kernel):
    """Compute batched orthonormal basis ``Q`` and back-substitution factor ``T`` for ``Lw``.

    Matches :meth:`campari.solver.SceneAccumulator.add_image` lines 212-229 identically across
    all edge cases (zero-norm columns, collinear columns, ``npix < K``).

    Parameters
    ----------
    Lw : cp.ndarray of shape (C, R_eff, K), float64
        Weighted local design columns with unused/padded rows zeroed out.
    sum_sq_kernel : cp.ReductionKernel
        Fused sum-of-squares reduction kernel.

    Returns
    -------
    Q : cp.ndarray of shape (C, R_eff, m), float64
    T : cp.ndarray of shape (C, K, m), float64
    flag : cp.ndarray of shape (C, K), int64
    """
    cp = _get_cupy()
    C, R_eff, K = Lw.shape

    if K == 0:
        return (
            cp.zeros((C, R_eff, 0), dtype=cp.float64),
            cp.zeros((C, 0, 0), dtype=cp.float64),
            cp.zeros((C, 0), dtype=cp.int64),
        )

    if R_eff == 0:
        return (
            cp.zeros((C, 0, 0), dtype=cp.float64),
            cp.zeros((C, K, 0), dtype=cp.float64),
            cp.full((C, K), FLAG_NO_DATA, dtype=cp.int64),
        )

    norm_sq = sum_sq_kernel(Lw, axis=1)  # (C, K)
    norm = cp.sqrt(norm_sq)

    if K == 1:
        live = norm[:, 0] > 0.0
        inv_n = cp.where(live, 1.0 / cp.where(live, norm[:, 0], 1.0), 0.0)
        Q = Lw * inv_n[:, None, None]
        T = inv_n[:, None, None]
        flag = cp.where(live[:, None], FLAG_OK, FLAG_NO_DATA).astype(cp.int64)
        return Q, T, flag

    if K == 2:
        live0 = norm[:, 0] > 0.0
        live1 = norm[:, 1] > 0.0
        both = live0 & live1
        only0 = live0 & (~live1)
        only1 = (~live0) & live1

        inv_n0 = cp.where(live0, 1.0 / cp.where(live0, norm[:, 0], 1.0), 0.0)
        inv_n1 = cp.where(live1, 1.0 / cp.where(live1, norm[:, 1], 1.0), 0.0)

        u0 = Lw[:, :, 0] * inv_n0[:, None]
        u1 = Lw[:, :, 1] * inv_n1[:, None]

        # 2-pass Modified Gram-Schmidt: u1 = c * u0 + r11 * q1 (cancellation-free even when |c| -> 1).
        c1 = cp.sum(u0 * u1, axis=1)
        v = u1 - c1[:, None] * u0
        c2 = cp.sum(u0 * v, axis=1)
        v = v - c2[:, None] * u0
        c = c1 + c2
        r11 = cp.sqrt(sum_sq_kernel(v, axis=1))
        has_r11 = r11 > 0.0
        q1 = cp.where(has_r11[:, None], v / cp.where(has_r11, r11, 1.0)[:, None], 0.0)

        # Exact analytic SVD of R = [[1, c], [0, r11]] with ||u0|| = ||u1|| = 1:
        # s0 = hypot(1 + |c|, r11) / sqrt(2), s1 = r11 * s0 / (1 + |c|).
        s_sign = cp.where(c >= 0.0, 1.0, -1.0)
        a = 1.0 + cp.abs(c)
        b = r11
        h = cp.hypot(a, b)

        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        s0 = h * inv_sqrt2
        s1 = (b * inv_sqrt2) * (h / a)
        keep1 = both & (s1 > _LOCAL_RCOND * s0)

        alpha0_0 = a / h
        alpha0_1 = (s_sign * b) / h
        alpha1_0 = b / h
        alpha1_1 = (-s_sign * a) / h

        q_svd0 = alpha0_0[:, None] * u0 + alpha0_1[:, None] * q1
        q_svd1 = alpha1_0[:, None] * u0 + alpha1_1[:, None] * q1

        Q = cp.zeros((C, R_eff, 2), dtype=cp.float64)
        Q[:, :, 0] = cp.where(
            both[:, None],
            q_svd0,
            cp.where(only0[:, None], u0, cp.where(only1[:, None], u1, 0.0)),
        )
        Q[:, :, 1] = cp.where(keep1[:, None], q_svd1, 0.0)

        inv_s0 = inv_sqrt2 / s0
        inv_s1 = cp.where(keep1, inv_sqrt2 / cp.where(keep1, s1, 1.0), 0.0)

        T = cp.zeros((C, 2, 2), dtype=cp.float64)
        T[:, 0, 0] = cp.where(both, inv_s0 * inv_n0, cp.where(only0, inv_n0, 0.0))
        T[:, 1, 0] = cp.where(both, s_sign * inv_s0 * inv_n1, cp.where(only1, inv_n1, 0.0))
        T[:, 0, 1] = cp.where(keep1, inv_s1 * inv_n0, 0.0)
        T[:, 1, 1] = cp.where(keep1, -s_sign * inv_s1 * inv_n1, 0.0)

        flag = cp.where(norm > 0.0, FLAG_OK, FLAG_NO_DATA).astype(cp.int64)
        rank1_both = both & (~keep1)
        flag = cp.where(rank1_both[:, None], flag | FLAG_UNIDENTIFIABLE, flag)
        return Q, T, flag

    # General K >= 3 path using batched SVD on unit-normalized live columns.
    live = norm > 0.0
    flag = cp.where(live, FLAG_OK, FLAG_NO_DATA).astype(cp.int64)
    inv_norm = cp.where(live, 1.0 / cp.where(live, norm, 1.0), 0.0)
    L_unit = Lw * inv_norm[:, None, :]

    U, s, Vt = cp.linalg.svd(L_unit, full_matrices=False)
    s0 = s[:, 0:1]
    keep = (s0 > 0.0) & (s > _LOCAL_RCOND * s0)

    Q = cp.where(keep[:, None, :], U, 0.0)
    inv_s = cp.where(keep, 1.0 / cp.where(keep, s, 1.0), 0.0)
    T = Vt.transpose(0, 2, 1) * inv_s[:, None, :] * inv_norm[:, :, None]

    Vt_keep_sq = cp.where(keep[:, :, None], Vt * Vt, 0.0)
    missing = 1.0 - cp.sum(Vt_keep_sq, axis=1)
    unident = live & (missing > 1e-8)
    flag = cp.where(unident, flag | FLAG_UNIDENTIFIABLE, flag)
    return Q, T, flag


class GpuSceneAccumulator:
    """IEEE float64 GPU counterpart to :class:`campari.solver.SceneAccumulator`.

    Accumulates images into the reduced normal equations on GPU using FP64 Tensor-Core GEMMs
    and solves the symmetric eigensystem on GPU via cuSOLVER, returning a standard
    :class:`campari.solver.SceneSolution`.
    """

    def __init__(self, n_grid, regulariser=None, keep_design=False):
        cp = _get_cupy()
        self.n_grid = int(n_grid)
        if regulariser is not None:
            regulariser = np.array(regulariser, dtype=np.float64)
            if regulariser.shape != (self.n_grid, self.n_grid):
                raise ValueError(f"regulariser has shape {regulariser.shape}, expected {(self.n_grid,) * 2}.")
            if not np.allclose(regulariser, regulariser.T, rtol=1e-10, atol=0):
                raise ValueError("regulariser must be symmetric.")
        self.regulariser = regulariser
        self.keep_design = bool(keep_design)
        self._S_gpu = cp.zeros((self.n_grid, self.n_grid), dtype=cp.float64)
        self._r_gpu = cp.zeros(self.n_grid, dtype=cp.float64)
        self._diag_gpu = cp.zeros(self.n_grid, dtype=cp.float64)
        self._dd = 0.0
        self._blocks = []
        self._ids = set()
        self._designs = []
        self._shapes = {}

    @property
    def n_images(self):
        return len(self._blocks)

    def copy(self):
        """Return an independent GPU accumulator with the same images."""
        new = GpuSceneAccumulator.__new__(GpuSceneAccumulator)
        new.n_grid = self.n_grid
        new.regulariser = self.regulariser
        new.keep_design = self.keep_design
        new._S_gpu = self._S_gpu.copy()
        new._r_gpu = self._r_gpu.copy()
        new._diag_gpu = self._diag_gpu.copy()
        new._dd = self._dd
        new._blocks = list(self._blocks)
        new._ids = set(self._ids)
        new._designs = list(self._designs)
        new._shapes = dict(self._shapes)
        return new

    def add_image(self, A, L, d, w, labels=(), image_id=None, shape_derivative=None):
        """Fold one image (NumPy or CuPy arrays) into the GPU normal equations.

        Drop-in replacement for :meth:`campari.solver.SceneAccumulator.add_image`.
        """
        cp = _get_cupy()
        d_gpu = cp.asarray(d, dtype=cp.float64).ravel()
        w_gpu = cp.asarray(w, dtype=cp.float64).ravel()
        A_gpu = cp.asarray(A)
        L_gpu = cp.empty((d_gpu.size, 0), dtype=cp.float64) if L is None else cp.asarray(L, dtype=cp.float64)
        labels = tuple(labels)
        image_id = self.n_images if image_id is None else image_id

        if A_gpu.shape != (d_gpu.size, self.n_grid) or L_gpu.ndim != 2 or L_gpu.shape[0] != d_gpu.size or w_gpu.size != d_gpu.size:
            raise ValueError(
                f"Inconsistent shapes: A {A_gpu.shape}, L {L_gpu.shape}, d {d_gpu.shape}, w {w_gpu.shape}, "
                f"n_grid {self.n_grid}."
            )
        if len(labels) != L_gpu.shape[1] or len(set(labels)) != len(labels):
            raise ValueError(f"Need one distinct label for each of the {L_gpu.shape[1]} local columns, got {labels}.")
        if image_id in self._ids:
            raise ValueError(f"Image {image_id} was already added.")

        K_batch = None
        if shape_derivative is not None:
            K_gpu = cp.asarray(shape_derivative, dtype=cp.float64)
            if K_gpu.ndim != 2 or K_gpu.shape[0] != d_gpu.size or L_gpu.shape[1] == 0:
                raise ValueError(
                    f"shape_derivative has shape {K_gpu.shape}, and L has {L_gpu.shape[1]} columns. "
                    "Need one row per pixel and at least one local column."
                )
            K_batch = K_gpu[None, :, :]

        valid_mask = cp.ones((1, d_gpu.size), dtype=cp.bool_)
        self.add_batch(
            A_gpu[None, :, :],
            L_gpu[None, :, :],
            d_gpu[None, :],
            w_gpu[None, :],
            valid_mask,
            labels=labels,
            image_ids=[image_id],
            shape_derivative_gpu=K_batch,
        )

    def add_batch(
        self,
        A_pad_gpu,
        L_pad_gpu,
        d_pad_gpu,
        w_pad_gpu,
        valid_mask_gpu,
        labels=(),
        *,
        start_id=0,
        image_ids=None,
        shape_derivative_gpu=None,
        flux_widths=None,
        epoch_chunk=128,
    ):
        """Fold a batch of ``B`` images sharing the same ``labels`` into the normal equations.

        Parameters
        ----------
        A_pad_gpu : (B, R_max, G) CuPy array (float32 or float64)
        L_pad_gpu : (B, R_max, K) CuPy array (float64) or None
        d_pad_gpu : (B, R_max) CuPy array (float64)
        w_pad_gpu : (B, R_max) CuPy array (float64)
        valid_mask_gpu : (B, R_max) CuPy array (bool)
        labels : tuple of K distinct str
        start_id : int, default 0
            Starting image_id when ``image_ids`` is None.
        image_ids : sequence of length B, optional
            Explicit unique image identifiers.
        shape_derivative_gpu : (B, R_max, M_shape) CuPy array (float64), optional
        flux_widths : sequence of length B of float, optional
            Per-image Gaussian prior width around 0 on the first local parameter; ``inf`` means no prior.
        epoch_chunk : int, default 256
            Chunk size along the batch axis to bound temporary FP64 VRAM usage.
        """
        cp = _get_cupy()
        apply_sqrt_w, sum_sq_kernel = _get_kernels()

        A_pad_gpu = cp.asarray(A_pad_gpu)
        if A_pad_gpu.ndim != 3 or A_pad_gpu.shape[2] != self.n_grid:
            raise ValueError(f"A_pad_gpu has shape {A_pad_gpu.shape}, expected (B, R_max, {self.n_grid}).")
        B, R_max, G = A_pad_gpu.shape

        if L_pad_gpu is None:
            L_pad_gpu = cp.empty((B, R_max, 0), dtype=cp.float64)
        else:
            L_pad_gpu = cp.asarray(L_pad_gpu, dtype=cp.float64)
        d_pad_gpu = cp.asarray(d_pad_gpu, dtype=cp.float64)
        w_pad_gpu = cp.asarray(w_pad_gpu, dtype=cp.float64)
        valid_mask_gpu = cp.asarray(valid_mask_gpu, dtype=cp.bool_)

        if (
            L_pad_gpu.ndim != 3
            or L_pad_gpu.shape[:2] != (B, R_max)
            or d_pad_gpu.shape != (B, R_max)
            or w_pad_gpu.shape != (B, R_max)
            or valid_mask_gpu.shape != (B, R_max)
        ):
            raise ValueError(
                f"Inconsistent shapes: A {A_pad_gpu.shape}, L {L_pad_gpu.shape}, "
                f"d {d_pad_gpu.shape}, w {w_pad_gpu.shape}, valid_mask {valid_mask_gpu.shape}, "
                f"n_grid {self.n_grid}."
            )

        K = L_pad_gpu.shape[2]
        labels = tuple(labels)
        if len(labels) != K or len(set(labels)) != len(labels):
            raise ValueError(f"Need one distinct label for each of the {K} local columns, got {labels}.")

        if shape_derivative_gpu is not None:
            shape_derivative_gpu = cp.asarray(shape_derivative_gpu, dtype=cp.float64)
            if shape_derivative_gpu.ndim != 3 or shape_derivative_gpu.shape[:2] != (B, R_max) or K == 0:
                raise ValueError(
                    f"shape_derivative_gpu has shape {shape_derivative_gpu.shape}, and L has {K} columns. "
                    "Need (B, R_max, M_shape) and at least one local column."
                )
            M_shape = shape_derivative_gpu.shape[2]
        else:
            M_shape = 0

        if image_ids is None:
            base_id = self.n_images if start_id is None else int(start_id)
            ids = list(range(base_id, base_id + B))
        else:
            ids = list(image_ids)
            if len(ids) != B:
                raise ValueError(f"image_ids has length {len(ids)}, expected {B}.")
        if len(set(ids)) != B:
            raise ValueError("image_ids must be unique within the batch.")
        overlap = self._ids & set(ids)
        if overlap:
            raise ValueError(f"Image {next(iter(overlap))} was already added.")

        widths_host = None
        if flux_widths is not None:
            widths_host = np.asarray(flux_widths, dtype=np.float64).ravel()
            if widths_host.size != B:
                raise ValueError(f"flux_widths has length {widths_host.size}, expected {B}.")
            if np.any(np.isnan(widths_host)):
                raise ValueError("flux_widths must not contain NaN.")
            if K == 0 and np.any(~np.isinf(widths_host)):
                raise ValueError("Finite flux_widths require at least one local column.")

        if B == 0:
            return

        if epoch_chunk <= 0:
            raise ValueError(f"epoch_chunk must be positive, got {epoch_chunk}.")

        # Check negative weights across valid slots before modifying state.
        if bool(cp.any(valid_mask_gpu & (w_pad_gpu < 0.0))):
            raise ValueError("Weights must be non-negative.")

        # Accumulate into temporary buffers for strong exception safety if any chunk has non-finite values.
        dS_gpu = cp.zeros((G, G), dtype=cp.float64)
        dr_gpu = cp.zeros(G, dtype=cp.float64)
        ddiag_gpu = cp.zeros(G, dtype=cp.float64)
        ddd = 0.0
        new_blocks = []
        new_shapes = {}
        new_designs = []
        base_pos = self.n_images

        for s in range(0, B, epoch_chunk):
            e = min(s + epoch_chunk, B)
            C = e - s

            A_c = A_pad_gpu[s:e]
            L_c = L_pad_gpu[s:e]
            d_c = d_pad_gpu[s:e]
            w_c = w_pad_gpu[s:e]
            v_c = valid_mask_gpu[s:e]

            use_real = v_c & cp.isfinite(d_c) & cp.isfinite(w_c) & (w_c > 0.0)
            sqrt_w_real = cp.where(use_real, cp.sqrt(cp.where(use_real, w_c, 0.0)), 0.0)

            has_prior_chunk = False
            if widths_host is not None:
                w_prior_c = widths_host[s:e]
                prior_mask_host = ~np.isinf(w_prior_c)
                has_prior_chunk = bool(np.any(prior_mask_host))

            R_eff = R_max + 1 if has_prior_chunk else R_max

            if has_prior_chunk:
                prior_mask_gpu = cp.asarray(prior_mask_host, dtype=cp.bool_)
                prior_inv_w = np.where(prior_mask_host, 1.0 / np.maximum(w_prior_c, 1e-6), 0.0)
                prior_inv_w_gpu = cp.asarray(prior_inv_w, dtype=cp.float64)
                use_eff = cp.zeros((C, R_eff), dtype=cp.bool_)
                if R_max > 0:
                    use_eff[:, :R_max] = use_real
                use_eff[:, R_max] = prior_mask_gpu
            else:
                use_eff = use_real

            # Build weighted Aw, Lw, dw without NaN * 0 contamination on unused slots.
            Aw = cp.zeros((C, R_eff, G), dtype=cp.float64)
            Lw = cp.zeros((C, R_eff, K), dtype=cp.float64)
            dw = cp.zeros((C, R_eff), dtype=cp.float64)

            if R_max > 0:
                if G > 0:
                    apply_sqrt_w(A_c, sqrt_w_real[:, :, None], use_real[:, :, None], Aw[:, :R_max, :])
                if K > 0:
                    apply_sqrt_w(L_c, sqrt_w_real[:, :, None], use_real[:, :, None], Lw[:, :R_max, :])
                apply_sqrt_w(d_c, sqrt_w_real, use_real, dw[:, :R_max])

            if has_prior_chunk:
                Lw[:, R_max, 0] = prior_inv_w_gpu

            # Diagonal of A^T W A before projecting out Q, plus finiteness validation.
            if G > 0 and R_eff > 0:
                diag_per_img = sum_sq_kernel(Aw, axis=1)  # (C, G)
                ok_A = bool(cp.all(cp.isfinite(diag_per_img)))
            else:
                diag_per_img = cp.zeros((C, G), dtype=cp.float64)
                ok_A = True

            ok_L = bool(cp.all(cp.isfinite(Lw))) if (K > 0 and R_eff > 0) else True
            ok_d = bool(cp.all(cp.isfinite(dw))) if R_eff > 0 else True
            if not (ok_A and ok_L and ok_d):
                raise ValueError(
                    f"Non-finite model values or overflow in the used pixels of image batch starting at {ids[s]}."
                )

            if self.keep_design:
                Aw_cpu_d = cp.asnumpy(Aw)
                Lw_cpu_d = cp.asnumpy(Lw)
                dw_cpu_d = cp.asnumpy(dw)
                use_cpu_d = cp.asnumpy(use_eff)
                for b_idx in range(C):
                    u_b = use_cpu_d[b_idx]
                    new_designs.append((Aw_cpu_d[b_idx, u_b].copy(), Lw_cpu_d[b_idx, u_b].copy(), dw_cpu_d[b_idx, u_b].copy()))

            # Orthonormalize local columns and project Q out of Aw and dw.
            Q, T, flag_gpu = _batched_local_orthonormalize(Lw, sum_sq_kernel)
            m = Q.shape[2]

            if m > 0 and R_eff > 0:
                Qt = Q.transpose(0, 2, 1)  # (C, m, R_eff)
                if G > 0:
                    QtA = cp.matmul(Qt, Aw)        # (C, m, G)
                    Aw -= cp.matmul(Q, QtA)
                    P_gpu = cp.matmul(T, QtA)      # (C, K, G)
                else:
                    P_gpu = cp.zeros((C, K, 0), dtype=cp.float64)
                Qtd = cp.matmul(Qt, dw[:, :, None])[..., 0]  # (C, m)
                dw = dw - cp.matmul(Q, Qtd[:, :, None])[..., 0]
                t_gpu = cp.matmul(T, Qtd[:, :, None])[..., 0]  # (C, K)
                hinv_gpu = cp.matmul(T, T.transpose(0, 2, 1))  # (C, K, K)
            else:
                P_gpu = cp.zeros((C, K, G), dtype=cp.float64)
                t_gpu = cp.zeros((C, K), dtype=cp.float64)
                hinv_gpu = cp.zeros((C, K, K), dtype=cp.float64)

            if shape_derivative_gpu is not None:
                K_c = shape_derivative_gpu[s:e]
                Kw = cp.zeros((C, R_eff, M_shape), dtype=cp.float64)
                if R_max > 0 and M_shape > 0:
                    apply_sqrt_w(K_c, sqrt_w_real[:, :, None], use_real[:, :, None], Kw[:, :R_max, :])
                if R_eff > 0 and M_shape > 0 and not bool(cp.all(cp.isfinite(Kw))):
                    raise ValueError(
                        f"Non-finite shape_derivative values in the used pixels of image batch starting at {ids[s]}."
                    )
                if m > 0 and R_eff > 0 and M_shape > 0:
                    QtK = cp.matmul(Q.transpose(0, 2, 1), Kw)  # (C, m, M_shape)
                    Kw -= cp.matmul(Q, QtK)
                    tK_gpu = cp.matmul(T[:, 0:1, :], QtK)[:, 0, :]  # (C, M_shape)
                else:
                    tK_gpu = cp.zeros((C, M_shape), dtype=cp.float64)

                if R_eff > 0 and M_shape > 0:
                    AtK_gpu = cp.matmul(Aw.transpose(0, 2, 1), Kw) if G > 0 else cp.zeros((C, 0, M_shape), dtype=cp.float64)
                    KtK_gpu = cp.matmul(Kw.transpose(0, 2, 1), Kw)
                    Ktd_gpu = cp.matmul(Kw.transpose(0, 2, 1), dw[:, :, None])[..., 0]
                else:
                    AtK_gpu = cp.zeros((C, G, M_shape), dtype=cp.float64)
                    KtK_gpu = cp.zeros((C, M_shape, M_shape), dtype=cp.float64)
                    Ktd_gpu = cp.zeros((C, M_shape), dtype=cp.float64)

                AtK_host = cp.asnumpy(AtK_gpu)
                KtK_host = cp.asnumpy(KtK_gpu)
                Ktd_host = cp.asnumpy(Ktd_gpu)
                tK_host = cp.asnumpy(tK_gpu)
                for b_idx in range(C):
                    new_shapes[base_pos + s + b_idx] = _ShapeBlock(
                        AtK_host[b_idx], KtK_host[b_idx], Ktd_host[b_idx], tK_host[b_idx]
                    )

            # Accumulate reduced normal equations via one FP64 GEMM per chunk.
            n_rows_chunk = C * R_eff
            if G > 0 and n_rows_chunk > 0:
                Aw_2d = Aw.reshape(n_rows_chunk, G)
                dw_1d = dw.reshape(n_rows_chunk)
                dS_gpu += Aw_2d.T @ Aw_2d
                dr_gpu += Aw_2d.T @ dw_1d
                ddiag_gpu += cp.sum(diag_per_img, axis=0)
            if n_rows_chunk > 0:
                dw_1d = dw.reshape(n_rows_chunk)
                ddd += float(cp.dot(dw_1d, dw_1d))

            # Single batched D2H transfer per chunk for compact per-image blocks.
            npix_host = cp.asnumpy(cp.sum(use_eff, axis=1, dtype=cp.int64))
            P_host = cp.asnumpy(P_gpu)
            t_host = cp.asnumpy(t_gpu)
            hinv_host = cp.asnumpy(hinv_gpu)
            flag_host = cp.asnumpy(flag_gpu)
            for b_idx in range(C):
                new_blocks.append(
                    _ImageBlock(
                        ids[s + b_idx],
                        labels,
                        P_host[b_idx],
                        t_host[b_idx],
                        hinv_host[b_idx],
                        flag_host[b_idx],
                        int(npix_host[b_idx]),
                    )
                )

        # Commit accumulated batch state atomically.
        self._S_gpu += dS_gpu
        self._r_gpu += dr_gpu
        self._diag_gpu += ddiag_gpu
        self._dd += ddd
        self._blocks.extend(new_blocks)
        self._ids.update(ids)
        self._shapes.update(new_shapes)
        if self.keep_design:
            self._designs.extend(new_designs)

    def __iadd__(self, other):
        """Merge another GpuSceneAccumulator (or CPU SceneAccumulator) into this one."""
        cp = _get_cupy()
        if not isinstance(other, (GpuSceneAccumulator, SceneAccumulator)):
            return NotImplemented
        if other.n_grid != self.n_grid or other.keep_design != self.keep_design:
            raise ValueError("Can only merge accumulators with the same n_grid and keep_design.")
        same_reg = (self.regulariser is None) == (other.regulariser is None)
        if not same_reg or (
            self.regulariser is not None and not np.array_equal(self.regulariser, other.regulariser)
        ):
            raise ValueError("Can only merge accumulators with the same regulariser.")
        if self._ids & other._ids:
            raise ValueError("Both accumulators contain the same image_id. Pass a unique image_id to add_image.")

        self._shapes.update({self.n_images + i: shape for i, shape in other._shapes.items()})
        if isinstance(other, GpuSceneAccumulator):
            self._S_gpu += other._S_gpu
            self._r_gpu += other._r_gpu
            self._diag_gpu += other._diag_gpu
        else:
            S_other = np.triu(other._S)
            S_other = S_other + np.triu(S_other, 1).T
            self._S_gpu += cp.asarray(S_other, dtype=cp.float64)
            self._r_gpu += cp.asarray(other._r, dtype=cp.float64)
            self._diag_gpu += cp.asarray(other._diag, dtype=cp.float64)
        self._dd += other._dd
        self._blocks += other._blocks
        self._ids |= other._ids
        self._designs += other._designs
        return self

    def solve(self, rcond=None, cov_label="sn", weak_inflation=1e4):
        """Solve for the scene and all local parameters on GPU, returning a :class:`SceneSolution`."""
        cp = _get_cupy()
        G = self.n_grid
        eps = np.finfo(np.float64).eps
        rcond = max(1e-12, 10 * G * eps) if rcond is None else rcond

        diag_gpu = self._diag_gpu.copy()
        S_data_gpu = 0.5 * (self._S_gpu + self._S_gpu.T)
        S_gpu = S_data_gpu
        reg_gpu = None
        if self.regulariser is not None:
            reg_gpu = cp.asarray(self.regulariser, dtype=cp.float64)
            S_gpu = S_data_gpu + reg_gpu
            diag_gpu = diag_gpu + cp.diag(reg_gpu)
        max_diag = float(diag_gpu.max()) if G > 0 else 0.0

        if max_diag > 0.0:
            inv_scale_gpu = 1.0 / cp.sqrt(cp.maximum(diag_gpu, _SCALE_FLOOR * max_diag))
            S_scaled_gpu = S_gpu * inv_scale_gpu[:, None] * inv_scale_gpu[None, :]
            S_scaled_gpu = 0.5 * (S_scaled_gpu + S_scaled_gpu.T)
            if not bool(cp.all(cp.isfinite(S_scaled_gpu))):
                raise ValueError("Array must not contain infs or NaNs.")
            lam_gpu, U_gpu = cp.linalg.eigh(S_scaled_gpu)
            keep_gpu = lam_gpu > rcond * lam_gpu[-1]
            U_gpu = U_gpu * inv_scale_gpu[:, None]
        else:
            lam_gpu = cp.zeros(G, dtype=cp.float64)
            U_gpu = cp.eye(G, dtype=cp.float64)
            keep_gpu = cp.zeros(G, dtype=cp.bool_)

        lam_max = float(lam_gpu[-1]) if G > 0 else 0.0
        keep_cpu = cp.asnumpy(keep_gpu)
        n_keep = int(keep_cpu.sum())
        n_dropped = G - n_keep

        if n_keep > 0:
            kept_gpu = U_gpu[:, keep_gpu] / cp.sqrt(lam_gpu[keep_gpu])
            grid_gpu = kept_gpu @ (kept_gpu.T @ self._r_gpu)
        else:
            kept_gpu = cp.zeros((G, 0), dtype=cp.float64)
            grid_gpu = cp.zeros(G, dtype=cp.float64)

        if n_dropped > 0:
            null_gpu = U_gpu[:, ~keep_gpu]
            if max_diag > 0.0:
                null_lam_gpu = cp.maximum(cp.abs(lam_gpu[~keep_gpu]), max(G, 10) * eps * lam_max)
            else:
                null_lam_gpu = cp.ones(n_dropped, dtype=cp.float64)
            inv_sqrt_null_lam_gpu = 1.0 / cp.sqrt(null_lam_gpu)
        else:
            null_gpu = cp.zeros((G, 0), dtype=cp.float64)
            inv_sqrt_null_lam_gpu = cp.zeros(0, dtype=cp.float64)

        grid = cp.asnumpy(grid_gpu)
        kept = cp.asnumpy(kept_gpu)
        null = cp.asnumpy(null_gpu)

        all_labels = []
        for block in self._blocks:
            all_labels += [lab for lab in block.labels if lab not in all_labels]

        params = {}
        cov = None
        null_coupling_rank = {}
        sigma_dropped = {}
        theta = [block.t - block.P @ grid for block in self._blocks]

        for label in all_labels:
            where = [(i, b.labels.index(label)) for i, b in enumerate(self._blocks) if label in b.labels]
            n_where = len(where)
            P_host = np.array([self._blocks[i].P[j] for i, j in where], dtype=np.float64).reshape(n_where, G)
            hinv_host = np.array([self._blocks[i].hinv[j, j] for i, j in where], dtype=np.float64)
            flag_host = np.array([self._blocks[i].flag[j] for i, j in where], dtype=np.int64)
            value_host = np.array([theta[i][j] for i, j in where], dtype=np.float64)

            P_gpu = cp.asarray(P_host, dtype=cp.float64)
            hinv_gpu = cp.asarray(hinv_host, dtype=cp.float64)

            if n_keep > 0 and G > 0:
                X_gpu = P_gpu @ kept_gpu
                var_kept_gpu = hinv_gpu + cp.sum(X_gpu * X_gpu, axis=1)
            else:
                X_gpu = cp.zeros((n_where, 0), dtype=cp.float64)
                var_kept_gpu = hinv_gpu.copy()

            if n_dropped > 0 and G > 0:
                Y_gpu = (P_gpu @ null_gpu) * inv_sqrt_null_lam_gpu[None, :]
                var_null_gpu = cp.sum(Y_gpu * Y_gpu, axis=1)
            else:
                Y_gpu = cp.zeros((n_where, 0), dtype=cp.float64)
                var_null_gpu = cp.zeros(n_where, dtype=cp.float64)

            var_kept = cp.asnumpy(var_kept_gpu)
            var_null = cp.asnumpy(var_null_gpu)

            flag = np.where((var_null > var_kept) & (flag_host == FLAG_OK), FLAG_UNIDENTIFIABLE, flag_host)
            var = var_kept + var_null
            flag = np.where((flag == FLAG_OK) & (var > weak_inflation * hinv_host), FLAG_WEAK, flag)
            bad = (flag & (FLAG_UNIDENTIFIABLE | FLAG_NO_DATA)) != 0
            var[bad] = np.inf
            params[label] = LocalParameter(np.array([i for i, _ in where]), value_host, np.sqrt(var), flag)
            sigma_dropped[label] = np.sqrt(var_null)

            coupled_mask = var_null > var_kept
            if np.any(coupled_mask) and n_dropped > 0:
                coupled = cp.asnumpy(Y_gpu[cp.asarray(coupled_mask)])
                null_coupling_rank[label] = int(np.linalg.matrix_rank(coupled)) if coupled.size > 0 else 0
            else:
                null_coupling_rank[label] = 0

            if label == cov_label:
                if n_keep > 0 and G > 0:
                    cov_gpu = X_gpu @ X_gpu.T
                else:
                    cov_gpu = cp.zeros((n_where, n_where), dtype=cp.float64)
                if n_dropped > 0 and G > 0:
                    cov_gpu = cov_gpu + Y_gpu @ Y_gpu.T
                cov = cp.asnumpy(cov_gpu)
                cov[bad, :] = 0.0
                cov[:, bad] = 0.0
                cov[np.diag_indices_from(cov)] = var

        if cov is None:
            cov = np.zeros((0, 0), dtype=np.float64)

        diagnostics = {
            "n_grid": G,
            "rank": n_keep,
            "n_dropped": int(n_dropped),
            "n_grid_unseen": int(cp.sum(diag_gpu == 0.0)),
            "null_coupling_rank": null_coupling_rank,
            "sigma_dropped": sigma_dropped,
            "rcond": float(rcond),
            "condition_number": float(lam_max / float(lam_gpu[keep_gpu].min())) if n_keep > 0 else np.nan,
            "regularised": self.regulariser is not None,
            "null_space_handling": (
                "none needed"
                if n_keep == G
                else "dropped directions set to zero (minimum norm in scaled grid parameters)"
            ),
            "n_flagged": {label: int(np.sum(p.flag != FLAG_OK)) for label, p in params.items()},
        }

        if G > 0:
            chi2_total = float(
                self._dd
                - 2.0 * float(cp.dot(grid_gpu, self._r_gpu))
                + float(cp.dot(grid_gpu, S_data_gpu @ grid_gpu))
            )
            penalty = 0.0 if reg_gpu is None else float(cp.dot(grid_gpu, reg_gpu @ grid_gpu))
        else:
            chi2_total = float(self._dd)
            penalty = 0.0

        solution = SceneSolution(
            grid=grid,
            theta=theta,
            params=params,
            cov=cov,
            cov_label=cov_label,
            null_basis=null,
            grid_cov_factor=kept,
            diagnostics=diagnostics,
            image_ids=[b.image_id for b in self._blocks],
            labels=[b.labels for b in self._blocks],
            npix=np.array([b.npix for b in self._blocks], dtype=int),
            chi2_total=chi2_total,
        )
        solution.penalty = penalty
        solution._shapes = dict(self._shapes)
        solution._first_P = {i: self._blocks[i].P[0] for i in self._shapes}
        for i, (Aw_i, Lw_i, dw_i) in enumerate(self._designs):
            solution.chi2_per_image[i] = np.sum((dw_i - Aw_i @ grid - Lw_i @ theta[i]) ** 2)
        return solution


def batch_times_grid_gpu(A_pad_gpu, rows_list, row_counts, full_npix, vector):
    """Batched GPU counterpart to ``BlockFit._times_grid``.

    Multiplies ``A_pad_gpu`` by ``vector.astype(A_pad_gpu.dtype)`` on GPU and unpacks each
    image's kept rows into a host ``float64`` array of shape ``(N, full_npix)`` or
    ``(N, full_npix, m)``.
    """
    cp = _get_cupy()
    A_pad_gpu = cp.asarray(A_pad_gpu)
    N, R_max, G = A_pad_gpu.shape
    vec_gpu = cp.asarray(vector, dtype=A_pad_gpu.dtype)
    if vec_gpu.ndim not in (1, 2) or vec_gpu.shape[0] != G:
        raise ValueError(f"vector has shape {vec_gpu.shape}, expected ({G},) or ({G}, m).")
    counts = np.asarray(row_counts, dtype=np.int64).ravel()
    if counts.size != N or len(rows_list) != N:
        raise ValueError(
            f"Inconsistent lengths: N={N}, rows_list={len(rows_list)}, row_counts={counts.size}."
        )

    out = np.zeros((N, int(full_npix), *vec_gpu.shape[1:]), dtype=np.float64)
    if N == 0 or R_max == 0 or G == 0:
        return out

    for s in range(0, N, 128):
        e = min(s + 128, N)
        prod_host = cp.asnumpy(cp.tensordot(A_pad_gpu[s:e], vec_gpu, axes=([2], [0]))).astype(np.float64, copy=False)
        for i in range(s, e):
            rc = int(counts[i])
            if rc > 0:
                out[i, rows_list[i]] = prod_host[i - s, :rc]
    return out


def batch_evaluate_models_gpu(
    A_pad_gpu,
    rows_list,
    row_counts,
    full_npix,
    d_pad_gpu,
    w_pad_gpu,
    valid_mask_gpu,
    transients_det_gpu,
    fit_sky,
    num_dark,
    solution,
    *,
    epoch_chunk=128,
):
    """Evaluate full and galaxy-only models and update ``solution.chi2_per_image`` in one GPU pass.

    Matches ``BlockFit.results()`` lines 395-410 and :meth:`SceneSolution.evaluate_image`.

    Returns
    -------
    model_images : (N * full_npix,) np.ndarray (float64)
    galaxy_only_model_images : (N * full_npix,) np.ndarray (float64)
    """
    cp = _get_cupy()
    A_pad_gpu = cp.asarray(A_pad_gpu)
    d_pad_gpu = cp.asarray(d_pad_gpu, dtype=cp.float64)
    w_pad_gpu = cp.asarray(w_pad_gpu, dtype=cp.float64)
    valid_mask_gpu = cp.asarray(valid_mask_gpu, dtype=cp.bool_)

    N, R_max, G = A_pad_gpu.shape
    full_npix = int(full_npix)
    num_dark = int(num_dark)
    counts = np.asarray(row_counts, dtype=np.int64).ravel()
    if counts.size != N or len(rows_list) != N:
        raise ValueError(
            f"Inconsistent lengths: N={N}, rows_list={len(rows_list)}, row_counts={counts.size}."
        )
    if N == 0:
        solution.chi2_per_image[:] = np.zeros(0, dtype=np.float64)
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    if bool(cp.any(valid_mask_gpu & (w_pad_gpu < 0.0))):
        raise ValueError("Weights must be non-negative.")

    grid_gpu = cp.asarray(solution.grid, dtype=cp.float64)
    static_pad_gpu = cp.zeros((N, R_max), dtype=cp.float64)
    if G > 0 and R_max > 0:
        for s in range(0, N, epoch_chunk):
            e = min(s + epoch_chunk, N)
            static_pad_gpu[s:e] = cp.tensordot(A_pad_gpu[s:e].astype(cp.float64), grid_gpu, axes=([2], [0]))

    if fit_sky:
        sky_vals = np.array(
            [
                solution.theta[i][solution.labels[i].index("sky")] if "sky" in solution.labels[i] else 0.0
                for i in range(N)
            ],
            dtype=np.float64,
        )
        galaxy_pad_gpu = static_pad_gpu + cp.asarray(sky_vals, dtype=cp.float64)[:, None]
    else:
        galaxy_pad_gpu = static_pad_gpu

    model_pad_gpu = galaxy_pad_gpu.copy()
    num_det = N - num_dark
    if num_det > 0 and transients_det_gpu is not None and R_max > 0:
        trans_gpu = cp.asarray(transients_det_gpu, dtype=cp.float64)
        if trans_gpu.ndim == 3 and trans_gpu.shape[2] == 1:
            trans_gpu = trans_gpu[:, :, 0]
        if trans_gpu.shape != (num_det, R_max):
            raise ValueError(
                f"transients_det_gpu has shape {trans_gpu.shape}, expected {(num_det, R_max)}."
            )
        sn_vals = np.array(
            [
                solution.theta[i][solution.labels[i].index("sn")] if "sn" in solution.labels[i] else 0.0
                for i in range(num_dark, N)
            ],
            dtype=np.float64,
        )
        model_pad_gpu[num_dark:] += trans_gpu * cp.asarray(sn_vals, dtype=cp.float64)[:, None]

    # Per-image chi2 over valid, positive-weight, finite pixels.
    use = valid_mask_gpu & cp.isfinite(d_pad_gpu) & cp.isfinite(w_pad_gpu) & (w_pad_gpu > 0.0)
    resid = cp.where(use, d_pad_gpu - model_pad_gpu, 0.0)
    w_use = cp.where(use, w_pad_gpu, 0.0)
    chi2_gpu = cp.sum(w_use * resid * resid, axis=1)
    solution.chi2_per_image[:] = cp.asnumpy(chi2_gpu)

    model_host_pad = cp.asnumpy(model_pad_gpu)
    galaxy_host_pad = cp.asnumpy(galaxy_pad_gpu)
    model_2d = np.zeros((N, full_npix), dtype=np.float64)
    galaxy_2d = np.zeros((N, full_npix), dtype=np.float64)
    for i in range(N):
        rc = int(counts[i])
        if rc > 0:
            model_2d[i, rows_list[i]] = model_host_pad[i, :rc]
            galaxy_2d[i, rows_list[i]] = galaxy_host_pad[i, :rc]

    return model_2d.ravel(), galaxy_2d.ravel()
