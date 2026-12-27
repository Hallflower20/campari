"""IEEE float64 GPU Lanczos-3 PSF renderer for DECam scene-modelling photometry.

Renders per-epoch oversampled PSFEx grids (`campari.decam.psf.PSFHandle`) directly on a CUDA GPU via CuPy,
producing exact IEEE float64 parity with `campari.decam.psf.PSFExGridPSF.get_stamps` (which delegates to
`decam_cosmology.calibration.psf.psf_stamps_batch`).

Fork safety: this module never imports `cupy` or initializes the CUDA runtime at import time. Callers on CPU-only
nodes or pre-`fork()` worker-pool parents may safely import this module and call `has_cupy_package()` or
`can_use_gpu_psf()`.
"""

from collections import defaultdict
import importlib.util
import numbers

import numpy as np
from decam_cosmology.calibration.psf import LANCZOS_A, parse_stamp_mode

_ALLOWED_PSF_KWARGS = frozenset({"stamp_size", "stamp_mode", "sed"})

# Maximum rendered stamp side s_dim handled by the shared-memory fused 6-tap CUDA kernel.
# Dynamic shared memory needed is 120 * s_dim + 64 bytes (~36 KB at s_dim = 300, well below 48 KB).
# Larger s_dim transparently falls back to the batched CuPy dense matmul implementation.
_MAX_SMEM_SDIM = 300
_BLOCK_SIZE = 256
_MAX_STAMPS_PER_CHUNK = 250_000

_KERNEL_CACHE = {}

_CUDA_SOURCE = r"""
__device__ __forceinline__ double sinc_exact(double x) {
    if (x == 0.0) {
        return 1.0;
    }
    const double y = 3.1415926535897932384626433832795028841971693993751 * x;
    return sin(y) / y;
}

__device__ __forceinline__ double lanczos3_val(double t) {
    if (fabs(t) < 3.0) {
        return sinc_exact(t) * sinc_exact(t / 3.0);
    }
    return 0.0;
}

__device__ __forceinline__ double eval_stamp_pixel(
    const double* __restrict__ grid,
    int m_grid,
    int sy,
    int sx,
    const double* __restrict__ dx_sh,
    const double* __restrict__ dy_sh,
    const double* __restrict__ wx_sh,
    const double* __restrict__ wy_sh,
    const int* __restrict__ mx0_sh,
    const int* __restrict__ my0_sh,
    double r_cut,
    int is_clip
) {
    if (!is_clip) {
        const double dx_v = dx_sh[sx];
        const double dy_v = dy_sh[sy];
        if (fabs(dx_v) > r_cut || fabs(dy_v) > r_cut) {
            return 0.0;
        }
        if (hypot(dx_v, dy_v) > r_cut) {
            return 0.0;
        }
    }
    const int my0 = my0_sh[sy];
    const int mx0 = mx0_sh[sx];
    const double* wy_ptr = wy_sh + sy * 6;
    const double* wx_ptr = wx_sh + sx * 6;
    double acc = 0.0;
    #pragma unroll
    for (int ky = 0; ky < 6; ++ky) {
        const int my = my0 + ky;
        if (my >= 0 && my < m_grid) {
            const double wy_v = wy_ptr[ky];
            if (wy_v != 0.0) {
                const double* row_ptr = grid + my * m_grid;
                double row_acc = 0.0;
                #pragma unroll
                for (int kx = 0; kx < 6; ++kx) {
                    const int mx = mx0 + kx;
                    if (mx >= 0 && mx < m_grid) {
                        row_acc += wx_ptr[kx] * row_ptr[mx];
                    }
                }
                acc += wy_v * row_acc;
            }
        }
    }
    if (is_clip) {
        return acc > 0.0 ? acc : 0.0;
    }
    return acc;
}

template <typename OutT>
__device__ __forceinline__ void render_scene_impl(
    const double* __restrict__ grids,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const long long* __restrict__ x0_cut,
    const long long* __restrict__ y0_cut,
    const double* __restrict__ r_cut,
    const int* __restrict__ epoch_ids,
    const int* __restrict__ row_counts,
    const int* __restrict__ row_offsets,
    const int* __restrict__ row_indices,
    OutT* __restrict__ out_pad,
    unsigned char* __restrict__ valid_out,
    int G,
    int m_grid,
    int half,
    int s_dim,
    int stamp_size,
    long long R_max,
    double inv_samp,
    int is_clip
) {
    extern __shared__ unsigned char smem_raw[];
    double* dx_sh = reinterpret_cast<double*>(smem_raw);
    double* dy_sh = dx_sh + s_dim;
    double* wx_sh = dy_sh + s_dim;
    double* wy_sh = wx_sh + 6 * s_dim;
    double* red_sh = wy_sh + 6 * s_dim;
    int* mx0_sh = reinterpret_cast<int*>(red_sh + 8);
    int* my0_sh = mx0_sh + s_dim;

    const long long stamp_idx = (long long)blockIdx.x;
    const int c = (int)(stamp_idx / (long long)G);
    const int g = (int)(stamp_idx - (long long)c * (long long)G);
    const int tid = (int)threadIdx.x;

    const double x_in = xs[stamp_idx];
    const double y_in = ys[stamp_idx];
    // Match PSFExGridPSF.get_stamps passing (xs + 1.0) into _psf_stamps_batch_xp which subtracts 1.0.
    const double x0 = __dsub_rn(__dadd_rn(x_in, 1.0), 1.0);
    const double y0 = __dsub_rn(__dadd_rn(y_in, 1.0), 1.0);
    if (!isfinite(x0) || !isfinite(y0)) {
        if (tid == 0) {
            valid_out[stamp_idx] = 0;
        }
        return;
    }

    const long long ix0 = (long long)floor(x0) - (long long)half;
    const long long iy0 = (long long)floor(y0) - (long long)half;
    const double center_off = (double)(m_grid / 2);

    for (int s = tid; s < s_dim; s += blockDim.x) {
        const double dx_s = (double)(ix0 + (long long)s) - x0;
        dx_sh[s] = dx_s;
        const double ux = center_off + dx_s * inv_samp;
        const int mx0 = (int)floor(ux) - 2;
        mx0_sh[s] = mx0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            wx_sh[s * 6 + k] = lanczos3_val(ux - (double)(mx0 + k));
        }

        const double dy_s = (double)(iy0 + (long long)s) - y0;
        dy_sh[s] = dy_s;
        const double uy = center_off + dy_s * inv_samp;
        const int my0 = (int)floor(uy) - 2;
        my0_sh[s] = my0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            wy_sh[s * 6 + k] = lanczos3_val(uy - (double)(my0 + k));
        }
    }
    __syncthreads();

    const double* grid = grids + (long long)c * (long long)m_grid * (long long)m_grid;
    const double r_cut_c = is_clip ? 0.0 : r_cut[c];

    double local_sum = 0.0;
    const int total_pix = s_dim * s_dim;
    for (int idx = tid; idx < total_pix; idx += blockDim.x) {
        const int sy = idx / s_dim;
        const int sx = idx - sy * s_dim;
        local_sum += eval_stamp_pixel(
            grid, m_grid, sy, sx, dx_sh, dy_sh, wx_sh, wy_sh, mx0_sh, my0_sh, r_cut_c, is_clip
        );
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(mask, local_sum, offset);
    }
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) {
        red_sh[warp_id] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += red_sh[w];
        }
        red_sh[0] = tot;
        valid_out[stamp_idx] = (unsigned char)((isfinite(tot) && (tot > 0.0)) ? 1 : 0);
    }
    __syncthreads();

    const double total = red_sh[0];
    if (!(isfinite(total) && (total > 0.0))) {
        return;
    }

    const long long off_x = ix0 - (x0_cut[c] - (long long)(stamp_size / 2));
    const long long off_y = iy0 - (y0_cut[c] - (long long)(stamp_size / 2));
    const int n_rows = row_counts[c];
    const int r_off = row_offsets[c];
    const long long base_out = (long long)epoch_ids[c] * R_max * (long long)G + (long long)g;
    const long long stride_r = (long long)G;

    for (int r = tid; r < n_rows; r += blockDim.x) {
        const int p = (r_off < 0) ? r : row_indices[r_off + r];
        const int py_cut = p / stamp_size;
        const int px_cut = p - py_cut * stamp_size;
        const long long sy = (long long)py_cut - off_y;
        const long long sx = (long long)px_cut - off_x;
        if (sx >= 0 && sx < s_dim && sy >= 0 && sy < s_dim) {
            const double val = eval_stamp_pixel(
                grid, m_grid, (int)sy, (int)sx, dx_sh, dy_sh, wx_sh, wy_sh, mx0_sh, my0_sh, r_cut_c, is_clip
            );
            if (val != 0.0) {
                out_pad[base_out + (long long)r * stride_r] = (OutT)(val / total);
            }
        }
    }
}

extern "C" __global__ void render_scene_f32(
    const double* __restrict__ grids,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const long long* __restrict__ x0_cut,
    const long long* __restrict__ y0_cut,
    const double* __restrict__ r_cut,
    const int* __restrict__ epoch_ids,
    const int* __restrict__ row_counts,
    const int* __restrict__ row_offsets,
    const int* __restrict__ row_indices,
    float* __restrict__ out_pad,
    unsigned char* __restrict__ valid_out,
    int G,
    int m_grid,
    int half,
    int s_dim,
    int stamp_size,
    long long R_max,
    double inv_samp,
    int is_clip
) {
    render_scene_impl<float>(
        grids, xs, ys, x0_cut, y0_cut, r_cut, epoch_ids, row_counts, row_offsets, row_indices,
        out_pad, valid_out, G, m_grid, half, s_dim, stamp_size, R_max, inv_samp, is_clip
    );
}

extern "C" __global__ void render_scene_f64(
    const double* __restrict__ grids,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const long long* __restrict__ x0_cut,
    const long long* __restrict__ y0_cut,
    const double* __restrict__ r_cut,
    const int* __restrict__ epoch_ids,
    const int* __restrict__ row_counts,
    const int* __restrict__ row_offsets,
    const int* __restrict__ row_indices,
    double* __restrict__ out_pad,
    unsigned char* __restrict__ valid_out,
    int G,
    int m_grid,
    int half,
    int s_dim,
    int stamp_size,
    long long R_max,
    double inv_samp,
    int is_clip
) {
    render_scene_impl<double>(
        grids, xs, ys, x0_cut, y0_cut, r_cut, epoch_ids, row_counts, row_offsets, row_indices,
        out_pad, valid_out, G, m_grid, half, s_dim, stamp_size, R_max, inv_samp, is_clip
    );
}

extern "C" __global__ void render_transient_f64(
    const double* __restrict__ grids,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const long long* __restrict__ x0_cut,
    const long long* __restrict__ y0_cut,
    const double* __restrict__ r_cut,
    const int* __restrict__ epoch_ids,
    double* __restrict__ out_stamps,
    unsigned char* __restrict__ valid_out,
    int n_pts,
    int m_grid,
    int half,
    int s_dim,
    int stamp_size,
    double inv_samp,
    int is_clip
) {
    extern __shared__ unsigned char smem_raw[];
    double* dx_sh = reinterpret_cast<double*>(smem_raw);
    double* dy_sh = dx_sh + s_dim;
    double* wx_sh = dy_sh + s_dim;
    double* wy_sh = wx_sh + 6 * s_dim;
    double* red_sh = wy_sh + 6 * s_dim;
    int* mx0_sh = reinterpret_cast<int*>(red_sh + 8);
    int* my0_sh = mx0_sh + s_dim;

    const long long stamp_idx = (long long)blockIdx.x;
    const int c = (int)(stamp_idx / (long long)n_pts);
    const int g = (int)(stamp_idx - (long long)c * (long long)n_pts);
    const int tid = (int)threadIdx.x;

    const double x_in = xs[stamp_idx];
    const double y_in = ys[stamp_idx];
    const double x0 = __dsub_rn(__dadd_rn(x_in, 1.0), 1.0);
    const double y0 = __dsub_rn(__dadd_rn(y_in, 1.0), 1.0);
    if (!isfinite(x0) || !isfinite(y0)) {
        if (tid == 0) {
            valid_out[stamp_idx] = 0;
        }
        return;
    }

    const long long ix0 = (long long)floor(x0) - (long long)half;
    const long long iy0 = (long long)floor(y0) - (long long)half;
    const double center_off = (double)(m_grid / 2);

    for (int s = tid; s < s_dim; s += blockDim.x) {
        const double dx_s = (double)(ix0 + (long long)s) - x0;
        dx_sh[s] = dx_s;
        const double ux = center_off + dx_s * inv_samp;
        const int mx0 = (int)floor(ux) - 2;
        mx0_sh[s] = mx0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            wx_sh[s * 6 + k] = lanczos3_val(ux - (double)(mx0 + k));
        }

        const double dy_s = (double)(iy0 + (long long)s) - y0;
        dy_sh[s] = dy_s;
        const double uy = center_off + dy_s * inv_samp;
        const int my0 = (int)floor(uy) - 2;
        my0_sh[s] = my0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            wy_sh[s * 6 + k] = lanczos3_val(uy - (double)(my0 + k));
        }
    }
    __syncthreads();

    const double* grid = grids + (long long)c * (long long)m_grid * (long long)m_grid;
    const double r_cut_c = is_clip ? 0.0 : r_cut[c];

    double local_sum = 0.0;
    const int total_pix = s_dim * s_dim;
    for (int idx = tid; idx < total_pix; idx += blockDim.x) {
        const int sy = idx / s_dim;
        const int sx = idx - sy * s_dim;
        local_sum += eval_stamp_pixel(
            grid, m_grid, sy, sx, dx_sh, dy_sh, wx_sh, wy_sh, mx0_sh, my0_sh, r_cut_c, is_clip
        );
    }

    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(mask, local_sum, offset);
    }
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) {
        red_sh[warp_id] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += red_sh[w];
        }
        red_sh[0] = tot;
        valid_out[stamp_idx] = (unsigned char)((isfinite(tot) && (tot > 0.0)) ? 1 : 0);
    }
    __syncthreads();

    const double total = red_sh[0];
    if (!(isfinite(total) && (total > 0.0))) {
        return;
    }

    const long long off_x = ix0 - (x0_cut[c] - (long long)(stamp_size / 2));
    const long long off_y = iy0 - (y0_cut[c] - (long long)(stamp_size / 2));
    const int npix = stamp_size * stamp_size;
    const long long base_out = ((long long)epoch_ids[c] * (long long)n_pts + (long long)g) * (long long)npix;

    for (int p = tid; p < npix; p += blockDim.x) {
        const int py_cut = p / stamp_size;
        const int px_cut = p - py_cut * stamp_size;
        const long long sy = (long long)py_cut - off_y;
        const long long sx = (long long)px_cut - off_x;
        if (sx >= 0 && sx < s_dim && sy >= 0 && sy < s_dim) {
            const double val = eval_stamp_pixel(
                grid, m_grid, (int)sy, (int)sx, dx_sh, dy_sh, wx_sh, wy_sh, mx0_sh, my0_sh, r_cut_c, is_clip
            );
            if (val != 0.0) {
                out_stamps[base_out + (long long)p] = val / total;
            }
        }
    }
}
"""


def _import_cupy():
    import cupy as cp

    return cp


def _get_kernel(name):
    cp = _import_cupy()
    dev_id = int(cp.cuda.runtime.getDevice())
    key = (dev_id, name)
    kernel = _KERNEL_CACHE.get(key)
    if kernel is None:
        kernel = cp.RawKernel(_CUDA_SOURCE, name)
        _KERNEL_CACHE[key] = kernel
    return kernel


def has_cupy_package() -> bool:
    """Return True if CuPy is installed, without touching the CUDA runtime (fork-safe)."""
    return importlib.util.find_spec("cupy") is not None


def is_cupy_available() -> bool:
    """Return True if CuPy is installed and a usable CUDA device with free memory is visible."""
    if not has_cupy_package():
        return False
    try:
        cp = _import_cupy()
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return False
        free_bytes, _ = cp.cuda.runtime.memGetInfo()
        return bool(free_bytes > 0)
    except Exception:
        return False


def can_use_gpu_psf(
    images,
    galaxy_class,
    transient_class,
    galaxy_kwargs=None,
    transient_kwargs=None,
    prebuilt_psf=None,
    prebuilt_sn=None,
) -> bool:
    """Return True iff the scene and transient PSFs are compatible with the GPU PSFEx renderer."""
    if prebuilt_psf is not None or prebuilt_sn is not None:
        return False
    if galaxy_class != "PSFExGridPSF" or transient_class != "PSFExGridPSF":
        return False
    if not (set(galaxy_kwargs or {}) <= _ALLOWED_PSF_KWARGS):
        return False
    if not (set(transient_kwargs or {}) <= _ALLOWED_PSF_KWARGS):
        return False
    if images is None or len(images) == 0:
        return False
    return all(getattr(im, "psf_handle", None) is not None for im in images)


def _validate_stamp_size(stamp_size) -> int:
    if (
        stamp_size is None
        or isinstance(stamp_size, bool)
        or not isinstance(stamp_size, numbers.Real)
        or int(stamp_size) != stamp_size
        or int(stamp_size) < 1
        or int(stamp_size) % 2 != 1
    ):
        raise ValueError(f"stamp_size must be an odd positive integer, got {stamp_size}")
    return int(stamp_size)


def _group_handles(images, override_stamp_mode):
    """Validate PSF handles and group epoch indices by (m_grid, psf_samp, is_clip)."""
    groups = defaultdict(list)
    r_cuts = np.zeros(len(images), dtype=np.float64)
    for i, im in enumerate(images):
        handle = getattr(im, "psf_handle", None)
        if handle is None:
            raise ValueError(f"Image {i} lacks a psf_handle (required for GPU PSFEx rendering)")
        psf_grid = np.asarray(handle.psf_grid, dtype=np.float64)
        if psf_grid.ndim != 2 or psf_grid.shape[0] != psf_grid.shape[1]:
            raise ValueError(f"Image {i}: psf_grid must be square, got shape {psf_grid.shape}")
        m_grid = int(psf_grid.shape[0])
        samp = float(handle.psf_samp)
        if not (np.isfinite(samp) and samp > 0.0):
            raise ValueError(f"Image {i}: psf_samp must be finite and positive, got {samp}")
        raw_mode = handle.mode if override_stamp_mode is None else override_stamp_mode
        parsed_mode = parse_stamp_mode(raw_mode) if not (raw_mode is None or isinstance(raw_mode, float)) else raw_mode
        if parsed_mode is not None:
            k = float(parsed_mode)
            fwhm = float(handle.psf_fwhm)
            if not (np.isfinite(fwhm) and fwhm > 0.0):
                raise ValueError(f"Image {i}: PSFEx model lacks finite positive PSF_FWHM for trunc{k:g}")
            r_cuts[i] = k * fwhm
            is_clip = False
        else:
            is_clip = True
        groups[(m_grid, samp, is_clip)].append(i)
    return groups, r_cuts


def _lanczos_cupy(t, a, cp):
    return cp.where(cp.abs(t) < a, cp.sinc(t) * cp.sinc(t / float(a)), 0.0)


def _render_stamps_dense_cupy(grids_gpu, xs_gpu, ys_gpu, r_cut_gpu, m_grid, samp, is_clip, cp):
    """Exact batched float64 Lanczos-3 stamp realization using dense CuPy matmul.

    Parameters
    ----------
    grids_gpu : (C, m_grid, m_grid) float64 CuPy array
    xs_gpu, ys_gpu : (C, G) float64 CuPy arrays (0-based SCA pixel coordinates)
    r_cut_gpu : (C,) float64 CuPy array (k * fwhm per epoch when not is_clip)

    Returns
    -------
    stamps : (C, G, s_dim, s_dim) float64 CuPy array
    ix0, iy0 : (C, G) int64 CuPy arrays
    valid : (C, G) bool CuPy array
    """
    c_cnt, g_cnt = xs_gpu.shape
    half = int(np.ceil((m_grid // 2) * samp)) + 1
    s_dim = 2 * half + 2

    x0 = (xs_gpu + 1.0) - 1.0
    y0 = (ys_gpu + 1.0) - 1.0
    ix0 = cp.floor(x0).astype(cp.int64) - half
    iy0 = cp.floor(y0).astype(cp.int64) - half

    s_idx = cp.arange(s_dim, dtype=cp.float64)[None, None, :]
    m_idx = cp.arange(m_grid, dtype=cp.float64)[None, None, None, :]
    dx = (ix0[:, :, None].astype(cp.float64) + s_idx) - x0[:, :, None]
    dy = (iy0[:, :, None].astype(cp.float64) + s_idx) - y0[:, :, None]

    inv_samp = 1.0 / float(samp)
    center_off = float(m_grid // 2)
    wx = _lanczos_cupy(center_off + dx[:, :, :, None] * inv_samp - m_idx, LANCZOS_A, cp)
    wy = _lanczos_cupy(center_off + dy[:, :, :, None] * inv_samp - m_idx, LANCZOS_A, cp)

    wy_2d = wy.reshape(c_cnt, g_cnt * s_dim, m_grid)
    tmp = cp.matmul(wy_2d, grids_gpu).reshape(c_cnt, g_cnt, s_dim, m_grid)
    stamps = cp.matmul(tmp, cp.swapaxes(wx, -1, -2))

    if is_clip:
        stamps = cp.clip(stamps, 0.0, None)
    else:
        r = cp.hypot(dx[:, :, None, :], dy[:, :, :, None])
        stamps = cp.where(r <= r_cut_gpu[:, None, None, None], stamps, 0.0)

    totals = stamps.sum(axis=(2, 3))
    valid = cp.isfinite(totals) & (totals > 0.0)
    safe_tot = cp.where(valid, totals, 1.0)[:, :, None, None]
    stamps = cp.where(valid[:, :, None, None], stamps / safe_tot, cp.nan)
    return stamps, ix0, iy0, valid


def _place_stamps_dense_scene(
    stamps_gpu,
    ix0_gpu,
    iy0_gpu,
    x0_chunk,
    y0_chunk,
    epoch_ids,
    row_selectors,
    stamp_size,
    out_pad_gpu,
    cp_dtype,
    cp,
):
    """Place dense (C, G, s_dim, s_dim) GPU stamps into A_pad_gpu[epoch_ids, :R_i, :]."""
    s_dim = stamps_gpu.shape[2]
    g_cnt = stamps_gpu.shape[1]
    half_cut = stamp_size // 2
    g_idx = cp.arange(g_cnt, dtype=cp.int64)[None, :]

    for c, ep_i in enumerate(epoch_ids):
        rows_sel = row_selectors[c]
        if rows_sel is None:
            p_idx = cp.arange(stamp_size * stamp_size, dtype=cp.int64)
        else:
            p_idx = cp.asarray(rows_sel, dtype=cp.int64)
        n_rows = int(p_idx.size)
        if n_rows == 0:
            continue
        py_cut = (p_idx // stamp_size)[:, None]
        px_cut = (p_idx % stamp_size)[:, None]
        off_x = ix0_gpu[c] - (int(x0_chunk[c]) - half_cut)
        off_y = iy0_gpu[c] - (int(y0_chunk[c]) - half_cut)
        sy = py_cut - off_y[None, :]
        sx = px_cut - off_x[None, :]
        inside = (sx >= 0) & (sx < s_dim) & (sy >= 0) & (sy < s_dim)
        sy_safe = cp.where(inside, sy, 0)
        sx_safe = cp.where(inside, sx, 0)
        vals = cp.where(inside, stamps_gpu[c, g_idx, sy_safe, sx_safe], 0.0)
        out_pad_gpu[ep_i, :n_rows, :] = vals.astype(cp_dtype)


def _place_stamps_dense_transient(
    stamps_gpu,
    ix0_gpu,
    iy0_gpu,
    x0_chunk,
    y0_chunk,
    epoch_ids,
    stamp_size,
    out_gpu,
    cp,
):
    """Place dense (C, 5, s_dim, s_dim) GPU stamps into out_gpu[epoch_ids, :, :]."""
    s_dim = stamps_gpu.shape[2]
    n_pts = stamps_gpu.shape[1]
    half_cut = stamp_size // 2
    p_idx = cp.arange(stamp_size * stamp_size, dtype=cp.int64)
    py_cut = (p_idx // stamp_size)[None, :]
    px_cut = (p_idx % stamp_size)[None, :]
    pt_idx = cp.arange(n_pts, dtype=cp.int64)[:, None]

    for c, ep_i in enumerate(epoch_ids):
        off_x = ix0_gpu[c] - (int(x0_chunk[c]) - half_cut)
        off_y = iy0_gpu[c] - (int(y0_chunk[c]) - half_cut)
        sy = py_cut - off_y[:, None]
        sx = px_cut - off_x[:, None]
        inside = (sx >= 0) & (sx < s_dim) & (sy >= 0) & (sy < s_dim)
        sy_safe = cp.where(inside, sy, 0)
        sx_safe = cp.where(inside, sx, 0)
        out_gpu[ep_i] = cp.where(inside, stamps_gpu[c, pt_idx, sy_safe, sx_safe], 0.0)


def render_static_scene_gpu(
    images,
    wcs_list,
    ra_obj,
    dec_obj,
    ra_grid,
    dec_grid,
    stamp_size,
    rows_list,
    *,
    galaxy_stamp_mode=None,
    dtype="float32",
):
    """Render static galaxy scene design matrices for all epochs directly into a padded GPU tensor.

    Parameters
    ----------
    images : sequence of image objects carrying `.psf_handle` (`PSFHandle`)
    wcs_list : sequence of WCS objects supporting `.world_to_pixel(ra, dec)`
    ra_obj, dec_obj : float, target sky position in degrees
    ra_grid, dec_grid : array-like of grid point sky positions in degrees
    stamp_size : odd positive int, side of the square cutout
    rows_list : sequence of length `len(images)`; each element is `slice(None)` or a boolean pixel mask
    galaxy_stamp_mode : optional stamp mode override (e.g. `"trunc2.5"` or `"clip"`)
    dtype : `"float32"` or `"float64"` (or numpy/cupy equivalent)

    Returns
    -------
    A_pad_gpu : cupy.ndarray, shape `(N, R_max, G)`, dtype `cp_dtype`, zero-padded past `row_counts[i]`
    row_counts : numpy.ndarray, shape `(N,)`, dtype `int64`
    """
    cp = _import_cupy()
    stamp_size = _validate_stamp_size(stamp_size)
    n_pix = stamp_size * stamp_size

    n_img = len(images)
    if len(wcs_list) != n_img or len(rows_list) != n_img:
        raise ValueError(
            f"Length mismatch: len(images)={n_img}, len(wcs_list)={len(wcs_list)}, len(rows_list)={len(rows_list)}"
        )

    np_dt = np.dtype(dtype)
    if np_dt == np.float32:
        cp_dtype = cp.float32
        use_f32 = True
    elif np_dt == np.float64:
        cp_dtype = cp.float64
        use_f32 = False
    else:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected float32 or float64")

    ra_arr = np.atleast_1d(np.asarray(ra_grid, dtype=np.float64)).ravel()
    dec_arr = np.atleast_1d(np.asarray(dec_grid, dtype=np.float64)).ravel()
    if ra_arr.size != dec_arr.size:
        raise ValueError(f"ra_grid and dec_grid must have identical length, got {ra_arr.size} vs {dec_arr.size}")
    g_cnt = int(ra_arr.size)

    row_counts = np.empty(n_img, dtype=np.int64)
    row_selectors = []
    for i, sel in enumerate(rows_list):
        if isinstance(sel, slice) and sel == slice(None):
            row_counts[i] = n_pix
            row_selectors.append(None)
        else:
            mask = np.asarray(sel, dtype=bool).ravel()
            if mask.size != n_pix:
                raise ValueError(f"rows_list[{i}] mask has {mask.size} entries, expected {n_pix}")
            idx = np.flatnonzero(mask).astype(np.int32)
            row_counts[i] = int(idx.size)
            row_selectors.append(idx)

    r_max = int(row_counts.max()) if n_img > 0 else 0
    if n_img == 0 or g_cnt == 0:
        return cp.zeros((n_img, r_max, g_cnt), dtype=cp_dtype), row_counts

    groups, r_cuts = _group_handles(images, galaxy_stamp_mode)

    ra_all = np.empty(g_cnt + 1, dtype=np.float64)
    dec_all = np.empty(g_cnt + 1, dtype=np.float64)
    ra_all[0] = float(ra_obj)
    dec_all[0] = float(dec_obj)
    ra_all[1:] = ra_arr
    dec_all[1:] = dec_arr

    x0_all = np.empty(n_img, dtype=np.int64)
    y0_all = np.empty(n_img, dtype=np.int64)
    xs_all = np.empty((n_img, g_cnt), dtype=np.float64)
    ys_all = np.empty((n_img, g_cnt), dtype=np.float64)
    for i in range(n_img):
        x_pix, y_pix = wcs_list[i].world_to_pixel(ra_all, dec_all)
        x_pix = np.asarray(x_pix, dtype=np.float64).ravel()
        y_pix = np.asarray(y_pix, dtype=np.float64).ravel()
        x0_all[i] = int(np.floor(float(x_pix[0]) + 0.5))
        y0_all[i] = int(np.floor(float(y_pix[0]) + 0.5))
        xs_all[i] = x_pix[1:]
        ys_all[i] = y_pix[1:]

    out_pad_gpu = cp.zeros((n_img, r_max, g_cnt), dtype=cp_dtype)
    kernel = _get_kernel("render_scene_f32" if use_f32 else "render_scene_f64")

    for (m_grid, samp, is_clip), ep_list in groups.items():
        half = int(np.ceil((m_grid // 2) * samp)) + 1
        s_dim = 2 * half + 2
        inv_samp = 1.0 / float(samp)

        if s_dim <= _MAX_SMEM_SDIM:
            chunk_epochs = max(1, min(len(ep_list), int(_MAX_STAMPS_PER_CHUNK // max(g_cnt, 1))))
            smem_bytes = (14 * s_dim + 8) * 8 + (2 * s_dim) * 4

            for start in range(0, len(ep_list), chunk_epochs):
                chunk_ids = ep_list[start : start + chunk_epochs]
                c_cnt = len(chunk_ids)

                grids_host = np.stack(
                    [np.asarray(images[ep].psf_handle.psf_grid, dtype=np.float64) for ep in chunk_ids],
                    axis=0,
                )
                xs_host = np.ascontiguousarray(xs_all[chunk_ids], dtype=np.float64)
                ys_host = np.ascontiguousarray(ys_all[chunk_ids], dtype=np.float64)
                x0_host = np.ascontiguousarray(x0_all[chunk_ids], dtype=np.int64)
                y0_host = np.ascontiguousarray(y0_all[chunk_ids], dtype=np.int64)
                rcut_host = np.ascontiguousarray(r_cuts[chunk_ids], dtype=np.float64)
                ep_host = np.asarray(chunk_ids, dtype=np.int32)
                rcnt_host = np.ascontiguousarray(row_counts[chunk_ids], dtype=np.int32)

                roff_host = np.empty(c_cnt, dtype=np.int32)
                idx_parts = []
                cursor = 0
                for c, ep in enumerate(chunk_ids):
                    sel = row_selectors[ep]
                    if sel is None:
                        roff_host[c] = -1
                    else:
                        roff_host[c] = cursor
                        idx_parts.append(sel)
                        cursor += int(sel.size)
                ridx_host = np.concatenate(idx_parts) if idx_parts else np.empty(1, dtype=np.int32)

                grids_gpu = cp.asarray(grids_host)
                xs_gpu = cp.asarray(xs_host)
                ys_gpu = cp.asarray(ys_host)
                x0_gpu = cp.asarray(x0_host)
                y0_gpu = cp.asarray(y0_host)
                rcut_gpu = cp.asarray(rcut_host)
                ep_gpu = cp.asarray(ep_host)
                rcnt_gpu = cp.asarray(rcnt_host)
                roff_gpu = cp.asarray(roff_host)
                ridx_gpu = cp.asarray(ridx_host)
                valid_gpu = cp.empty(c_cnt * g_cnt, dtype=cp.uint8)

                kernel(
                    (c_cnt * g_cnt,),
                    (_BLOCK_SIZE,),
                    (
                        grids_gpu,
                        xs_gpu,
                        ys_gpu,
                        x0_gpu,
                        y0_gpu,
                        rcut_gpu,
                        ep_gpu,
                        rcnt_gpu,
                        roff_gpu,
                        ridx_gpu,
                        out_pad_gpu,
                        valid_gpu,
                        np.int32(g_cnt),
                        np.int32(m_grid),
                        np.int32(half),
                        np.int32(s_dim),
                        np.int32(stamp_size),
                        np.int64(r_max),
                        np.float64(inv_samp),
                        np.int32(1 if is_clip else 0),
                    ),
                    shared_mem=smem_bytes,
                )

                if not bool(cp.all(valid_gpu)):
                    n_bad = int(cp.sum(valid_gpu == 0))
                    raise ValueError(f"PSF rendering failed for {n_bad} of {c_cnt * g_cnt} positions")
        else:
            # Memory-safe fallback for unusually large PSF grids (s_dim > 300).
            bytes_per_stamp = 8 * (s_dim * s_dim + 3 * s_dim * m_grid)
            max_stamps = max(1, int(350_000_000 // max(bytes_per_stamp, 1)))
            chunk_epochs = max(1, min(len(ep_list), max_stamps // max(g_cnt, 1)))

            for start in range(0, len(ep_list), chunk_epochs):
                chunk_ids = ep_list[start : start + chunk_epochs]
                grids_gpu = cp.asarray(
                    np.stack([np.asarray(images[ep].psf_handle.psf_grid, dtype=np.float64) for ep in chunk_ids], axis=0)
                )
                xs_gpu = cp.asarray(np.ascontiguousarray(xs_all[chunk_ids], dtype=np.float64))
                ys_gpu = cp.asarray(np.ascontiguousarray(ys_all[chunk_ids], dtype=np.float64))
                rcut_gpu = cp.asarray(np.ascontiguousarray(r_cuts[chunk_ids], dtype=np.float64))
                stamps_gpu, ix0_gpu, iy0_gpu, valid_gpu = _render_stamps_dense_cupy(
                    grids_gpu, xs_gpu, ys_gpu, rcut_gpu, m_grid, samp, is_clip, cp
                )
                if not bool(cp.all(valid_gpu)):
                    n_bad = int(cp.sum(~valid_gpu))
                    raise ValueError(f"PSF rendering failed for {n_bad} of {valid_gpu.size} positions")
                _place_stamps_dense_scene(
                    stamps_gpu,
                    ix0_gpu,
                    iy0_gpu,
                    x0_all[chunk_ids],
                    y0_all[chunk_ids],
                    chunk_ids,
                    [row_selectors[ep] for ep in chunk_ids],
                    stamp_size,
                    out_pad_gpu,
                    cp_dtype,
                    cp,
                )

    return out_pad_gpu, row_counts


def render_transient_batch_gpu(
    images_det,
    x0_det,
    y0_det,
    xs_5,
    ys_5,
    stamp_size,
    *,
    step,
    transient_stamp_mode=None,
):
    """Render all detection epochs' 5-point finite-difference transient stamps in one GPU pass.

    Parameters
    ----------
    images_det : sequence of `N_det` detection images carrying `.psf_handle`
    x0_det, y0_det : length-`N_det` integer cutout centres
    xs_5, ys_5 : `(N_det, 5)` float64 0-based SCA coordinates for `[centre, +E, -E, +N, -N]`
    stamp_size : odd positive int
    step : float, finite-difference half-step in arcsec
    transient_stamp_mode : optional stamp mode override

    Returns
    -------
    transients_gpu : cupy.ndarray, shape `(N_det, stamp_size**2)`, dtype `float64`
    derivatives_gpu : cupy.ndarray, shape `(N_det, stamp_size**2, 2)`, dtype `float64`
    """
    cp = _import_cupy()
    stamp_size = _validate_stamp_size(stamp_size)
    n_pix = stamp_size * stamp_size

    step_f = float(step)
    if not (np.isfinite(step_f) and step_f != 0.0):
        raise ValueError(f"step must be finite and nonzero, got {step}")

    n_det = len(images_det)
    x0_arr = np.asarray(x0_det, dtype=np.int64).ravel()
    y0_arr = np.asarray(y0_det, dtype=np.int64).ravel()
    xs_arr = np.asarray(xs_5, dtype=np.float64)
    ys_arr = np.asarray(ys_5, dtype=np.float64)

    if n_det == 0:
        if x0_arr.size != 0 or y0_arr.size != 0:
            raise ValueError(f"Expected empty x0_det/y0_det for 0 images, got {x0_arr.size}, {y0_arr.size}")
        if xs_arr.size != 0 or ys_arr.size != 0:
            raise ValueError(f"Expected empty xs_5/ys_5 for 0 images, got {xs_arr.shape}, {ys_arr.shape}")
        return (
            cp.zeros((0, n_pix), dtype=cp.float64),
            cp.zeros((0, n_pix, 2), dtype=cp.float64),
        )

    if x0_arr.size != n_det or y0_arr.size != n_det:
        raise ValueError(f"x0_det/y0_det length mismatch: expected {n_det}, got {x0_arr.size}, {y0_arr.size}")
    if xs_arr.shape != (n_det, 5) or ys_arr.shape != (n_det, 5):
        raise ValueError(f"xs_5 and ys_5 must have shape ({n_det}, 5), got {xs_arr.shape} and {ys_arr.shape}")

    groups, r_cuts = _group_handles(images_det, transient_stamp_mode)
    out_gpu = cp.zeros((n_det, 5, n_pix), dtype=cp.float64)
    kernel = _get_kernel("render_transient_f64")

    for (m_grid, samp, is_clip), ep_list in groups.items():
        half = int(np.ceil((m_grid // 2) * samp)) + 1
        s_dim = 2 * half + 2
        inv_samp = 1.0 / float(samp)

        if s_dim <= _MAX_SMEM_SDIM:
            chunk_epochs = max(1, min(len(ep_list), int(_MAX_STAMPS_PER_CHUNK // 5)))
            smem_bytes = (14 * s_dim + 8) * 8 + (2 * s_dim) * 4

            for start in range(0, len(ep_list), chunk_epochs):
                chunk_ids = ep_list[start : start + chunk_epochs]
                c_cnt = len(chunk_ids)

                grids_gpu = cp.asarray(
                    np.stack(
                        [np.asarray(images_det[ep].psf_handle.psf_grid, dtype=np.float64) for ep in chunk_ids],
                        axis=0,
                    )
                )
                xs_gpu = cp.asarray(np.ascontiguousarray(xs_arr[chunk_ids], dtype=np.float64))
                ys_gpu = cp.asarray(np.ascontiguousarray(ys_arr[chunk_ids], dtype=np.float64))
                x0_gpu = cp.asarray(np.ascontiguousarray(x0_arr[chunk_ids], dtype=np.int64))
                y0_gpu = cp.asarray(np.ascontiguousarray(y0_arr[chunk_ids], dtype=np.int64))
                rcut_gpu = cp.asarray(np.ascontiguousarray(r_cuts[chunk_ids], dtype=np.float64))
                ep_gpu = cp.asarray(np.asarray(chunk_ids, dtype=np.int32))
                valid_gpu = cp.empty(c_cnt * 5, dtype=cp.uint8)

                kernel(
                    (c_cnt * 5,),
                    (_BLOCK_SIZE,),
                    (
                        grids_gpu,
                        xs_gpu,
                        ys_gpu,
                        x0_gpu,
                        y0_gpu,
                        rcut_gpu,
                        ep_gpu,
                        out_gpu,
                        valid_gpu,
                        np.int32(5),
                        np.int32(m_grid),
                        np.int32(half),
                        np.int32(s_dim),
                        np.int32(stamp_size),
                        np.float64(inv_samp),
                        np.int32(1 if is_clip else 0),
                    ),
                    shared_mem=smem_bytes,
                )

                if not bool(cp.all(valid_gpu)):
                    n_bad = int(cp.sum(valid_gpu == 0))
                    raise ValueError(f"PSF rendering failed for {n_bad} of {c_cnt * 5} positions")
        else:
            bytes_per_stamp = 8 * (s_dim * s_dim + 3 * s_dim * m_grid)
            max_stamps = max(1, int(350_000_000 // max(bytes_per_stamp, 1)))
            chunk_epochs = max(1, min(len(ep_list), max_stamps // 5))

            for start in range(0, len(ep_list), chunk_epochs):
                chunk_ids = ep_list[start : start + chunk_epochs]
                grids_gpu = cp.asarray(
                    np.stack(
                        [np.asarray(images_det[ep].psf_handle.psf_grid, dtype=np.float64) for ep in chunk_ids],
                        axis=0,
                    )
                )
                xs_gpu = cp.asarray(np.ascontiguousarray(xs_arr[chunk_ids], dtype=np.float64))
                ys_gpu = cp.asarray(np.ascontiguousarray(ys_arr[chunk_ids], dtype=np.float64))
                rcut_gpu = cp.asarray(np.ascontiguousarray(r_cuts[chunk_ids], dtype=np.float64))
                stamps_gpu, ix0_gpu, iy0_gpu, valid_gpu = _render_stamps_dense_cupy(
                    grids_gpu, xs_gpu, ys_gpu, rcut_gpu, m_grid, samp, is_clip, cp
                )
                if not bool(cp.all(valid_gpu)):
                    n_bad = int(cp.sum(~valid_gpu))
                    raise ValueError(f"PSF rendering failed for {n_bad} of {valid_gpu.size} positions")
                _place_stamps_dense_transient(
                    stamps_gpu,
                    ix0_gpu,
                    iy0_gpu,
                    x0_arr[chunk_ids],
                    y0_arr[chunk_ids],
                    chunk_ids,
                    stamp_size,
                    out_gpu,
                    cp,
                )

    transients_gpu = cp.ascontiguousarray(out_gpu[:, 0, :])
    derivatives_gpu = cp.stack(
        [
            (out_gpu[:, 1, :] - out_gpu[:, 2, :]) / (2.0 * step_f),
            (out_gpu[:, 3, :] - out_gpu[:, 4, :]) / (2.0 * step_f),
        ],
        axis=-1,
    )
    return transients_gpu, derivatives_gpu
