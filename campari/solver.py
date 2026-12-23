r"""Block-elimination (Schur complement) weighted linear least squares for scene modelling.

The scene model for the used pixels of image i is

    d_i = A_i a + L_i theta_i + noise,        noise variance 1 / w_i

where A_i (n_i x G) holds the G static-scene grid points seen through image i's PSF, ``a`` is shared by all
images, and L_i (n_i x k_i) holds the parameters private to image i (the transient's PSF column, a constant
sky column, ...). We minimise

    sum_i || W_i^(1/2) (d_i - A_i a - L_i theta_i) ||^2 + a^T R a

without ever forming the global matrix. With H_i = L_i^T W_i L_i, B_i = L_i^T W_i A_i, c_i = L_i^T W_i d_i:

    S = sum_i (A_i^T W_i A_i - B_i^T H_i^-1 B_i) + R         r = sum_i (A_i^T W_i d_i - B_i^T H_i^-1 c_i)
    a = S^-1 r                                               theta_i = H_i^-1 (c_i - B_i a)
    Cov(theta_i, theta_j) = delta_ij H_i^-1 + (H_i^-1 B_i) S^-1 (H_j^-1 B_j)^T

Storage is O(G^2 + N k G). Pixels with zero weight are dropped before any product.

S is not formed by the subtraction above, which cancels badly when an image constrains the scene only through
its local parameters. Instead, the local columns are orthogonalised (Q_i is an orthonormal basis of
W_i^(1/2) L_i) and projected out of W_i^(1/2) A_i, so S is a sum of Gram matrices: algebraically the same
thing, but positive semi-definite by construction and with no cancellation.

Rank deficiency
---------------
S is scaled by the square root of the diagonal of sum_i A_i^T W_i A_i + R (with a floor, so that a grid point
seen only through the numerical noise in a PSF wing is not promoted to a full-strength parameter), and then
diagonalised with a symmetric eigensolver. A Cholesky factorisation would be ~10 times faster, but S is
singular or nearly so in ordinary use, the spectrum falls smoothly through the rounding level, and we need the
null space itself to decide which outputs mean anything. For G <~ 3000 the eigendecomposition takes seconds.
Eigenvalues below ``rcond`` times the largest are dropped, and the grid solution has no component along the
dropped directions (minimum norm in the scaled variables). The cases:

(a) Grid directions that no image constrains (high-frequency modes suppressed by the PSF, grid points outside
    every weight footprint) are dropped. If a direction is truly invisible in every image, models and fluxes do
    not depend on the choice. For real PSFs there is no gap in the spectrum: directions near the cut are
    not invisible, only measured extremely badly, and an image sharper than the SN-free ones is slightly
    sensitive to them. Moving the cut then moves the fluxes, by an amount consistent with the variance those
    directions carry. A direction adding 1% to the variance of a flux typically moves it by 0.1 sigma. In tests,
    changing the cut by orders of magnitude moved fluxes by up to 0.15 sigma with 200 pixels per image and
    a grid spacing of 0.35 PSF sigma, and by up to 0.6 sigma with 50 pixels per image and 0.5 PSF sigma. The
    errors include an estimate of this variance (see (c)), but it is a lower limit: in the second case they were up to
    3% smaller than those of the exact solution without a cut, whose grid amplitudes are absurd
    (10^7 times the scene). If this matters, use a coarser grid or a regulariser, which replaces the
    cut by an explicit prior.
(b) Sky gauge. If every image has a free sky constant, a grid pattern that looks like a constant in every image
    can be traded for the skies. The SN fluxes do not depend on how the trade is made. The individual sky values
    do, so they get infinite variance if the trade is exact and a very large one if it is only approximate.
(c) SN flux not identifiable, because no SN-free image constrains the grid underneath it. Here a dropped
    direction n does change the flux, by -(H_i^-1 B_i n). For each parameter, the variance that the dropped
    directions would contribute is evaluated with their eigenvalues raised to at least the rounding level. It is
    added to the variance. If it exceeds the variance from the retained directions, the parameter is flagged
    FLAG_UNIDENTIFIABLE and its variance is infinite. A plain pseudo-inverse would instead report a small,
    wrong error. If the grid can only approximately mimic the SN then nothing is dropped and
    the variance is finite but huge; FLAG_WEAK marks variances more than ``weak_inflation`` times larger than
    they would be if the scene were known.
(d) Images whose local block H_i is singular. A column with no weighted pixels gives a parameter with value 0,
    infinite variance and FLAG_NO_DATA. Linearly dependent local columns are solved with the pseudo-inverse of
    H_i, and the parameters involved are flagged FLAG_UNIDENTIFIABLE.

A parameter with infinite variance has its covariance with everything else set to 0, i.e. it is reported as
carrying no information. This discards e.g. a well-measured difference of two unidentifiable fluxes. Its value is
one arbitrary member of the family of solutions, kept so that model images can be made, and must not be used.

Regulariser
-----------
R defaults to nothing. If given, ``a^T R a`` is equivalent to a zero-mean Gaussian prior on the grid with
inverse covariance R, and all covariances returned are posterior covariances under that prior. They do not
include the bias the prior introduces when the true scene disagrees with it.

Shared nonlinear parameters
---------------------------
The first local column of some images may depend on a few parameters q shared by all images, through its shape
only: a transient whose position is unknown. Given the derivatives K_i = dL_i[:, 0] / dq, linearising the model
about the current q adds global columns X_i = theta_i[0] K_i to the least-squares problem. Eliminating the theta_i and
then a, exactly as above, leaves the marginal normal equations of q alone:

    F = sum_i X_i^T M_i X_i - B^T S^-1 B,    g = sum_i X_i^T M_i (d_i - A_i a),    B = sum_i A_i^T M_i X_i,

with M_i = W_i - W_i L_i H_i^-1 L_i^T W_i. F^-1 g is the Gauss-Newton step of the full problem in (a, theta, q), and
F^-1 is the covariance of q marginalised over a and all theta. The fitted theta_i change with q at the rate
-(H_i^-1 L_i^T W_i X_i - H_i^-1 B_i S^-1 B). SceneSolution.shape_terms returns F, g and that rate for the first column.
"""

from collections import namedtuple

import numpy as np
import scipy.linalg
import scipy.sparse

FLAG_OK = 0
FLAG_WEAK = 1             # Finite variance, but dominated by confusion with the static scene.
FLAG_UNIDENTIFIABLE = 2   # The data do not determine this parameter. Infinite variance.
FLAG_NO_DATA = 4          # The parameter's column is zero in every used pixel. Infinite variance.

# Diagonal elements below this fraction of the largest are not scaled up any further.
_SCALE_FLOOR = 1e-6
# Relative singular value below which an image's local columns count as linearly dependent.
_LOCAL_RCOND = 1e-10

# image: positions (in the order images were added) of the images having this parameter. value, sigma, flag:
# arrays aligned with it.
LocalParameter = namedtuple("LocalParameter", ["image", "value", "sigma", "flag"])

# P = H^-1 B, t = H^-1 c, hinv = H^-1 (pseudo-inverses where H is singular), flag: per-column flags.
_ImageBlock = namedtuple("_ImageBlock", ["image_id", "labels", "P", "t", "hinv", "flag", "npix"])
# With K the weighted shape derivative after projecting out the local columns: A^T K, K^T K, K^T d, and the change
# of the first local parameter that absorbs K.
_ShapeBlock = namedtuple("_ShapeBlock", ["AtK", "KtK", "Ktd", "tK"])


def _used_rows(d, w):
    """Boolean mask of the pixels that enter the fit: positive weight and finite data."""
    if np.any(w < 0):
        raise ValueError("Weights must be non-negative.")
    return np.isfinite(d) & np.isfinite(w) & (w > 0)


class SceneAccumulator:
    """Accumulates images into the reduced normal equations of the static scene.

    Accumulators over disjoint sets of images can be merged with ``+=``, so chunks of images can be processed in
    parallel. Results do not depend on the order of the images beyond floating point rounding, and
    are reproducible bit for bit if the order is the same.

    Parameters
    ----------
    n_grid: int, number of static scene parameters G. May be 0.
    regulariser: None or (G, G) array, symmetric positive semi-definite R in the penalty a^T R a.
    keep_design: bool. If True, keep each image's weighted design matrix so that solve() can fill in the
        per-image chi-square. That costs O(sum_i n_i G) memory. If False (default), chi2_per_image is NaN until
        SceneSolution.evaluate_image is called for that image.
    """

    def __init__(self, n_grid, regulariser=None, keep_design=False):
        self.n_grid = int(n_grid)
        if regulariser is not None:
            regulariser = np.array(regulariser, dtype=np.float64)
            if regulariser.shape != (self.n_grid, self.n_grid):
                raise ValueError(f"regulariser has shape {regulariser.shape}, expected {(self.n_grid,) * 2}.")
            if not np.allclose(regulariser, regulariser.T, rtol=1e-10, atol=0):
                raise ValueError("regulariser must be symmetric.")
        self.regulariser = regulariser
        self.keep_design = keep_design
        self._S = np.zeros((self.n_grid, self.n_grid), order="F")  # Only the upper triangle is filled.
        self._r = np.zeros(self.n_grid)
        self._diag = np.zeros(self.n_grid)  # diagonal of sum_i A_i^T W_i A_i
        self._dd = 0.0  # sum of squares of the weighted data after projecting out the local columns
        self._blocks = []
        self._ids = set()
        self._designs = []
        self._shapes = {}  # image position -> _ShapeBlock

    @property
    def n_images(self):
        return len(self._blocks)

    def copy(self):
        """An independent accumulator with the same images."""
        new = SceneAccumulator(self.n_grid, keep_design=self.keep_design)
        new.regulariser = self.regulariser
        new._S, new._r, new._diag, new._dd = self._S.copy(order="F"), self._r.copy(), self._diag.copy(), self._dd
        new._blocks, new._ids, new._designs = list(self._blocks), set(self._ids), list(self._designs)
        new._shapes = dict(self._shapes)
        return new

    def add_image(self, A, L, d, w, labels=(), image_id=None, shape_derivative=None):
        """Fold one image into the normal equations. The arrays are not modified, and not kept.

        Parameters
        ----------
        A: (n, G) array, the grid design matrix.
        L: (n, k) array of the image's own columns, or None.
        d: (n,) array, data. Non-finite pixels are ignored.
        w: (n,) array, inverse variance weights >= 0. Non-finite weights are treated as 0.
        labels: k distinct strings naming the columns of L, e.g. ("sn", "sky").
        image_id: hashable identifier, unique across all images. Defaults to the position in this accumulator;
            must be given explicitly if accumulators are to be merged.
        shape_derivative: (n, m) array, derivative of the first column of L with respect to m parameters shared by all
            images, for SceneSolution.shape_terms. Does not change anything else.
        """
        d = np.asarray(d, dtype=np.float64).ravel()
        w = np.asarray(w, dtype=np.float64).ravel()
        A = np.asarray(A)
        L = np.empty((d.size, 0)) if L is None else np.asarray(L, dtype=np.float64)
        labels = tuple(labels)
        image_id = self.n_images if image_id is None else image_id

        if A.shape != (d.size, self.n_grid) or L.ndim != 2 or L.shape[0] != d.size or w.size != d.size:
            raise ValueError(f"Inconsistent shapes: A {A.shape}, L {L.shape}, d {d.shape}, w {w.shape}, "
                             f"n_grid {self.n_grid}.")
        if len(labels) != L.shape[1] or len(set(labels)) != len(labels):
            raise ValueError(f"Need one distinct label for each of the {L.shape[1]} local columns, got {labels}.")
        if image_id in self._ids:
            raise ValueError(f"Image {image_id} was already added.")

        use = _used_rows(d, w)
        sqrt_w = np.sqrt(w[use])
        # Boolean indexing copies, so the in-place operations below do not touch the caller's arrays.
        Aw = A[use].astype(np.float64, order="C", copy=False)
        Aw *= sqrt_w[:, None]
        Lw = L[use] * sqrt_w[:, None]
        dw = d[use] * sqrt_w
        diag = np.einsum("ij,ij->j", Aw, Aw)
        if not (np.all(np.isfinite(diag)) and np.all(np.isfinite(Lw)) and np.all(np.isfinite(dw))):
            raise ValueError(f"Non-finite model values or overflow in the used pixels of image {image_id}.")
        design = (Aw.copy(), Lw, dw) if self.keep_design else None

        # Orthonormal basis Q of the local columns, and the matrix T with theta = T Q^T (dw - Aw a).
        k = L.shape[1]
        norm = np.sqrt(np.einsum("ij,ij->j", Lw, Lw))
        flag = np.where(norm > 0, FLAG_OK, FLAG_NO_DATA)
        live = np.flatnonzero(norm > 0)
        T = np.zeros((k, 0))
        Q = np.zeros((dw.size, 0))
        if live.size > 0:
            U, s, Vt = np.linalg.svd(Lw[:, live] / norm[live], full_matrices=False)
            keep = s > _LOCAL_RCOND * s[0]
            Q = U[:, keep]
            T = np.zeros((k, Q.shape[1]))
            T[live] = (Vt[keep].T / s[keep]) / norm[live, None]
            # A parameter is ambiguous if it takes part in a combination that the image cannot see. (With fewer
            # pixels than columns, some of those combinations are missing from the reduced SVD, so use
            # the projector on the retained ones.)
            missing = 1 - np.sum(Vt[keep]**2, axis=0)
            flag[live[missing > 1e-8]] |= FLAG_UNIDENTIFIABLE

        QtA = Q.T @ Aw
        Qtd = Q.T @ dw
        Aw -= Q @ QtA
        dw = dw - Q @ Qtd

        if shape_derivative is not None:
            K = np.asarray(shape_derivative, dtype=np.float64)
            if K.ndim != 2 or K.shape[0] != d.size or k == 0:
                raise ValueError(f"shape_derivative has shape {K.shape}, and L has {k} columns. Need one row per pixel "
                                 "and at least one local column.")
            Kw = K[use] * sqrt_w[:, None]
            QtK = Q.T @ Kw
            Kw -= Q @ QtK
            self._shapes[self.n_images] = _ShapeBlock(Aw.T @ Kw, Kw.T @ Kw, Kw.T @ dw, T[0] @ QtK)

        if self.n_grid > 0 and dw.size > 0:
            # Aw.T is Fortran ordered, so BLAS uses it without a copy, and updates self._S in place.
            self._S = scipy.linalg.blas.dsyrk(1.0, Aw.T, beta=1.0, c=self._S, trans=0, lower=0, overwrite_c=1)
            self._r += Aw.T @ dw
            self._diag += diag
        self._dd += dw @ dw
        self._blocks.append(_ImageBlock(image_id, labels, T @ QtA, T @ Qtd, T @ T.T, flag, int(dw.size)))
        self._ids.add(image_id)
        if self.keep_design:
            self._designs.append(design)

    def __iadd__(self, other):
        """Merge another accumulator, whose images are appended after this one's."""
        if not isinstance(other, SceneAccumulator):
            return NotImplemented
        if other.n_grid != self.n_grid or other.keep_design != self.keep_design:
            raise ValueError("Can only merge accumulators with the same n_grid and keep_design.")
        same_reg = (self.regulariser is None) == (other.regulariser is None)
        if not same_reg or (self.regulariser is not None
                            and not np.array_equal(self.regulariser, other.regulariser)):
            raise ValueError("Can only merge accumulators with the same regulariser.")
        if self._ids & other._ids:
            raise ValueError("Both accumulators contain the same image_id. Pass a unique image_id to add_image.")
        self._shapes.update({self.n_images + i: shape for i, shape in other._shapes.items()})
        self._S += other._S
        self._r += other._r
        self._diag += other._diag
        self._dd += other._dd
        self._blocks += other._blocks
        self._ids |= other._ids
        self._designs += other._designs
        return self

    def solve(self, rcond=None, cov_label="sn", weak_inflation=1e4):
        """Solve for the scene and all local parameters. The accumulator is unchanged and can still be added to.

        Parameters
        ----------
        rcond: eigenvalues of the scaled S below rcond * (largest) are dropped. Default max(1e-12, 10 G eps),
            just above the rounding error in S.
        cov_label: label of the local parameter for which the full covariance across images is computed.
        weak_inflation: variance ratio above which FLAG_WEAK is set, see the module docstring.

        Returns
        -------
        SceneSolution
        """
        G = self.n_grid
        eps = np.finfo(np.float64).eps
        rcond = max(1e-12, 10 * G * eps) if rcond is None else rcond

        diag = self._diag.copy()
        S = np.triu(self._S)
        S += np.triu(S, 1).T
        S_data = S
        if self.regulariser is not None:
            S = S + self.regulariser
            diag += np.diag(self.regulariser)
        max_diag = diag.max() if G > 0 else 0.0

        if max_diag > 0:
            inv_scale = 1 / np.sqrt(np.maximum(diag, _SCALE_FLOOR * max_diag))
            lam, U = scipy.linalg.eigh(S * inv_scale[:, None] * inv_scale, overwrite_a=True, check_finite=True,
                                       driver="evd")
            keep = lam > rcond * lam[-1]
            U *= inv_scale[:, None]  # Columns are now directions in the original grid parameters.
        else:
            lam, U, keep = np.zeros(G), np.eye(G), np.zeros(G, dtype=bool)
        lam_max = lam[-1] if G > 0 else 0.0
        kept = U[:, keep] / np.sqrt(lam[keep])  # S^+ = kept @ kept.T
        null = U[:, ~keep]
        if max_diag > 0:
            null_lam = np.maximum(np.abs(lam[~keep]), max(G, 10) * eps * lam_max)
        else:
            # No image sees the grid at all, so the dropped directions do not affect any parameter either.
            null_lam = np.ones(G)

        grid = kept @ (kept.T @ self._r)

        # Local parameters.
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
            P = np.array([self._blocks[i].P[j] for i, j in where]).reshape(len(where), G)
            hinv = np.array([self._blocks[i].hinv[j, j] for i, j in where])
            flag = np.array([self._blocks[i].flag[j] for i, j in where])
            value = np.array([theta[i][j] for i, j in where])

            X = P @ kept
            Y = (P @ null) / np.sqrt(null_lam)
            var_kept = hinv + np.einsum("ij,ij->i", X, X)
            var_null = np.einsum("ij,ij->i", Y, Y)
            flag = np.where((var_null > var_kept) & (flag == FLAG_OK), FLAG_UNIDENTIFIABLE, flag)
            var = var_kept + var_null
            flag = np.where((flag == FLAG_OK) & (var > weak_inflation * hinv), FLAG_WEAK, flag)
            bad = (flag & (FLAG_UNIDENTIFIABLE | FLAG_NO_DATA)) != 0
            var[bad] = np.inf
            params[label] = LocalParameter(np.array([i for i, _ in where]), value, np.sqrt(var), flag)

            sigma_dropped[label] = np.sqrt(var_null)

            # Number of independent dropped directions this kind of parameter is degenerate with.
            coupled = Y[var_null > var_kept]
            null_coupling_rank[label] = int(np.linalg.matrix_rank(coupled)) if coupled.size > 0 else 0

            if label == cov_label:
                cov = X @ X.T + Y @ Y.T
                cov[bad, :] = 0
                cov[:, bad] = 0
                cov[np.diag_indices_from(cov)] = var
        if cov is None:
            cov = np.zeros((0, 0))

        diagnostics = {
            "n_grid": G,
            "rank": int(keep.sum()),
            "n_dropped": int(G - keep.sum()),
            "n_grid_unseen": int(np.sum(diag == 0)),
            # Per kind of local parameter: how many dropped directions it is degenerate with, and the part of each
            # parameter's sigma that comes from the dropped directions.
            "null_coupling_rank": null_coupling_rank,
            "sigma_dropped": sigma_dropped,
            "rcond": float(rcond),
            # Of the scaled S restricted to the retained directions. S is a normal matrix, so this is the square
            # of the condition number of the corresponding design matrix.
            "condition_number": float(lam_max / lam[keep].min()) if keep.any() else np.nan,
            "regularised": self.regulariser is not None,
            "null_space_handling": ("none needed" if keep.all() else
                                    "dropped directions set to zero (minimum norm in scaled grid parameters)"),
            "n_flagged": {label: int(np.sum(p.flag != FLAG_OK)) for label, p in params.items()},
        }
        chi2_total = float(self._dd - 2 * grid @ self._r + grid @ S_data @ grid)
        solution = SceneSolution(grid=grid, theta=theta, params=params, cov=cov, cov_label=cov_label,
                                 null_basis=null, grid_cov_factor=kept, diagnostics=diagnostics,
                                 image_ids=[b.image_id for b in self._blocks],
                                 labels=[b.labels for b in self._blocks],
                                 npix=np.array([b.npix for b in self._blocks], dtype=int), chi2_total=chi2_total)
        solution.penalty = 0.0 if self.regulariser is None else float(grid @ self.regulariser @ grid)
        solution._shapes = dict(self._shapes)
        solution._first_P = {i: self._blocks[i].P[0] for i in self._shapes}
        for i, (Aw, Lw, dw) in enumerate(self._designs):
            solution.chi2_per_image[i] = np.sum((dw - Aw @ grid - Lw @ theta[i])**2)
        return solution


class SceneSolution:
    """Output of SceneAccumulator.solve. Images are in the order in which they were added.

    Attributes
    ----------
    grid: (G,) array, static scene amplitudes.
    theta: list of (k_i,) arrays, each image's local parameters in the order of its labels.
    params: dict of label -> LocalParameter(image, value, sigma, flag).
    flux, flux_sigma, flux_flag, flux_image: the entries of params[cov_label], empty if there is none.
    flux_cov: full covariance of ``flux`` across images. Inf on the diagonal and 0 elsewhere for the
        parameters the data do not determine.
    npix_per_image: number of pixels used.
    chi2_per_image: weighted sum of squared residuals over those pixels, without any regulariser penalty. NaN
        until evaluate_image has been called for the image, unless the accumulator had keep_design=True.
    chi2_total: the same summed over all images. Always available, but computed as a difference of large
        numbers: its absolute error is about eps times the weighted sum of squares of the data.
    penalty: a^T R a. chi2_total + penalty is the minimum of the objective.
    null_basis: (G, n_dropped) array. Adding any combination of its columns to ``grid`` (and refitting theta) fits
        the data equally well.
    diagnostics: dict, see SceneAccumulator.solve.
    """

    def __init__(self, grid, theta, params, cov, cov_label, null_basis, grid_cov_factor, diagnostics, image_ids,
                 labels, npix, chi2_total):
        self.grid = grid
        self.theta = theta
        self.params = params
        self.flux_cov = cov
        self.null_basis = null_basis
        self._grid_cov_factor = grid_cov_factor
        self.diagnostics = diagnostics
        self.image_ids = image_ids
        self.labels = labels
        self.npix_per_image = npix
        self.chi2_per_image = np.full(len(image_ids), np.nan)
        self.chi2_total = chi2_total
        empty = LocalParameter(np.zeros(0, dtype=int), np.zeros(0), np.zeros(0), np.zeros(0, dtype=int))
        self.flux_image, self.flux, self.flux_sigma, self.flux_flag = params.get(cov_label, empty)

    def shape_terms(self):
        """Marginal normal equations of the shared shape parameters q, see the module docstring.

        Returns
        -------
        fisher: (m, m) array F
        gradient: (m,) array g. The objective's derivative with respect to q is -2 g.
        rate: (n, m) array, d theta[0] / dq for the images added with a shape_derivative, in the order added
        Everything is evaluated at the fitted theta[0] of this solution.
        """
        if not self._shapes:
            raise ValueError("No image was added with a shape_derivative.")
        images = sorted(self._shapes)
        value = {i: self.theta[i][0] for i in images}
        blocks = [self._shapes[i] for i in images]
        B = sum(value[i] * b.AtK for i, b in zip(images, blocks))
        half = self._grid_cov_factor.T @ B  # S^+ = factor @ factor.T
        fisher = sum(value[i]**2 * b.KtK for i, b in zip(images, blocks)) - half.T @ half
        gradient = sum(value[i] * (b.Ktd - b.AtK.T @ self.grid) for i, b in zip(images, blocks))
        SB = self._grid_cov_factor @ half
        rate = np.array([self._first_P[i] @ SB - value[i] * b.tK for i, b in zip(images, blocks)])
        return (fisher + fisher.T) / 2, gradient, rate

    def scene_rate(self):
        """(G, m) array: change of the grid amplitudes per unit of the shape parameters, with everything refitted."""
        if not self._shapes:
            raise ValueError("No image was added with a shape_derivative.")
        B = sum(self.theta[i][0] * shape.AtK for i, shape in self._shapes.items())
        return -self._grid_cov_factor @ (self._grid_cov_factor.T @ B)

    def shape_information(self):
        """(n, m, m) array: each image's own contribution theta[0]^2 K^T M K to the fisher matrix of shape_terms.

        Their sum exceeds that matrix by what the static scene absorbs.
        """
        images = sorted(self._shapes)
        return np.array([self.theta[i][0]**2 * self._shapes[i].KtK for i in images])

    def grid_covariance(self):
        """Covariance of the grid amplitudes within the retained directions (dropped ones count as fixed)."""
        return self._grid_cov_factor @ self._grid_cov_factor.T

    def image_model(self, i, A, L=None, exclude=()):
        """Model for all rows of (A, L) of image i, leaving out the local columns whose label is in exclude."""
        model = np.asarray(A) @ self.grid
        for j, label in enumerate(self.labels[i]):
            if label not in exclude:
                model = model + np.asarray(L)[:, j] * self.theta[i][j]
        return model

    def evaluate_image(self, i, A, L, d, w):
        """Return image_model(i, A, L) and record the image's chi-square in chi2_per_image."""
        model = self.image_model(i, A, L)
        d = np.asarray(d, dtype=np.float64).ravel()
        w = np.asarray(w, dtype=np.float64).ravel()
        use = _used_rows(d, w)
        self.chi2_per_image[i] = np.sum(w[use] * (d[use] - model[use])**2)
        return model


def second_difference_operator(x, y, spacing=None):
    """Second differences along both axes of a regular grid.

    Parameters
    ----------
    x, y: arrays of grid point coordinates, in any order, on a regular lattice aligned with the axes (for campari
        grids use pixel coordinates in the image the grid was defined on, not ra and dec). Points may be missing.
    spacing: lattice spacing. Default: the smallest separation between distinct x or y values.

    Returns
    -------
    D: sparse (n_triples, G) matrix. Each row is a[left] - 2 a[centre] + a[right] for three consecutive points.
       It annihilates scenes that are linear in x and y (in particular constants), so it does not fight the sky.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if spacing is None:
        steps = np.concatenate([np.diff(np.unique(x)), np.diff(np.unique(y))])
        # Coordinates that came through a WCS differ by rounding within one row, so ignore tiny steps.
        steps = steps[steps > 1e-3 * steps.max()] if steps.size > 0 else np.ones(1)
        spacing = steps.min()
    fx, fy = (x - x.min()) / spacing, (y - y.min()) / spacing
    ix, iy = np.rint(fx).astype(int), np.rint(fy).astype(int)
    if max(np.abs(fx - ix).max(), np.abs(fy - iy).max()) > 0.01:
        raise ValueError("The grid points are not on a regular lattice aligned with the x and y axes.")
    index = {point: n for n, point in enumerate(zip(ix.tolist(), iy.tolist()))}
    if len(index) != x.size:
        raise ValueError("Several grid points fall on the same lattice position.")

    triples = []
    for (px, py), centre in index.items():
        for dx, dy in ((1, 0), (0, 1)):
            left, right = index.get((px - dx, py - dy)), index.get((px + dx, py + dy))
            if left is not None and right is not None:
                triples.append((left, centre, right))
    triples = np.array(triples, dtype=int).reshape(-1, 3)
    rows = np.repeat(np.arange(len(triples)), 3)
    vals = np.tile([1.0, -2.0, 1.0], len(triples))
    return scipy.sparse.csr_matrix((vals, (rows, triples.ravel())), shape=(len(triples), x.size))


def smoothness_regulariser(x, y, strength, spacing=None):
    """R = strength * D^T D as a dense array, with D from second_difference_operator.

    strength is an inverse variance: 1 / strength is the prior variance of each second difference, in the units of the
    grid amplitudes squared.
    """
    D = second_difference_operator(x, y, spacing=spacing)
    return strength * (D.T @ D).toarray()
