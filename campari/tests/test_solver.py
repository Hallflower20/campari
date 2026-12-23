"""Tests of campari.solver. Pure numpy: no images, databases or snappl needed."""

import pathlib

import numpy as np
import pytest

from campari.solver import (FLAG_NO_DATA, FLAG_OK, FLAG_UNIDENTIFIABLE, FLAG_WEAK, SceneAccumulator,
                            second_difference_operator, smoothness_regulariser)

PREBUILT = pathlib.Path(__file__).parent / "testdata/prebuilt_models"


# Helpers #############################################################################################


def accumulate(problem, n_grid, **kwargs):
    acc = SceneAccumulator(n_grid, keep_design=True, **kwargs)
    for A, L, d, w, labels in problem:
        acc.add_image(A, L, d, w, labels)
    return acc


def dense_solve(problem, n_grid, regulariser=None):
    """Stack the whole weighted system and solve it. Returns grid, list of theta, and the full covariance with the
    local parameters in image order after the grid."""
    n_local = sum(L.shape[1] for _, L, _, _, _ in problem)
    rows, rhs = [], []
    col = n_grid
    for A, L, d, w, _ in problem:
        row = np.zeros((d.size, n_grid + n_local))
        row[:, :n_grid] = A
        row[:, col:col + L.shape[1]] = L
        col += L.shape[1]
        rows.append(row * np.sqrt(w)[:, None])
        rhs.append(np.where(w > 0, d, 0) * np.sqrt(w))
    if regulariser is not None:
        lam, vec = np.linalg.eigh(regulariser)
        root = np.zeros((n_grid, n_grid + n_local))
        root[:, :n_grid] = (vec * np.sqrt(np.clip(lam, 0, None))).T
        rows.append(root)
        rhs.append(np.zeros(n_grid))
    M, b = np.vstack(rows), np.concatenate(rhs)
    # Column scaling, so that the reference itself is accurate when units differ widely.
    norm = np.linalg.norm(M, axis=0)
    x, _, rank, _ = np.linalg.lstsq(M / norm, b, rcond=None)
    assert rank == M.shape[1], "The reference problem is meant to have full rank."
    cov = np.linalg.inv((M / norm).T @ (M / norm)) / np.outer(norm, norm)
    theta, col = [], n_grid
    for _, L, _, _, _ in problem:
        theta.append((x / norm)[col:col + L.shape[1]])
        col += L.shape[1]
    return (x / norm)[:n_grid], theta, cov


def local_columns(problem, label, n_grid):
    """Column numbers of a kind of local parameter in the dense system."""
    cols, col = [], n_grid
    for _, L, _, _, labels in problem:
        cols += [col + j for j, lab in enumerate(labels) if lab == label]
        col += L.shape[1]
    return np.array(cols)


def random_problem(rng, n_grid=25, n_images=30, npix=60):
    """Random design with every combination of local columns, zero weights, and very uneven images."""
    a_true = rng.normal(size=n_grid) * 100
    problem = []
    for i in range(n_images):
        A = rng.normal(size=(npix, n_grid))
        sn, sky = rng.random(size=npix), np.ones(npix)
        columns, labels = [([], ()), ([sn], ("sn",)), ([sky], ("sky",)), ([sn, sky], ("sn", "sky"))][i % 4]
        scale = 10**rng.uniform(-1, 1)      # flux scale (zeropoint) of the image's local parameters
        L = np.array(columns).reshape(-1, npix).T * scale
        w = 10**rng.uniform(-3, 3) * rng.uniform(0.5, 2, size=npix)
        w[rng.random(npix) < 0.3] = 0
        d = A @ a_true + L @ rng.normal(size=L.shape[1]) * 50 + rng.normal(size=npix)
        problem.append((A, L, d, w, labels))
    return problem


def gaussian_scene(rng, n_images=12, n_sn=5, size=21, spacing=1.0, half=6, sky=True, sigma=(1.6, 2.4), cutoff=8,
                   detection_only=False):
    """A miniature ground-based problem: gaussian PSFs of varying width, dithers, and a regular grid finer than the
    PSF. The last n_sn images contain the transient."""
    yy, xx = np.mgrid[:size, :size] - size // 2
    xx, yy = xx.ravel(), yy.ravel()
    g = np.arange(-half, half + 1) * spacing
    gx, gy = [c.ravel() for c in np.meshgrid(g, g)]
    galaxy = 300 * np.exp(-((gx - 1.5)**2 + (gy + 1)**2) / (2 * 2.5**2))
    problem, truth = [], []
    for i in range(n_images):
        s = rng.uniform(*sigma)
        dx, dy = rng.uniform(-0.5, 0.5, size=2)

        def psf(x0, y0):
            r2 = (xx[:, None] - x0 - dx)**2 + (yy[:, None] - y0 - dy)**2
            return np.exp(-r2 / (2 * s**2)) / (2 * np.pi * s**2)

        A = psf(gx, gy)
        has_sn = detection_only or i >= n_images - n_sn
        flux, sky_level = rng.uniform(100, 1000), rng.normal() * 10
        L = np.hstack([psf(np.array([0.3]), np.array([-0.2]))] * has_sn + [np.ones((size**2, 1))] * sky)
        labels = ("sn",) * has_sn + ("sky",) * sky
        theta = np.array([flux] * has_sn + [sky_level] * sky)
        w = np.where(np.hypot(xx, yy) < cutoff, rng.uniform(0.5, 2), 0.0)
        d = A @ galaxy + L @ theta + rng.normal(size=size**2) / np.sqrt(np.where(w > 0, w, 1))
        problem.append((A, L, d, w, labels))
        if has_sn:
            truth.append(flux)
    return problem, (gx, gy), np.array(truth)


# Agreement with a dense solve ########################################################################


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("regularised", [False, True])
def test_matches_dense(seed, regularised):
    rng = np.random.default_rng(seed)
    n_grid = 25
    problem = random_problem(rng, n_grid)
    root = rng.normal(size=(10, n_grid))
    reg = root.T @ root if regularised else None
    sol = accumulate(problem, n_grid, regulariser=reg).solve()
    grid, theta, cov = dense_solve(problem, n_grid, reg)

    np.testing.assert_allclose(sol.grid, grid, rtol=1e-10)
    np.testing.assert_allclose(np.concatenate(sol.theta), np.concatenate(theta), rtol=1e-9)
    sn, sky = [local_columns(problem, lab, n_grid) for lab in ("sn", "sky")]
    scale = np.sqrt(np.outer(np.diag(cov)[sn], np.diag(cov)[sn]))
    np.testing.assert_allclose(sol.flux_cov / scale, cov[np.ix_(sn, sn)] / scale, atol=1e-11)
    np.testing.assert_allclose(sol.flux_sigma, np.sqrt(np.diag(cov)[sn]), rtol=1e-11)
    np.testing.assert_allclose(sol.params["sky"].sigma, np.sqrt(np.diag(cov)[sky]), rtol=1e-11)
    np.testing.assert_allclose(sol.grid_covariance(), cov[:n_grid, :n_grid], rtol=1e-8,
                               atol=1e-11 * np.abs(cov[:n_grid, :n_grid]).max())

    assert sol.diagnostics["rank"] == n_grid
    assert np.all(sol.flux_flag == FLAG_OK)
    chi2 = [np.sum(w * (d - A @ grid - L @ th)**2) for (A, L, d, w, _), th in zip(problem, theta)]
    np.testing.assert_allclose(sol.chi2_per_image, chi2, rtol=1e-9)
    np.testing.assert_allclose(sol.chi2_total, np.sum(chi2), rtol=1e-6)
    np.testing.assert_array_equal(sol.npix_per_image, [np.sum(w > 0) for _, _, _, w, _ in problem])


@pytest.mark.parametrize("name", ["psf_matrix_gaussian_123_13_images.npy",
                                  "psf_matrix_gaussian_123_38_images36_points.npy",
                                  "psf_matrix_gaussian_rotated_75images_36points.npy"])
def test_matches_dense_on_campari_design_matrix(name):
    """A real campari design: all images stacked, 19 x 19 pixels each, one column per grid point."""
    matrix = np.load(PREBUILT / name)
    npix, n_grid = 19**2, matrix.shape[1]
    n_images = matrix.shape[0] // npix
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:19, :19] - 9
    sn = np.exp(-(xx**2 + yy**2) / 2).ravel() / (2 * np.pi)
    problem = []
    for i in range(n_images):
        A = matrix[i * npix:(i + 1) * npix]
        has_sn = i >= n_images // 2
        L = np.stack([sn] * has_sn + [np.ones(npix)], axis=1)
        w = np.where(np.hypot(xx, yy).ravel() <= 8, 10**rng.uniform(-1, 1), 0)
        d = A @ np.full(n_grid, 500.0) + L @ np.full(L.shape[1], 1000.0) + rng.normal(size=npix)
        problem.append((A, L, d, w, ("sn",) * has_sn + ("sky",)))
    sol = accumulate(problem, n_grid).solve()
    _, theta, cov = dense_solve(problem, n_grid)
    cols = local_columns(problem, "sn", n_grid)
    flux = np.concatenate([th[:1] for th, p in zip(theta, problem) if "sn" in p[4]])
    np.testing.assert_allclose(sol.flux, flux, rtol=1e-9)
    np.testing.assert_allclose(sol.flux_cov, cov[np.ix_(cols, cols)], rtol=1e-8)
    assert np.all(sol.flux_flag == FLAG_OK)


def test_no_grid():
    """With no static scene, each image is an independent PSF fit."""
    rng = np.random.default_rng(0)
    problem = [(np.empty((50, 0)), rng.random((50, 1)), rng.normal(size=50), rng.random(50), ("sn",))
               for _ in range(4)]
    sol = accumulate(problem, 0).solve()
    hinv = np.array([1 / np.sum(L[:, 0]**2 * w) for _, L, _, w, _ in problem])
    np.testing.assert_allclose(sol.flux, [h * np.sum(L[:, 0] * w * d) for h, (_, L, d, w, _) in zip(hinv, problem)])
    np.testing.assert_allclose(sol.flux_cov, np.diag(hinv))


def test_merge_and_reproducibility():
    problem = random_problem(np.random.default_rng(3))
    whole = accumulate(problem, 25).solve()
    again = accumulate(problem, 25).solve()
    np.testing.assert_array_equal(whole.flux, again.flux)
    np.testing.assert_array_equal(whole.flux_cov, again.flux_cov)

    parts = []
    for start in (0, 7, 20):
        part = SceneAccumulator(25)
        stop = {0: 7, 7: 20, 20: 30}[start]
        for i in range(start, stop):
            A, L, d, w, labels = problem[i]
            part.add_image(A, L, d, w, labels, image_id=i)
        parts.append(part)
    total = parts[0]
    total += parts[1]
    total += parts[2]
    merged = total.solve()
    assert merged.image_ids == list(range(30))
    np.testing.assert_allclose(merged.flux, whole.flux, rtol=1e-10)
    np.testing.assert_allclose(np.diag(merged.flux_cov), np.diag(whole.flux_cov), rtol=1e-11)
    with pytest.raises(ValueError, match="same image_id"):
        total += parts[1]


def test_evaluate_image_and_models():
    """The second pass gives the same chi-square as keeping the designs, and models with parts left out."""
    problem = random_problem(np.random.default_rng(4))
    reference = accumulate(problem, 25).solve()
    acc = SceneAccumulator(25)
    for A, L, d, w, labels in problem:
        acc.add_image(A, L, d, w, labels)
    sol = acc.solve()
    assert np.all(np.isnan(sol.chi2_per_image))
    for i, (A, L, d, w, labels) in enumerate(problem):
        model = sol.evaluate_image(i, A, L, d, w)
        np.testing.assert_allclose(model, A @ sol.grid + L @ sol.theta[i], rtol=1e-10)
        np.testing.assert_allclose(sol.image_model(i, A, L, exclude=("sn", "sky")), A @ sol.grid)
    np.testing.assert_allclose(sol.chi2_per_image, reference.chi2_per_image, rtol=1e-10)


def test_inputs():
    rng = np.random.default_rng(5)
    A, L, d, w, labels = random_problem(rng)[3]
    originals = [x.copy() for x in (A, L, d, w)]
    reference = SceneAccumulator(25)
    reference.add_image(A, L, d, w, labels)
    for x, original in zip((A, L, d, w), originals):
        np.testing.assert_array_equal(x, original)

    # NaN data is the same as zero weight, and model values are irrelevant where the weight is zero.
    use = np.flatnonzero(w > 0)
    d_nan, w_zero, A_nan = d.copy(), w.copy(), A.copy()
    d_nan[use[0]] = np.nan
    w_zero[use[0]] = 0
    A_nan[use[0]] = np.nan
    one, two = SceneAccumulator(25), SceneAccumulator(25)
    one.add_image(A_nan, L, d_nan, w, labels)
    two.add_image(A, L, d, w_zero, labels)
    np.testing.assert_array_equal(one._S, two._S)
    np.testing.assert_array_equal(one._r, two._r)

    acc = SceneAccumulator(25)
    with pytest.raises(ValueError, match="Non-finite model"):
        acc.add_image(A_nan, L, d, w, labels)
    with pytest.raises(ValueError, match="non-negative"):
        acc.add_image(A, L, d, -w, labels)
    with pytest.raises(ValueError, match="distinct label"):
        acc.add_image(A, L, d, w, ("sn", "sn"))
    with pytest.raises(ValueError, match="Inconsistent shapes"):
        acc.add_image(A[:, 1:], L, d, w, labels)
    # A rejected image leaves nothing behind.
    assert acc.n_images == 0 and not acc._S.any()


# Rank deficiency #####################################################################################


def test_unconstrained_grid_directions():
    """(a) Grid points that nothing sees, and duplicated ones, change neither fluxes nor errors."""
    rng = np.random.default_rng(6)
    problem = random_problem(rng)
    reference = accumulate(problem, 25).solve()
    padded = []
    for A, L, d, w, labels in problem:
        unseen = np.where(w[:, None] > 0, 0, 1.0) * np.ones((1, 3))  # Only nonzero where the weight is zero.
        padded.append((np.hstack([A, unseen, A[:, :2]]), L, d, w, labels))
    sol = accumulate(padded, 30).solve()
    assert sol.diagnostics["rank"] == 25
    assert sol.diagnostics["n_grid_unseen"] == 3
    np.testing.assert_allclose(sol.grid[25:28], 0, atol=1e-9)
    np.testing.assert_allclose(sol.flux, reference.flux, rtol=1e-9)
    np.testing.assert_allclose(sol.flux_sigma, reference.flux_sigma, rtol=1e-10)
    assert np.all(sol.flux_flag == FLAG_OK)


def test_exact_null_space_choice_does_not_matter():
    """(a) With exactly degenerate grid points, fluxes are the same whichever member of the family of scenes is used."""
    rng = np.random.default_rng(6)
    problem = [(np.hstack([A, A[:, :5] @ np.ones((5, 2))]), L, d, w, labels)
               for A, L, d, w, labels in random_problem(rng)]
    sol = accumulate(problem, 27).solve()
    assert sol.null_basis.shape == (27, 2)
    # Another scaling of the grid parameters picks a different minimum norm solution. So does a ridge.
    factors = 10**rng.uniform(-1, 1, size=27)
    acc = accumulate([(A * factors, L, d, w, lab) for A, L, d, w, lab in problem], 27)
    acc._diag[:] = acc._diag.max()  # Defeat the solver's own scaling, which would undo ours.
    rescaled = acc.solve()
    assert np.abs(rescaled.grid * factors - sol.grid).max() > 1e-2 * np.abs(sol.grid).max()
    np.testing.assert_allclose(rescaled.flux, sol.flux, rtol=1e-8)
    np.testing.assert_allclose(rescaled.flux_sigma, sol.flux_sigma, rtol=1e-9)

    # Move along the null space by as much as the scene itself, and refit the local parameters.
    step = sol.null_basis @ rng.normal(size=2)
    step *= np.linalg.norm(sol.grid) / np.linalg.norm(step)
    for (A, L, d, w, _), theta in zip(problem, sol.theta):
        root = np.sqrt(w)
        refit = np.linalg.lstsq(L * root[:, None], (d - A @ (sol.grid + step)) * root, rcond=None)[0]
        np.testing.assert_allclose(refit, theta, rtol=1e-8)


@pytest.mark.parametrize("seed", [7, 20, 21])
def test_realistic_psf_suppressed_modes(seed):
    """(a) A realistic scene has a continuum of ever worse measured grid modes. Where it is cut must only matter at the
    level of the variance those modes carry."""
    problem, _, truth = gaussian_scene(np.random.default_rng(seed), spacing=0.7, half=9)
    G = problem[0][0].shape[1]
    sol = accumulate(problem, G).solve()
    assert sol.diagnostics["n_dropped"] > 50
    assert np.all(sol.flux_flag == FLAG_OK)
    assert np.all(sol.diagnostics["sigma_dropped"]["sn"] < 0.1 * sol.flux_sigma)
    pull = (sol.flux - truth) @ np.linalg.solve(sol.flux_cov, sol.flux - truth)
    assert pull < 20.5  # chi-square with 5 degrees of freedom, p = 0.001

    others = [accumulate(problem, G).solve(rcond=1e-10), accumulate(problem, G).solve(rcond=1e-14),
              accumulate(problem, G, regulariser=1e-11 * np.eye(G)).solve()]
    for other in others:
        assert np.abs((other.flux - sol.flux) / sol.flux_sigma).max() < 0.15
        np.testing.assert_allclose(other.flux_sigma, sol.flux_sigma, rtol=0.01)


def test_sky_gauge():
    """(b) If the grid can make an exact constant, the skies are undetermined but the fluxes are not."""
    rng = np.random.default_rng(9)
    problem = random_problem(rng)
    with_sky = []
    for A, L, d, w, labels in problem:
        npix = d.size
        if "sky" not in labels:
            L, labels = np.hstack([L, np.ones((npix, 1))]), labels + ("sky",)
        A = A - A.mean(axis=1, keepdims=True) + 0.1
        with_sky.append((A, L, d, w, labels))
    # Each row of A now sums to the same number, so a uniform grid is a constant sky.
    sol = accumulate(with_sky, 25).solve()
    assert sol.diagnostics["rank"] == 24
    assert sol.diagnostics["null_coupling_rank"] == {"sn": 0, "sky": 1}
    assert np.all(sol.params["sky"].flag == FLAG_UNIDENTIFIABLE)
    assert np.all(np.isinf(sol.params["sky"].sigma))
    assert np.all(sol.flux_flag == FLAG_OK)

    # Fix the gauge by hand instead: removing one grid point makes the problem full rank.
    fixed = [(A[:, 1:], L, d, w, labels) for A, L, d, w, labels in with_sky]
    _, theta, cov = dense_solve(fixed, 24)
    cols = local_columns(fixed, "sn", 24)
    flux = [th[lab.index("sn")] for th, (_, _, _, _, lab) in zip(theta, fixed) if "sn" in lab]
    np.testing.assert_allclose(sol.flux, flux, rtol=1e-9)
    np.testing.assert_allclose(sol.flux_sigma, np.sqrt(np.diag(cov)[cols]), rtol=1e-9)


@pytest.mark.parametrize("sky", [False, True])
def test_no_template_images(sky):
    """(c) Without SN-free images, a grid that can mimic the SN leaves every flux undetermined."""
    problem, _, _ = gaussian_scene(np.random.default_rng(10), detection_only=True, sky=sky)
    sol = accumulate(problem, problem[0][0].shape[1]).solve()
    known_scene = np.array([1 / np.sum(L[:, 0]**2 * w) for _, L, _, w, _ in problem])
    assert np.all(sol.flux_flag != FLAG_OK)
    assert np.all(sol.flux_sigma**2 > 1e4 * known_scene)

    # The exact version: the SN sits on a grid point.
    exact = [(np.hstack([A, L[:, :1]]), L, d, w, labels) for A, L, d, w, labels in problem]
    sol = accumulate(exact, exact[0][0].shape[1]).solve()
    assert np.all(sol.flux_flag == FLAG_UNIDENTIFIABLE)
    assert np.all(np.isinf(sol.flux_sigma))
    assert np.all(sol.flux_cov[~np.eye(len(exact), dtype=bool)] == 0)


def test_template_missing_under_one_sn():
    """(c) Two separate patches of sky, of which only one has a template. Only the other SN is lost."""
    rng = np.random.default_rng(11)
    npix = 40
    design = rng.normal(size=(npix, 6))
    zero = np.zeros_like(design)
    sn = design[:, :1]  # The transient coincides with a grid point.
    ones = np.ones(npix)
    problem = [(np.hstack([design, zero]), np.empty((npix, 0)), rng.normal(size=npix), ones, ()),
               (np.hstack([design, zero]), sn, rng.normal(size=npix), ones, ("sn",)),
               (np.hstack([zero, design]), sn, rng.normal(size=npix), ones, ("sn",))]
    sol = accumulate(problem, 12).solve()
    np.testing.assert_array_equal(sol.flux_flag, [FLAG_OK, FLAG_UNIDENTIFIABLE])
    assert np.isinf(sol.flux_sigma[1])
    good = [(A[:, :6], L, d, w, lab) for A, L, d, w, lab in problem[:2]]
    _, theta, cov = dense_solve(good, 6)
    np.testing.assert_allclose(sol.flux[0], theta[1][0], rtol=1e-9)
    np.testing.assert_allclose(sol.flux_sigma[0], np.sqrt(cov[6, 6]), rtol=1e-10)


def test_weak_flag():
    """(c) A template that is much shallower than the SN image gives a finite error, dominated by the template."""
    rng = np.random.default_rng(12)
    design = rng.normal(size=(40, 6))
    problem = [(design, np.empty((40, 0)), rng.normal(size=40), np.full(40, 1e-6), ()),
               (design, design[:, :1], rng.normal(size=40), np.ones(40), ("sn",))]
    sol = accumulate(problem, 6).solve()
    _, _, cov = dense_solve(problem, 6)
    np.testing.assert_array_equal(sol.flux_flag, [FLAG_WEAK])
    np.testing.assert_allclose(sol.flux_sigma, np.sqrt(cov[6, 6]), rtol=1e-6)


def test_singular_local_block():
    """(d) SN column without weighted pixels, linearly dependent local columns, and images with no pixels."""
    rng = np.random.default_rng(13)
    problem = random_problem(rng)
    reference = accumulate(problem, 25).solve()
    npix = problem[0][2].size

    A, _, d, w, _ = problem[0]  # An image with no local parameters.
    off_footprint = np.where(w > 0, 0, 1.0)[:, None]
    extra = [
        (problem[1][0], problem[1][1], problem[1][2], np.zeros(npix), ("sn",)),               # no pixels
        (rng.normal(size=(npix, 25)), np.ones((npix, 2)), d, w, ("sn", "sky")),               # degenerate pair
    ]
    replaced = [(A, off_footprint, d, w, ("sn",))] + problem[1:] + extra
    sol = accumulate(replaced, 25).solve()
    assert sol.flux_flag[0] == FLAG_NO_DATA and sol.flux[0] == 0
    assert sol.flux_flag[-2] == FLAG_NO_DATA and sol.flux[-2] == 0
    assert sol.flux_flag[-1] == FLAG_UNIDENTIFIABLE
    assert sol.params["sky"].flag[-1] == FLAG_UNIDENTIFIABLE
    assert np.all(np.isinf(sol.flux_sigma[[0, -2, -1]]))
    assert np.all(np.isfinite(sol.flux)) and np.all(np.isfinite(sol.flux_sigma[1:-2]))

    # Without the degenerate pair (which does constrain the grid a little) the other epochs are untouched.
    sol = accumulate(replaced[:-1], 25).solve()
    np.testing.assert_allclose(sol.flux[1:-1], reference.flux, rtol=1e-10)
    np.testing.assert_allclose(sol.flux_sigma[1:-1], reference.flux_sigma, rtol=1e-11)


def test_nothing_sees_the_grid():
    npix = 30
    L = np.random.default_rng(14).random((npix, 1))
    acc = SceneAccumulator(4)
    acc.add_image(np.zeros((npix, 4)), L, 3 * L[:, 0], np.ones(npix), ("sn",))
    sol = acc.solve()
    np.testing.assert_allclose(sol.flux, 3)
    np.testing.assert_allclose(sol.flux_sigma, 1 / np.linalg.norm(L))
    assert sol.diagnostics["rank"] == 0


# Regulariser #########################################################################################


def test_second_difference_operator():
    x, y = [c.ravel() for c in np.meshgrid(np.arange(5) * 0.75, np.arange(4) * 0.75)]
    order = np.random.default_rng(15).permutation(x.size)
    x, y = x[order] + 3.1, y[order] - 7.0
    D = second_difference_operator(x, y)
    assert D.shape == (3 * 4 + 2 * 5, 20)
    np.testing.assert_allclose(D @ (2 + 3 * x - y), 0, atol=1e-12)
    np.testing.assert_allclose(D @ (x**2), np.where(np.abs(D @ x**2) > 0.1, 2 * 0.75**2, 0), atol=1e-12)
    np.testing.assert_allclose(smoothness_regulariser(x, y, 5.0), 5 * (D.T @ D).toarray())

    missing = second_difference_operator(np.delete(x, 0), np.delete(y, 0))
    assert missing.shape[1] == 19 and missing.shape[0] < D.shape[0]
    with pytest.raises(ValueError, match="regular lattice"):
        second_difference_operator(x + 0.3 * y, y, spacing=0.75)


def test_smoothness_regulariser_leaves_fewer_free_directions():
    """The posterior covariance can only be smaller than the unregularised one."""
    problem, (gx, gy), _ = gaussian_scene(np.random.default_rng(16))
    free = accumulate(problem, gx.size).solve()
    smooth = accumulate(problem, gx.size, regulariser=smoothness_regulariser(gx, gy, 1e-4)).solve()
    assert smooth.diagnostics["regularised"]
    assert smooth.diagnostics["rank"] > free.diagnostics["rank"]
    assert np.linalg.eigvalsh(free.flux_cov - smooth.flux_cov).min() > -1e-6 * np.trace(free.flux_cov)
    assert np.all(smooth.flux_sigma < free.flux_sigma)
