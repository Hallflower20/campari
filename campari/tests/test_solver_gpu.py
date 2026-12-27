"""Hardware-verified tests of campari.solver_gpu against campari.solver and dense solves."""

import subprocess
import sys

import numpy as np
import pytest

from campari.solver import (
    FLAG_NO_DATA,
    FLAG_OK,
    FLAG_UNIDENTIFIABLE,
    FLAG_WEAK,
    SceneAccumulator,
    smoothness_regulariser,
)
from campari.solver_gpu import (
    GpuSceneAccumulator,
    batch_evaluate_models_gpu,
    batch_times_grid_gpu,
    make_valid_slot_mask_gpu,
    pack_padded_rows_gpu,
)
from campari.tests.test_solver import (
    PREBUILT,
    accumulate as accumulate_cpu,
    dense_solve,
    gaussian_scene,
    local_columns,
    random_problem,
)


def _has_gpu():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="No CUDA GPU available")


# Helpers #############################################################################################


def accumulate_gpu(problem, n_grid, **kwargs):
    acc = GpuSceneAccumulator(n_grid, keep_design=True, **kwargs)
    for A, L, d, w, labels in problem:
        acc.add_image(A, L, d, w, labels)
    return acc


def assert_accumulators_close(gpu_acc, cpu_acc, *, rtol=1e-13):
    """Verify IEEE float64 machine-precision parity of reduced normal equations and blocks."""
    import cupy as cp

    assert gpu_acc.n_grid == cpu_acc.n_grid
    assert gpu_acc.n_images == cpu_acc.n_images

    S_cpu = np.triu(cpu_acc._S)
    S_cpu = S_cpu + np.triu(S_cpu, 1).T
    S_gpu = cp.asnumpy(gpu_acc._S_gpu)
    r_gpu = cp.asnumpy(gpu_acc._r_gpu)
    diag_gpu = cp.asnumpy(gpu_acc._diag_gpu)

    if cpu_acc.n_grid > 0:
        S_scale = max(float(np.abs(S_cpu).max()), 1.0)
        r_scale = max(float(np.abs(cpu_acc._r).max()), 1.0)
        d_scale = max(float(np.abs(cpu_acc._diag).max()), 1.0)
        np.testing.assert_allclose(S_gpu, S_cpu, rtol=rtol, atol=rtol * S_scale)
        np.testing.assert_allclose(r_gpu, cpu_acc._r, rtol=rtol, atol=rtol * r_scale)
        np.testing.assert_allclose(diag_gpu, cpu_acc._diag, rtol=rtol, atol=rtol * d_scale)
    np.testing.assert_allclose(gpu_acc._dd, cpu_acc._dd, rtol=rtol, atol=rtol * max(abs(cpu_acc._dd), 1.0))

    for bg, bc in zip(gpu_acc._blocks, cpu_acc._blocks):
        assert bg.image_id == bc.image_id
        assert bg.labels == bc.labels
        assert bg.npix == bc.npix
        np.testing.assert_array_equal(bg.flag, bc.flag)
        if bc.P.size > 0:
            np.testing.assert_allclose(bg.P, bc.P, rtol=rtol, atol=rtol * max(float(np.abs(bc.P).max()), 1.0))
        if bc.t.size > 0:
            np.testing.assert_allclose(bg.t, bc.t, rtol=rtol, atol=rtol * max(float(np.abs(bc.t).max()), 1.0))
        if bc.hinv.size > 0:
            np.testing.assert_allclose(
                bg.hinv, bc.hinv, rtol=rtol, atol=rtol * max(float(np.abs(bc.hinv).max()), 1.0)
            )

    assert set(gpu_acc._shapes) == set(cpu_acc._shapes)
    for idx, sc in cpu_acc._shapes.items():
        sg = gpu_acc._shapes[idx]
        for arr_g, arr_c in ((sg.AtK, sc.AtK), (sg.KtK, sc.KtK), (sg.Ktd, sc.Ktd), (sg.tK, sc.tK)):
            if arr_c.size > 0:
                np.testing.assert_allclose(
                    arr_g, arr_c, rtol=rtol, atol=rtol * max(float(np.abs(arr_c).max()), 1.0)
                )


def assert_solutions_close(
    gpu_sol,
    cpu_sol,
    *,
    rtol=1e-11,
    grid_rtol=None,
    flux_rtol=None,
    check_chi2_per_image=True,
):
    """Assert tight IEEE float64 parity between a GPU and CPU SceneSolution.

    When ``grid_rtol`` is None, defaults to ``rtol`` (or scales appropriately for severely
    ill-conditioned systems if passed explicitly).
    """
    if grid_rtol is None:
        grid_rtol = rtol
    if flux_rtol is None:
        flux_rtol = rtol

    assert gpu_sol.image_ids == cpu_sol.image_ids
    assert gpu_sol.labels == cpu_sol.labels
    np.testing.assert_array_equal(gpu_sol.npix_per_image, cpu_sol.npix_per_image)
    assert gpu_sol.diagnostics["n_grid"] == cpu_sol.diagnostics["n_grid"]
    assert gpu_sol.diagnostics["rank"] == cpu_sol.diagnostics["rank"]
    assert gpu_sol.diagnostics["n_dropped"] == cpu_sol.diagnostics["n_dropped"]
    assert gpu_sol.diagnostics["n_grid_unseen"] == cpu_sol.diagnostics["n_grid_unseen"]
    assert gpu_sol.diagnostics["null_coupling_rank"] == cpu_sol.diagnostics["null_coupling_rank"]
    assert gpu_sol.diagnostics["regularised"] == cpu_sol.diagnostics["regularised"]
    assert gpu_sol.diagnostics["n_flagged"] == cpu_sol.diagnostics["n_flagged"]

    grid_scale = max(float(np.abs(cpu_sol.grid).max()), 1.0) if cpu_sol.grid.size > 0 else 1.0
    np.testing.assert_allclose(gpu_sol.grid, cpu_sol.grid, rtol=grid_rtol, atol=grid_rtol * grid_scale)

    for th_g, th_c in zip(gpu_sol.theta, cpu_sol.theta):
        th_scale = max(float(np.abs(th_c).max()), 1.0) if th_c.size > 0 else 1.0
        np.testing.assert_allclose(th_g, th_c, rtol=flux_rtol, atol=flux_rtol * th_scale)

    assert set(gpu_sol.params) == set(cpu_sol.params)
    for label in cpu_sol.params:
        pg, pc = gpu_sol.params[label], cpu_sol.params[label]
        np.testing.assert_array_equal(pg.image, pc.image)
        np.testing.assert_array_equal(pg.flag, pc.flag)
        val_scale = max(float(np.abs(pc.value).max()), 1.0) if pc.value.size > 0 else 1.0
        np.testing.assert_allclose(pg.value, pc.value, rtol=flux_rtol, atol=flux_rtol * val_scale)
        fin = np.isfinite(pc.sigma)
        np.testing.assert_array_equal(np.isfinite(pg.sigma), fin)
        if np.any(fin):
            np.testing.assert_allclose(pg.sigma[fin], pc.sigma[fin], rtol=flux_rtol)

    np.testing.assert_array_equal(gpu_sol.flux_flag, cpu_sol.flux_flag)
    if cpu_sol.flux_cov.size > 0:
        fin_cov = np.isfinite(cpu_sol.flux_cov)
        np.testing.assert_array_equal(np.isfinite(gpu_sol.flux_cov), fin_cov)
        if np.any(fin_cov):
            cov_scale = max(float(np.abs(cpu_sol.flux_cov[fin_cov]).max()), 1.0)
            np.testing.assert_allclose(
                gpu_sol.flux_cov[fin_cov],
                cpu_sol.flux_cov[fin_cov],
                rtol=flux_rtol,
                atol=flux_rtol * cov_scale,
            )

    chi2_scale = max(abs(cpu_sol.chi2_total), 1.0)
    chi2_tol = max(1e-9, flux_rtol)
    np.testing.assert_allclose(gpu_sol.chi2_total, cpu_sol.chi2_total, rtol=chi2_tol, atol=chi2_tol * chi2_scale)
    np.testing.assert_allclose(gpu_sol.penalty, cpu_sol.penalty, rtol=max(rtol, grid_rtol), atol=1e-12)

    if check_chi2_per_image:
        nan_mask = np.isnan(cpu_sol.chi2_per_image)
        np.testing.assert_array_equal(np.isnan(gpu_sol.chi2_per_image), nan_mask)
        if np.any(~nan_mask):
            tol_c = max(1e-10, flux_rtol)
            np.testing.assert_allclose(
                gpu_sol.chi2_per_image[~nan_mask],
                cpu_sol.chi2_per_image[~nan_mask],
                rtol=tol_c,
                atol=tol_c,
            )


def _pack_batch_problem(problem, A_dtype=np.float64):
    """Pack a list of (A, L, d, w, labels) sharing the same labels into padded GPU tensors."""
    import cupy as cp

    B = len(problem)
    G = problem[0][0].shape[1]
    K = problem[0][1].shape[1]
    row_counts = np.array([d.size for _, _, d, _, _ in problem], dtype=np.int64)
    r_max = int(row_counts.max()) if B > 0 else 0

    A_pad = np.zeros((B, r_max, G), dtype=A_dtype)
    L_pad = np.zeros((B, r_max, K), dtype=np.float64)
    d_pad = np.zeros((B, r_max), dtype=np.float64)
    w_pad = np.zeros((B, r_max), dtype=np.float64)
    for i, (A, L, d, w, _) in enumerate(problem):
        rc = int(row_counts[i])
        if rc > 0:
            A_pad[i, :rc] = A.astype(A_dtype, copy=False)
            L_pad[i, :rc] = L
            d_pad[i, :rc] = d
            w_pad[i, :rc] = w

    valid_mask_gpu = make_valid_slot_mask_gpu(row_counts, r_max=r_max)
    return (
        cp.asarray(A_pad),
        cp.asarray(L_pad),
        cp.asarray(d_pad),
        cp.asarray(w_pad),
        valid_mask_gpu,
        row_counts,
    )


# Lazy import & packing helpers #######################################################################


def test_lazy_cupy_import():
    """Importing campari.solver_gpu must not import cupy or touch CUDA."""
    code = (
        "import sys; import campari.solver_gpu; "
        "assert 'cupy' not in sys.modules, 'cupy was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_pack_padded_rows_and_valid_mask():
    import cupy as cp

    rng = np.random.default_rng(100)
    full_npix = 25
    arrs = [rng.normal(size=full_npix) for _ in range(4)]
    arrs[1][3] = np.nan
    masks = [
        slice(None),
        np.arange(full_npix) % 2 == 0,
        np.zeros(full_npix, dtype=bool),
        np.arange(full_npix) < 7,
    ]
    counts = np.array([full_npix, 13, 0, 7], dtype=np.int64)

    packed_gpu = pack_padded_rows_gpu(arrs, masks, counts, dtype=np.float64)
    valid_gpu = make_valid_slot_mask_gpu(counts)
    assert packed_gpu.shape == (4, full_npix)
    assert valid_gpu.shape == (4, full_npix)
    assert valid_gpu.dtype == cp.bool_

    packed = cp.asnumpy(packed_gpu)
    valid = cp.asnumpy(valid_gpu)
    for i, (arr, m, rc) in enumerate(zip(arrs, masks, counts)):
        np.testing.assert_array_equal(valid[i, :rc], True)
        np.testing.assert_array_equal(valid[i, rc:], False)
        np.testing.assert_array_equal(packed[i, :rc], arr[m])
        np.testing.assert_array_equal(packed[i, rc:], 0.0)

    empty_p = pack_padded_rows_gpu([], [], np.array([], dtype=np.int64))
    empty_v = make_valid_slot_mask_gpu(np.array([], dtype=np.int64))
    assert empty_p.shape == (0, 0)
    assert empty_v.shape == (0, 0)


# Agreement with CPU SceneAccumulator and dense solves ################################################


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("regularised", [False, True])
def test_matches_dense_and_cpu(seed, regularised):
    rng = np.random.default_rng(seed)
    n_grid = 25
    problem = random_problem(rng, n_grid)
    root = rng.normal(size=(10, n_grid))
    reg = root.T @ root if regularised else None

    cpu_acc = accumulate_cpu(problem, n_grid, regulariser=reg)
    gpu_acc = accumulate_gpu(problem, n_grid, regulariser=reg)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)

    cpu_sol = cpu_acc.solve()
    gpu_sol = gpu_acc.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)

    grid, theta, cov = dense_solve(problem, n_grid, reg)
    np.testing.assert_allclose(gpu_sol.grid, grid, rtol=1e-10)
    np.testing.assert_allclose(np.concatenate(gpu_sol.theta), np.concatenate(theta), rtol=1e-9)
    sn, sky = [local_columns(problem, lab, n_grid) for lab in ("sn", "sky")]
    scale = np.sqrt(np.outer(np.diag(cov)[sn], np.diag(cov)[sn]))
    np.testing.assert_allclose(gpu_sol.flux_cov / scale, cov[np.ix_(sn, sn)] / scale, atol=1e-11)
    np.testing.assert_allclose(gpu_sol.flux_sigma, np.sqrt(np.diag(cov)[sn]), rtol=1e-11)
    np.testing.assert_allclose(gpu_sol.params["sky"].sigma, np.sqrt(np.diag(cov)[sky]), rtol=1e-11)
    np.testing.assert_allclose(
        gpu_sol.grid_covariance(),
        cov[:n_grid, :n_grid],
        rtol=1e-8,
        atol=1e-11 * np.abs(cov[:n_grid, :n_grid]).max(),
    )


@pytest.mark.parametrize(
    "name",
    [
        "psf_matrix_gaussian_123_13_images.npy",
        "psf_matrix_gaussian_123_38_images36_points.npy",
        "psf_matrix_gaussian_rotated_75images_36points.npy",
    ],
)
def test_matches_dense_on_campari_design_matrix(name):
    matrix = np.load(PREBUILT / name)
    npix, n_grid = 19**2, matrix.shape[1]
    n_images = matrix.shape[0] // npix
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:19, :19] - 9
    sn = np.exp(-(xx**2 + yy**2) / 2).ravel() / (2 * np.pi)
    problem = []
    for i in range(n_images):
        A = matrix[i * npix : (i + 1) * npix]
        has_sn = i >= n_images // 2
        L = np.stack([sn] * has_sn + [np.ones(npix)], axis=1)
        w = np.where(np.hypot(xx, yy).ravel() <= 8, 10 ** rng.uniform(-1, 1), 0)
        d = A @ np.full(n_grid, 500.0) + L @ np.full(L.shape[1], 1000.0) + rng.normal(size=npix)
        problem.append((A, L, d, w, ("sn",) * has_sn + ("sky",)))

    cpu_acc = accumulate_cpu(problem, n_grid)
    gpu_single_acc = accumulate_gpu(problem, n_grid)
    assert_accumulators_close(gpu_single_acc, cpu_acc, rtol=1e-13)

    cpu_sol = cpu_acc.solve()
    gpu_single_sol = gpu_single_acc.solve()
    cond = cpu_sol.diagnostics["condition_number"]
    grid_tol = max(1e-11, 200.0 * cond * np.finfo(np.float64).eps)
    assert_solutions_close(gpu_single_sol, cpu_sol, rtol=1e-11, grid_rtol=grid_tol, flux_rtol=1e-11)

    # Also test batched path (dark batch with ("sky",) + detection batch with ("sn", "sky")).
    n_dark = n_images // 2
    dark_pack = _pack_batch_problem(problem[:n_dark])
    det_pack = _pack_batch_problem(problem[n_dark:])
    acc_batch = GpuSceneAccumulator(n_grid, keep_design=True)
    acc_batch.add_batch(*dark_pack[:5], labels=("sky",), start_id=0, epoch_chunk=7)
    acc_batch.add_batch(*det_pack[:5], labels=("sn", "sky"), start_id=n_dark, epoch_chunk=7)
    assert_accumulators_close(acc_batch, cpu_acc, rtol=1e-13)
    gpu_batch_sol = acc_batch.solve()
    assert_solutions_close(gpu_batch_sol, cpu_sol, rtol=1e-11, grid_rtol=grid_tol, flux_rtol=1e-11)

    _, theta, cov = dense_solve(problem, n_grid)
    cols = local_columns(problem, "sn", n_grid)
    flux = np.concatenate([th[:1] for th, p in zip(theta, problem) if "sn" in p[4]])
    np.testing.assert_allclose(gpu_batch_sol.flux, flux, rtol=1e-9)
    np.testing.assert_allclose(gpu_batch_sol.flux_cov, cov[np.ix_(cols, cols)], rtol=1e-8)


def test_no_grid():
    rng = np.random.default_rng(0)
    problem = [
        (np.empty((50, 0)), rng.random((50, 1)), rng.normal(size=50), rng.random(50), ("sn",))
        for _ in range(4)
    ]
    cpu_acc = accumulate_cpu(problem, 0)
    gpu_acc = accumulate_gpu(problem, 0)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)
    cpu_sol = cpu_acc.solve()
    gpu_sol = gpu_acc.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-12)

    pack = _pack_batch_problem(problem)
    acc_b = GpuSceneAccumulator(0, keep_design=True)
    acc_b.add_batch(*pack[:5], labels=("sn",))
    assert_accumulators_close(acc_b, cpu_acc, rtol=1e-13)
    assert_solutions_close(acc_b.solve(), cpu_sol, rtol=1e-12)

    hinv = np.array([1 / np.sum(L[:, 0] ** 2 * w) for _, L, _, w, _ in problem])
    np.testing.assert_allclose(gpu_sol.flux, [h * np.sum(L[:, 0] * w * d) for h, (_, L, d, w, _) in zip(hinv, problem)])
    np.testing.assert_allclose(gpu_sol.flux_cov, np.diag(hinv))


def test_merge_copy_and_reproducibility():
    problem = random_problem(np.random.default_rng(3))
    whole = accumulate_gpu(problem, 25).solve()
    again = accumulate_gpu(problem, 25).solve()
    np.testing.assert_array_equal(whole.flux, again.flux)
    np.testing.assert_array_equal(whole.flux_cov, again.flux_cov)

    parts = []
    for start, stop in ((0, 7), (7, 20), (20, 30)):
        part = GpuSceneAccumulator(25)
        for i in range(start, stop):
            A, L, d, w, labels = problem[i]
            part.add_image(A, L, d, w, labels, image_id=i)
        parts.append(part)

    copied = parts[0].copy()
    copied += parts[1]
    assert parts[0].n_images == 7
    assert copied.n_images == 20

    total = parts[0]
    total += parts[1]
    total += parts[2]
    merged = total.solve()
    assert merged.image_ids == list(range(30))
    assert_solutions_close(merged, whole, rtol=1e-11, check_chi2_per_image=False)

    with pytest.raises(ValueError, match="same image_id"):
        total += parts[1]

    # Cross-merge CPU SceneAccumulator into GpuSceneAccumulator.
    cpu_tail = SceneAccumulator(25)
    for i in range(20, 30):
        A, L, d, w, labels = problem[i]
        cpu_tail.add_image(A, L, d, w, labels, image_id=i)
    mixed = copied.copy()
    mixed += cpu_tail
    assert_solutions_close(mixed.solve(), whole, rtol=1e-11, check_chi2_per_image=False)


def test_evaluate_image_and_models():
    problem = random_problem(np.random.default_rng(4))
    reference = accumulate_cpu(problem, 25).solve()
    acc = GpuSceneAccumulator(25)
    for A, L, d, w, labels in problem:
        acc.add_image(A, L, d, w, labels)
    sol = acc.solve()
    assert np.all(np.isnan(sol.chi2_per_image))
    for i, (A, L, d, w, labels) in enumerate(problem):
        model = sol.evaluate_image(i, A, L, d, w)
        np.testing.assert_allclose(model, A @ sol.grid + L @ sol.theta[i], rtol=1e-10)
        np.testing.assert_allclose(sol.image_model(i, A, L, exclude=("sn", "sky")), A @ sol.grid)
    np.testing.assert_allclose(sol.chi2_per_image, reference.chi2_per_image, rtol=1e-10)


def test_inputs_and_error_safety():
    import cupy as cp

    rng = np.random.default_rng(5)
    A, L, d, w, labels = random_problem(rng)[3]
    originals = [x.copy() for x in (A, L, d, w)]
    reference = GpuSceneAccumulator(25)
    reference.add_image(A, L, d, w, labels)
    for x, original in zip((A, L, d, w), originals):
        np.testing.assert_array_equal(x, original)

    # NaN data == zero weight, and NaN in A where weight is zero must not pollute normal equations.
    use = np.flatnonzero(w > 0)
    d_nan, w_zero, A_nan = d.copy(), w.copy(), A.copy()
    d_nan[use[0]] = np.nan
    w_zero[use[0]] = 0.0
    A_nan[use[0]] = np.nan
    one, two = GpuSceneAccumulator(25), GpuSceneAccumulator(25)
    one.add_image(A_nan, L, d_nan, w, labels)
    two.add_image(A, L, d, w_zero, labels)
    np.testing.assert_array_equal(cp.asnumpy(one._S_gpu), cp.asnumpy(two._S_gpu))
    np.testing.assert_array_equal(cp.asnumpy(one._r_gpu), cp.asnumpy(two._r_gpu))

    acc = GpuSceneAccumulator(25)
    with pytest.raises(ValueError, match="Non-finite model"):
        acc.add_image(A_nan, L, d, w, labels)
    with pytest.raises(ValueError, match="non-negative"):
        acc.add_image(A, L, d, -w, labels)
    with pytest.raises(ValueError, match="distinct label"):
        acc.add_image(A, L, d, w, ("sn", "sn"))
    with pytest.raises(ValueError, match="Inconsistent shapes"):
        acc.add_image(A[:, 1:], L, d, w, labels)
    assert acc.n_images == 0 and not bool(cp.any(acc._S_gpu))

    # Multi-chunk add_batch must leave accumulator untouched if a later chunk fails.
    batch_prob = [(A.copy(), L.copy(), d.copy(), w.copy(), labels) for _ in range(4)]
    batch_prob[3] = (A_nan.copy(), L.copy(), d.copy(), w.copy(), labels)
    pack = _pack_batch_problem(batch_prob)
    with pytest.raises(ValueError, match="Non-finite model"):
        acc.add_batch(*pack[:5], labels=labels, epoch_chunk=2)
    assert acc.n_images == 0 and not bool(cp.any(acc._S_gpu))


# Rank deficiency & degeneracies ######################################################################


def test_unconstrained_grid_directions():
    rng = np.random.default_rng(6)
    problem = random_problem(rng)
    padded = []
    for A, L, d, w, labels in problem:
        unseen = np.where(w[:, None] > 0, 0, 1.0) * np.ones((1, 3))
        padded.append((np.hstack([A, unseen, A[:, :2]]), L, d, w, labels))
    cpu_acc = accumulate_cpu(padded, 30)
    gpu_acc = accumulate_gpu(padded, 30)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)
    cpu_sol = cpu_acc.solve()
    gpu_sol = gpu_acc.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)
    assert gpu_sol.diagnostics["rank"] == 25
    assert gpu_sol.diagnostics["n_grid_unseen"] == 3


def test_exact_null_space_choice_does_not_matter():
    rng = np.random.default_rng(6)
    problem = [
        (np.hstack([A, A[:, :5] @ np.ones((5, 2))]), L, d, w, labels)
        for A, L, d, w, labels in random_problem(rng)
    ]
    cpu_sol = accumulate_cpu(problem, 27).solve()
    gpu_sol = accumulate_gpu(problem, 27).solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)
    assert gpu_sol.null_basis.shape == (27, 2)

    factors = 10 ** rng.uniform(-1, 1, size=27)
    acc = accumulate_gpu([(A * factors, L, d, w, lab) for A, L, d, w, lab in problem], 27)
    acc._diag_gpu[:] = acc._diag_gpu.max()
    rescaled = acc.solve()
    assert np.abs(rescaled.grid * factors - gpu_sol.grid).max() > 1e-2 * np.abs(gpu_sol.grid).max()
    np.testing.assert_allclose(rescaled.flux, gpu_sol.flux, rtol=1e-8)
    np.testing.assert_allclose(rescaled.flux_sigma, gpu_sol.flux_sigma, rtol=1e-9)


@pytest.mark.parametrize("seed", [7, 20, 21])
def test_realistic_psf_suppressed_modes(seed):
    """Severely ill-conditioned fine-grid PSF (cond(S) ~ 1e12): verify exact <1e-13 normal equations
    and eigensolver backward-error consistency on fluxes, covariances, and diagnostics."""
    problem, _, truth = gaussian_scene(np.random.default_rng(seed), spacing=0.7, half=9)
    G = problem[0][0].shape[1]

    for kwargs, solve_kwargs in [
        ({}, {}),
        ({}, {"rcond": 1e-10}),
        ({}, {"rcond": 1e-14}),
        ({"regulariser": 1e-11 * np.eye(G)}, {}),
    ]:
        cpu_acc = accumulate_cpu(problem, G, **kwargs)
        gpu_acc = accumulate_gpu(problem, G, **kwargs)
        assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)

        cpu_sol = cpu_acc.solve(**solve_kwargs)
        gpu_sol = gpu_acc.solve(**solve_kwargs)
        assert gpu_sol.diagnostics["n_dropped"] > 50
        assert np.all(gpu_sol.flux_flag == FLAG_OK)
        assert np.all(gpu_sol.diagnostics["sigma_dropped"]["sn"] < 0.1 * gpu_sol.flux_sigma)
        pull = (gpu_sol.flux - truth) @ np.linalg.solve(gpu_sol.flux_cov, gpu_sol.flux - truth)
        assert pull < 20.5

        # On cond(S) ~ 1e12 - 1e14, LAPACK dsyevd vs cuSOLVER Dsyevd differ by O(cond * eps).
        # At rcond=1e-14 (below the rounding floor 10*G*eps), a borderline eigenvalue may sit
        # on opposite sides of the cut by +-1 mode.
        cond = cpu_sol.diagnostics["condition_number"]
        eps = np.finfo(np.float64).eps
        if solve_kwargs.get("rcond") == 1e-14:
            assert abs(gpu_sol.diagnostics["rank"] - cpu_sol.diagnostics["rank"]) <= 1
            assert np.abs((gpu_sol.flux - cpu_sol.flux) / cpu_sol.flux_sigma).max() < 1e-2
            np.testing.assert_allclose(gpu_sol.flux, cpu_sol.flux, rtol=1e-3)
            np.testing.assert_allclose(gpu_sol.flux_sigma, cpu_sol.flux_sigma, rtol=1e-3)
        else:
            assert_solutions_close(
                gpu_sol,
                cpu_sol,
                grid_rtol=max(1e-11, 5e4 * cond * eps),
                flux_rtol=max(1e-11, 1e3 * cond * eps),
            )


def test_sky_gauge():
    rng = np.random.default_rng(9)
    problem = random_problem(rng)
    with_sky = []
    for A, L, d, w, labels in problem:
        npix = d.size
        if "sky" not in labels:
            L, labels = np.hstack([L, np.ones((npix, 1))]), labels + ("sky",)
        A = A - A.mean(axis=1, keepdims=True) + 0.1
        with_sky.append((A, L, d, w, labels))
    cpu_acc = accumulate_cpu(with_sky, 25)
    gpu_acc = accumulate_gpu(with_sky, 25)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)
    cpu_sol = cpu_acc.solve()
    gpu_sol = gpu_acc.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)
    assert gpu_sol.diagnostics["rank"] == 24
    assert gpu_sol.diagnostics["null_coupling_rank"] == {"sn": 0, "sky": 1}


@pytest.mark.parametrize("sky", [False, True])
def test_no_template_images(sky):
    problem, _, _ = gaussian_scene(np.random.default_rng(10), detection_only=True, sky=sky)
    G = problem[0][0].shape[1]
    cpu_acc = accumulate_cpu(problem, G)
    gpu_acc = accumulate_gpu(problem, G)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)
    cpu_sol, gpu_sol = cpu_acc.solve(), gpu_acc.solve()
    cond = cpu_sol.diagnostics["condition_number"]
    eps = np.finfo(np.float64).eps
    assert_solutions_close(
        gpu_sol, cpu_sol, grid_rtol=max(1e-11, 5e4 * cond * eps), flux_rtol=max(1e-11, 1e3 * cond * eps)
    )

    exact = [(np.hstack([A, L[:, :1]]), L, d, w, labels) for A, L, d, w, labels in problem]
    G2 = exact[0][0].shape[1]
    cpu_acc2 = accumulate_cpu(exact, G2)
    gpu_acc2 = accumulate_gpu(exact, G2)
    assert_accumulators_close(gpu_acc2, cpu_acc2, rtol=1e-13)
    cpu_sol2, gpu_sol2 = cpu_acc2.solve(), gpu_acc2.solve()
    cond2 = cpu_sol2.diagnostics["condition_number"]
    assert_solutions_close(
        gpu_sol2, cpu_sol2, grid_rtol=max(1e-11, 5e4 * cond2 * eps), flux_rtol=max(1e-11, 1e3 * cond2 * eps)
    )
    assert np.all(gpu_sol2.flux_flag == FLAG_UNIDENTIFIABLE)
    assert np.all(np.isinf(gpu_sol2.flux_sigma))
    assert np.all(gpu_sol2.flux_cov[~np.eye(len(exact), dtype=bool)] == 0)


def test_template_missing_under_one_sn():
    rng = np.random.default_rng(11)
    npix = 40
    design = rng.normal(size=(npix, 6))
    zero = np.zeros_like(design)
    sn = design[:, :1]
    ones = np.ones(npix)
    problem = [
        (np.hstack([design, zero]), np.empty((npix, 0)), rng.normal(size=npix), ones, ()),
        (np.hstack([design, zero]), sn, rng.normal(size=npix), ones, ("sn",)),
        (np.hstack([zero, design]), sn, rng.normal(size=npix), ones, ("sn",)),
    ]
    assert_solutions_close(accumulate_gpu(problem, 12).solve(), accumulate_cpu(problem, 12).solve(), rtol=1e-11)


def test_weak_flag():
    rng = np.random.default_rng(12)
    design = rng.normal(size=(40, 6))
    problem = [
        (design, np.empty((40, 0)), rng.normal(size=40), np.full(40, 1e-6), ()),
        (design, design[:, :1], rng.normal(size=40), np.ones(40), ("sn",)),
    ]
    gpu_sol = accumulate_gpu(problem, 6).solve()
    cpu_sol = accumulate_cpu(problem, 6).solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)
    np.testing.assert_array_equal(gpu_sol.flux_flag, [FLAG_WEAK])


def test_singular_local_block_and_k2_edge_cases():
    """Tests all K=2 local orthonormalization edge cases in a single batched GPU pass."""
    rng = np.random.default_rng(13)
    n_grid = 15
    npix = 45
    a_true = rng.normal(size=n_grid) * 20.0

    anchors = []
    for _ in range(10):
        A = rng.normal(size=(npix, n_grid))
        w = rng.uniform(0.5, 2.0, size=npix)
        d = A @ a_true + rng.normal(size=npix)
        anchors.append((A, np.empty((npix, 0)), d, w, ()))

    det = []
    for case in range(10):
        A = rng.normal(size=(npix, n_grid))
        w = rng.uniform(0.5, 2.0, size=npix)
        d = A @ a_true + rng.normal(size=npix)
        sn = rng.normal(size=npix)
        sky = np.ones(npix)
        if case == 0:  # Normal full-rank
            L = np.column_stack([sn, sky])
        elif case == 1:  # All zero weights (npix == 0)
            w = np.zeros(npix)
            L = np.column_stack([sn, sky])
        elif case == 2:  # Only 1 unmasked pixel -> rank 1 -> both FLAG_UNIDENTIFIABLE
            w = np.zeros(npix)
            w[5] = 2.0
            L = np.column_stack([sn, sky])
        elif case == 3:  # Exact collinear positive
            L = np.column_stack([sky * 3.0, sky])
        elif case == 4:  # Exact anti-parallel
            L = np.column_stack([-sky * 2.5, sky])
        elif case == 5:  # Nearly collinear BELOW _LOCAL_RCOND (1e-12)
            perp = sn - (sn @ sky) / (sky @ sky) * sky
            perp /= np.linalg.norm(perp)
            L = np.column_stack([sky / np.linalg.norm(sky) + 1e-12 * perp, sky])
        elif case == 6:  # Nearly collinear ABOVE _LOCAL_RCOND (1e-8, cond ~ 1e8)
            perp = sn - (sn @ sky) / (sky @ sky) * sky
            perp /= np.linalg.norm(perp)
            L = np.column_stack([sky / np.linalg.norm(sky) + 1e-8 * perp, sky])
        elif case == 7:  # Only col 0 live
            L = np.column_stack([sn, np.zeros(npix)])
        elif case == 8:  # Only col 1 live
            L = np.column_stack([np.zeros(npix), sky])
        else:  # Neither col live (with non-zero weights)
            L = np.zeros((npix, 2))
        det.append((A, L, d, w, ("sn", "sky")))

    full_problem = anchors + det
    cpu_acc = accumulate_cpu(full_problem, n_grid)
    cpu_sol = cpu_acc.solve()

    acc_gpu = GpuSceneAccumulator(n_grid, keep_design=True)
    anc_pack = _pack_batch_problem(anchors)
    det_pack = _pack_batch_problem(det)
    acc_gpu.add_batch(*anc_pack[:5], labels=(), start_id=0, epoch_chunk=4)
    acc_gpu.add_batch(*det_pack[:5], labels=("sn", "sky"), start_id=len(anchors), epoch_chunk=4)
    gpu_sol = acc_gpu.solve()

    # Exact flags on every single edge case.
    np.testing.assert_array_equal(gpu_sol.flux_flag, cpu_sol.flux_flag)
    np.testing.assert_array_equal(gpu_sol.params["sky"].flag, cpu_sol.params["sky"].flag)
    assert gpu_sol.flux_flag[0] == FLAG_OK
    assert gpu_sol.flux_flag[1] == FLAG_NO_DATA
    assert gpu_sol.flux_flag[2] == FLAG_UNIDENTIFIABLE
    assert gpu_sol.flux_flag[3] == FLAG_UNIDENTIFIABLE
    assert gpu_sol.flux_flag[4] == FLAG_UNIDENTIFIABLE
    assert gpu_sol.flux_flag[5] == FLAG_UNIDENTIFIABLE
    assert gpu_sol.flux_flag[6] == FLAG_OK
    assert gpu_sol.flux_flag[7] == FLAG_OK and gpu_sol.params["sky"].flag[7] == FLAG_NO_DATA
    assert gpu_sol.flux_flag[8] == FLAG_NO_DATA and gpu_sol.params["sky"].flag[8] == FLAG_OK
    assert gpu_sol.flux_flag[9] == FLAG_NO_DATA and gpu_sol.params["sky"].flag[9] == FLAG_NO_DATA

    # Well-conditioned epochs (all except case 6 which has cond(L) = 1e8) match to < 1e-11 of scene scale!
    grid_scale = max(float(np.abs(cpu_sol.grid).max()), 1.0)
    np.testing.assert_allclose(gpu_sol.grid, cpu_sol.grid, rtol=1e-11, atol=1e-11 * grid_scale)
    well_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9]
    np.testing.assert_allclose(gpu_sol.flux[well_idx], cpu_sol.flux[well_idx], rtol=1e-11, atol=1e-11 * grid_scale)
    # Case 6 (cond(L) = 1e8) matches to O(cond * eps) < 1e-6!
    assert_solutions_close(gpu_sol, cpu_sol, grid_rtol=1e-11, flux_rtol=1e-6)


def test_general_k_gt_2():
    """Verify general K=3 batched SVD orthonormalization matches CPU SceneAccumulator."""
    rng = np.random.default_rng(14)
    n_grid = 10
    npix = 30
    a_true = rng.normal(size=n_grid) * 10.0

    anchors = [
        (rng.normal(size=(npix, n_grid)), np.empty((npix, 0)), rng.normal(size=npix), np.ones(npix), ())
        for _ in range(6)
    ]
    labels = ("sn", "sky", "grad")
    k3_imgs = []
    for case in range(5):
        A = rng.normal(size=(npix, n_grid))
        w = rng.uniform(0.5, 2.0, size=npix)
        d = A @ a_true + rng.normal(size=npix)
        c0, c1, c2 = rng.normal(size=npix), np.ones(npix), np.linspace(-1, 1, npix)
        if case == 0:
            L = np.column_stack([c0, c1, c2])
        elif case == 1:  # c2 collinear with c0 + c1
            L = np.column_stack([c0, c1, 2.0 * c0 - 3.0 * c1])
        elif case == 2:  # middle column dead
            L = np.column_stack([c0, np.zeros(npix), c2])
        elif case == 3:  # all dead
            L = np.zeros((npix, 3))
        else:  # 1 unmasked pixel (< K)
            w = np.zeros(npix)
            w[0] = 1.0
            L = np.column_stack([c0, c1, c2])
        k3_imgs.append((A, L, d, w, labels))

    cpu_acc = accumulate_cpu(anchors + k3_imgs, n_grid)
    cpu_sol = cpu_acc.solve()
    acc_gpu = GpuSceneAccumulator(n_grid, keep_design=True)
    anc_pack = _pack_batch_problem(anchors)
    k3_pack = _pack_batch_problem(k3_imgs)
    acc_gpu.add_batch(*anc_pack[:5], labels=(), start_id=0)
    acc_gpu.add_batch(*k3_pack[:5], labels=labels, start_id=len(anchors))
    assert_accumulators_close(acc_gpu, cpu_acc, rtol=1e-13)
    gpu_sol = acc_gpu.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)


def test_nothing_sees_the_grid():
    npix = 30
    L = np.random.default_rng(14).random((npix, 1))
    cpu = SceneAccumulator(4)
    gpu = GpuSceneAccumulator(4)
    cpu.add_image(np.zeros((npix, 4)), L, 3 * L[:, 0], np.ones(npix), ("sn",))
    gpu.add_image(np.zeros((npix, 4)), L, 3 * L[:, 0], np.ones(npix), ("sn",))
    assert_accumulators_close(gpu, cpu, rtol=1e-14)
    assert_solutions_close(gpu.solve(), cpu.solve(), rtol=1e-12, check_chi2_per_image=False)


def test_smoothness_regulariser():
    problem, (gx, gy), _ = gaussian_scene(np.random.default_rng(16))
    reg = smoothness_regulariser(gx, gy, 1e-4)
    cpu_acc = accumulate_cpu(problem, gx.size, regulariser=reg)
    gpu_acc = accumulate_gpu(problem, gx.size, regulariser=reg)
    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)
    assert_solutions_close(gpu_acc.solve(), cpu_acc.solve(), rtol=1e-11)


# Shape derivatives, flux_widths priors, and chunking #################################################


@pytest.mark.parametrize("m_shape", [2, 3])
@pytest.mark.parametrize("A_dtype", [np.float64, np.float32])
def test_shape_terms_scene_rate_and_flux_widths(m_shape, A_dtype):
    """Test shape_terms, scene_rate, shape_information, mixed finite/inf flux_widths, and chunking."""
    import cupy as cp

    rng = np.random.default_rng(42 + m_shape)
    problem, (gx, gy), _ = gaussian_scene(rng, n_images=16, n_sn=10, size=15, spacing=1.0, half=4)
    G = gx.size
    n_dark = 6
    n_det = 10
    reg = smoothness_regulariser(gx, gy, 1e-4)

    anchors_rows = []
    det_rows = []
    det_derivs = []
    flux_widths = np.array([np.inf, 500.0, np.inf, 1e-8, 250.0, np.inf, 100.0, np.inf, 50.0, np.inf])

    for i, (A, L, d, w, labels) in enumerate(problem):
        keep = (w > 0) | (rng.random(w.size) < 0.15)
        if i == n_dark + 5:
            w = np.zeros_like(w)
        A_k = A[keep].astype(A_dtype)
        L_k = L[keep]
        d_k = d[keep]
        w_k = w[keep]
        if i < n_dark:
            anchors_rows.append((A_k, L_k, d_k, w_k, labels))
        else:
            det_rows.append((A_k, L_k, d_k, w_k, labels))
            det_derivs.append(rng.normal(size=(int(keep.sum()), m_shape)) * 0.1)

    # Reference CPU accumulator matching BlockFit.evaluate lines 301-309.
    cpu_acc = SceneAccumulator(G, regulariser=reg, keep_design=True)
    for i, (A_k, L_k, d_k, w_k, labels) in enumerate(anchors_rows):
        cpu_acc.add_image(A_k, L_k, d_k, w_k, labels, image_id=i)
    for j, ((A_k, L_k, d_k, w_k, labels), K_k) in enumerate(zip(det_rows, det_derivs)):
        width = flux_widths[j]
        if np.isinf(width):
            cpu_acc.add_image(A_k, L_k, d_k, w_k, labels, image_id=n_dark + j, shape_derivative=K_k)
        else:
            size = max(float(width), 1e-6)
            cpu_acc.add_image(
                np.vstack([A_k, np.zeros((1, G), A_k.dtype)]),
                np.vstack([L_k, np.eye(1, L_k.shape[1]) / size]),
                np.append(d_k, 0.0),
                np.append(w_k, 1.0),
                labels,
                image_id=n_dark + j,
                shape_derivative=np.vstack([K_k, np.zeros(m_shape)]),
            )

    # Batched GPU accumulator with small epoch_chunk=3 to exercise multi-chunk accumulation.
    anc_pack = _pack_batch_problem(anchors_rows, A_dtype=A_dtype)
    det_pack = _pack_batch_problem(det_rows, A_dtype=A_dtype)
    r_max_det = int(det_pack[5].max())
    K_pad = np.zeros((n_det, r_max_det, m_shape), dtype=np.float64)
    for j, K_k in enumerate(det_derivs):
        K_pad[j, : K_k.shape[0]] = K_k

    gpu_acc = GpuSceneAccumulator(G, regulariser=reg, keep_design=True)
    gpu_acc.add_batch(*anc_pack[:5], labels=("sky",), start_id=0, epoch_chunk=3)
    gpu_acc.add_batch(
        *det_pack[:5],
        labels=("sn", "sky"),
        start_id=n_dark,
        shape_derivative_gpu=cp.asarray(K_pad),
        flux_widths=flux_widths,
        epoch_chunk=3,
    )

    assert_accumulators_close(gpu_acc, cpu_acc, rtol=1e-13)

    cpu_sol = cpu_acc.solve()
    gpu_sol = gpu_acc.solve()
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11)

    fisher_g, grad_g, rate_g = gpu_sol.shape_terms()
    fisher_c, grad_c, rate_c = cpu_sol.shape_terms()
    np.testing.assert_allclose(fisher_g, fisher_c, rtol=1e-11, atol=1e-11 * max(np.abs(fisher_c).max(), 1.0))
    np.testing.assert_allclose(grad_g, grad_c, rtol=1e-11, atol=1e-11 * max(np.abs(grad_c).max(), 1.0))
    np.testing.assert_allclose(rate_g, rate_c, rtol=1e-11, atol=1e-11 * max(np.abs(rate_c).max(), 1.0))

    srate_g, srate_c = gpu_sol.scene_rate(), cpu_sol.scene_rate()
    np.testing.assert_allclose(srate_g, srate_c, rtol=1e-11, atol=1e-11 * max(np.abs(srate_c).max(), 1.0))

    sinfo_g, sinfo_c = gpu_sol.shape_information(), cpu_sol.shape_information()
    np.testing.assert_allclose(sinfo_g, sinfo_c, rtol=1e-11, atol=1e-11 * max(np.abs(sinfo_c).max(), 1.0))


# Batched model evaluation helpers ####################################################################


@pytest.mark.parametrize("fit_sky", [True, False])
@pytest.mark.parametrize("A_dtype", [np.float64, np.float32])
def test_batch_times_grid_and_evaluate_models_gpu(fit_sky, A_dtype):
    import cupy as cp

    rng = np.random.default_rng(77 + int(fit_sky))
    # Build with sky=True, then drop the sky column when fit_sky=False (gaussian_scene requires >=1 col).
    base_problem, (gx, gy), _ = gaussian_scene(rng, n_images=10, n_sn=6, size=13, spacing=1.0, half=3, sky=True)
    problem = []
    for A, L, d, w, labels in base_problem:
        if fit_sky:
            problem.append((A, L, d, w, labels))
        else:
            has_sn = "sn" in labels
            L_nosky = L[:, :1] if has_sn else np.empty((d.size, 0))
            problem.append((A, L_nosky, d, w, ("sn",) * has_sn))

    N = len(problem)
    num_dark = 4
    full_npix = 13**2
    G = gx.size

    rows_list = []
    row_counts = np.zeros(N, dtype=np.int64)
    data_list, weight_list = [], []
    A_kept_list, L_full_list = [], []

    for i, (A, L, d, w, labels) in enumerate(problem):
        d = d.copy()
        w = w.copy()
        if i == 2:
            d[5] = np.nan
        if i == 0:
            rows = slice(None)
            rc = full_npix
        elif i == 1:
            rows = np.zeros(full_npix, dtype=bool)
            w[:] = 0.0
            rc = 0
        else:
            rows = (w > 0) | (rng.random(full_npix) < 0.2)
            rc = int(rows.sum())
        rows_list.append(rows)
        row_counts[i] = rc
        data_list.append(d)
        weight_list.append(w)
        A_kept_list.append(A[rows].astype(A_dtype))
        L_full_list.append(L)

    cpu_acc = SceneAccumulator(G)
    for i in range(N):
        rows = rows_list[i]
        labels = ("sn",) * (i >= num_dark) + ("sky",) * fit_sky
        cpu_acc.add_image(A_kept_list[i], L_full_list[i][rows], data_list[i][rows], weight_list[i][rows], labels)
    cpu_sol = cpu_acc.solve()

    r_max = int(row_counts.max())
    A_pad = np.zeros((N, r_max, G), dtype=A_dtype)
    trans_det = np.zeros((N - num_dark, r_max), dtype=np.float64)
    for i in range(N):
        rc = int(row_counts[i])
        if rc > 0:
            A_pad[i, :rc] = A_kept_list[i]
            if i >= num_dark:
                trans_det[i - num_dark, :rc] = L_full_list[i][rows_list[i], 0]

    A_pad_gpu = cp.asarray(A_pad)
    d_pad_gpu = pack_padded_rows_gpu(data_list, rows_list, row_counts, dtype=np.float64, r_max=r_max)
    w_pad_gpu = pack_padded_rows_gpu(weight_list, rows_list, row_counts, dtype=np.float64, r_max=r_max)
    valid_mask_gpu = make_valid_slot_mask_gpu(row_counts, r_max=r_max)
    trans_det_gpu = cp.asarray(trans_det)

    # 1) Verify batch_times_grid_gpu for 1D and 2D vectors against BlockFit._times_grid semantics.
    vec1 = rng.normal(size=G)
    vec2 = rng.normal(size=(G, 2))
    out1 = batch_times_grid_gpu(A_pad_gpu, rows_list, row_counts, full_npix, vec1)
    out2 = batch_times_grid_gpu(A_pad_gpu, rows_list, row_counts, full_npix, vec2)
    assert out1.shape == (N, full_npix)
    assert out2.shape == (N, full_npix, 2)
    rtol_tg = 1e-5 if A_dtype == np.float32 else 1e-12
    atol_tg = 1e-7 if A_dtype == np.float32 else 1e-12
    for i in range(N):
        ref1 = np.zeros(full_npix)
        ref1[rows_list[i]] = A_kept_list[i] @ vec1.astype(A_dtype)
        ref2 = np.zeros((full_npix, 2))
        ref2[rows_list[i]] = A_kept_list[i] @ vec2.astype(A_dtype)
        np.testing.assert_allclose(out1[i], ref1, rtol=rtol_tg, atol=atol_tg)
        np.testing.assert_allclose(out2[i], ref2, rtol=rtol_tg, atol=atol_tg)

    # 2) Verify batch_evaluate_models_gpu against BlockFit.results() + SceneSolution.evaluate_image.
    ref_models, ref_gal = [], []
    for i in range(N):
        rows = rows_list[i]
        m_full = np.zeros(full_npix)
        m_gal = np.zeros(full_npix)
        m_full[rows] = cpu_sol.evaluate_image(
            i, A_kept_list[i], L_full_list[i][rows], data_list[i][rows], weight_list[i][rows]
        )
        m_gal[rows] = cpu_sol.image_model(i, A_kept_list[i], L_full_list[i][rows], exclude=("sn",))
        ref_models.append(m_full)
        ref_gal.append(m_gal)
    ref_model_cat = np.concatenate(ref_models)
    ref_gal_cat = np.concatenate(ref_gal)
    ref_chi2 = cpu_sol.chi2_per_image.copy()

    cpu_sol.chi2_per_image[:] = np.nan
    gpu_model_cat, gpu_gal_cat = batch_evaluate_models_gpu(
        A_pad_gpu,
        rows_list,
        row_counts,
        full_npix,
        d_pad_gpu,
        w_pad_gpu,
        valid_mask_gpu,
        trans_det_gpu,
        fit_sky,
        num_dark,
        cpu_sol,
        epoch_chunk=4,
    )
    np.testing.assert_allclose(gpu_model_cat, ref_model_cat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gpu_gal_cat, ref_gal_cat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cpu_sol.chi2_per_image, ref_chi2, rtol=1e-12, atol=1e-12)


def test_large_batch_chunked_parity():
    """Realistic multi-chunk deep-field scale test (N=160, R=361, G=121, float32 A)."""
    rng = np.random.default_rng(2026)
    problem, (gx, gy), _ = gaussian_scene(rng, n_images=160, n_sn=100, size=19, spacing=1.0, half=5)
    G = gx.size
    n_dark = 60
    reg = smoothness_regulariser(gx, gy, 1e-4)

    problem_f32 = [(A.astype(np.float32), L, d, w, lab) for A, L, d, w, lab in problem]
    cpu_acc = accumulate_cpu(problem_f32, G, regulariser=reg)
    cpu_sol = cpu_acc.solve()

    anc_pack = _pack_batch_problem(problem_f32[:n_dark], A_dtype=np.float32)
    det_pack = _pack_batch_problem(problem_f32[n_dark:], A_dtype=np.float32)
    acc_gpu = GpuSceneAccumulator(G, regulariser=reg, keep_design=False)
    acc_gpu.add_batch(*anc_pack[:5], labels=("sky",), start_id=0, epoch_chunk=32)
    acc_gpu.add_batch(*det_pack[:5], labels=("sn", "sky"), start_id=n_dark, epoch_chunk=32)

    assert_accumulators_close(acc_gpu, cpu_acc, rtol=1e-13)
    gpu_sol = acc_gpu.solve()
    cond = cpu_sol.diagnostics["condition_number"]
    grid_tol = max(1e-11, 200.0 * cond * np.finfo(np.float64).eps)
    assert_solutions_close(gpu_sol, cpu_sol, rtol=1e-11, grid_rtol=grid_tol, flux_rtol=1e-11, check_chi2_per_image=False)
