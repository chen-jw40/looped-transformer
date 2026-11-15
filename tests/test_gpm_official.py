"""Compare against the unmodified author routine, not another rewritten oracle."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ouro_pipeline import gpm
from tests.fixtures.gpm_official_update import update_GPM


def test_memory_matches_released_function_across_multiple_tasks():
    rng = np.random.default_rng(390)
    official, memory = [], None
    for task in range(4):
        rows = rng.normal(size=(41, 23)) * np.geomspace(1, .003, 23)
        rows = np.roll(rows, 2 * task, axis=1)
        with contextlib.redirect_stdout(io.StringIO()):
            official = update_GPM(None, [rows.T], [.95], official)
        old = memory
        memory, report = gpm.update_memory(torch.tensor(rows), memory, .95)
        reference = official[0]
        assert memory.shape == reference.shape
        np.testing.assert_allclose(memory.numpy() @ memory.numpy().T,
                                   reference @ reference.T, atol=3e-11, rtol=0)
        torch.testing.assert_close(memory.T @ memory, torch.eye(memory.shape[1], dtype=memory.dtype),
                                   atol=3e-12, rtol=0)
        if old is not None:
            assert torch.equal(memory[:, :old.shape[1]], old)
        assert report.get('max_orthogonality_error', 0) < 3e-12


def test_inaccurate_first_task_singular_vectors_are_cleaned_without_changing_span():
    # Reproduce the observed failure: successful SVD returning a nonorthogonal
    # selected basis. Neither a raised solver error nor a later append is needed.
    rows = torch.diag(torch.tensor([5., 4., 3., 2., 1., .5]))
    u, singular = gpm._svd(rows.T)
    rank = int(((singular.double().square() / rows.double().square().sum()).cumsum(0) < .95).sum())
    inaccurate = u.clone()
    inaccurate[:, :rank] *= 1.03
    inaccurate[:, 1] += .02 * u[:, 0]
    assert (inaccurate[:, :rank].T @ inaccurate[:, :rank] - torch.eye(rank)).abs().max() > .01
    with patch.object(gpm, '_svd', return_value=(inaccurate, singular / torch.linalg.vector_norm(rows))):
        memory, report = gpm.update_memory(rows, None, .95)
    assert memory.shape[1] == rank
    torch.testing.assert_close(memory.T @ memory, torch.eye(rank), atol=2e-6, rtol=0)
    torch.testing.assert_close(memory @ memory.T, u[:, :rank] @ u[:, :rank].T, atol=2e-6, rtol=0)
    assert report['max_orthogonality_error'] < 2e-6
    gradient = torch.randn(11, 6, generator=torch.Generator().manual_seed(31))
    projected = gradient - (gradient @ memory) @ memory.T
    assert torch.linalg.vector_norm(projected @ memory) / torch.linalg.vector_norm(gradient) < 2e-6


def test_cuda_svd_uses_accuracy_driver_before_any_failure():
    matrix = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    expected = (torch.eye(2), torch.ones(2), torch.eye(2))
    with patch.object(torch.linalg, 'svd', return_value=expected) as svd:
        gpm._svd(matrix)
    svd.assert_called_once_with(matrix, full_matrices=False, driver='gesvd')


def test_gradient_factorization_matches_authors_dense_projection():
    from tests.test_projected_full import TinyOuro
    model = TinyOuro()
    q = torch.linalg.qr(torch.randn(5, 3, generator=torch.Generator().manual_seed(3)))[0]
    guard = gpm.GPMGradientProjection(model, {'layers.0.self_attn.q_proj': q})
    weight = model.model.layers[0].self_attn.q_proj.weight
    raw = torch.randn_like(weight)
    weight.grad = raw.clone()
    # The release constructs feature_mat = U U.T, then G -= G feature_mat.
    expected = raw - raw @ (q @ q.T)
    guard.before_step()
    torch.testing.assert_close(weight.grad, expected, atol=1e-6, rtol=1e-6)
