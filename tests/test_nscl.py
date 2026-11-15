import copy
import math

import numpy as np
import pytest
import torch

from ouro_pipeline.nscl import (
    NSCLAdam, NSCLBasisStore, NSCLUpdateProjection, project_update, select_projection,
)


def dense_null(basis, mode):
    q = basis.double()
    return q @ q.T if mode == "null" else torch.eye(q.shape[0], dtype=q.dtype) - q @ q.T


def test_spectral_rule_matches_independent_numpy_svd_and_keeps_crossing_modes():
    rng = np.random.default_rng(8)
    rotation, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    covariance = rotation @ np.diag([.1, .3, .8, 1.2, 3., 6., 9.]) @ rotation.T
    _, singular, vh = np.linalg.svd(covariance)
    null = vh[singular <= 10 * singular[-1]].T
    q, mode, rank, report = select_projection(torch.tensor(covariance), alpha=10.)
    np.testing.assert_allclose(dense_null(q, mode).numpy(), null @ null.T, atol=8e-8)
    assert rank == 3 and report['new_rank'] == 4
    assert report['projector_scale'] == pytest.approx(1 / math.sqrt(3))


def test_equal_threshold_is_inclusive_and_zero_covariance_allows_all_directions():
    q, mode, rank, _ = select_projection(torch.diag(torch.tensor([1., 10., 11.], dtype=torch.float64)), 10)
    assert rank == 2 and mode == 'protected'
    q, mode, rank, _ = select_projection(torch.zeros(4, 4), 10)
    assert rank == 4 and mode == 'protected' and q.shape == (4, 0)
    x = torch.randn(2, 4)
    torch.testing.assert_close(project_update(x, q, mode, rank), x / 2)


@pytest.mark.parametrize('null_rank', [1, 3, 5])
def test_compact_projection_equals_released_normalized_dense_projector(null_rank):
    torch.manual_seed(4)
    rotation = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))[0]
    null = rotation[:, :null_rank]
    dense = null @ null.T
    dense = dense / torch.linalg.matrix_norm(dense)
    update = torch.randn(4, 6, dtype=torch.float64)
    for mode, q in [('null', null), ('protected', rotation[:, null_rank:])]:
        actual = project_update(update, q, mode, null_rank)
        torch.testing.assert_close(actual, update @ dense, atol=2e-15, rtol=2e-14)


def test_full_history_uses_sample_counts_and_all_depths_then_survives_reload(tmp_path):
    torch.manual_seed(2)
    store = NSCLBasisStore(alpha=10., protection_rank=2)
    all_rows = []
    for n in (2, 5):
        inputs = {f'layers.0.proj@ut{d}': torch.randn(n + d, 6) * (d + 1) for d in range(4)}
        rows = torch.cat(list(inputs.values())).double()
        all_rows.append(rows)
        reports = store.update(inputs)
        pooled = torch.cat(all_rows)
        torch.testing.assert_close(store.covariances['layers.0.proj'], pooled.T @ pooled / len(pooled))
        assert store.counts['layers.0.proj'] == len(pooled)
        assert reports[0]['source_depths'] == [0, 1, 2, 3]
        assert reports[0]['new_rank'] == 2
    store.save(tmp_path / 'nscl.pt')
    loaded = NSCLBasisStore.load(tmp_path / 'nscl.pt')
    assert loaded.task_count == 2 and loaded.protection_rank == 2
    assert loaded.storage_bytes() == 6 * 6 * 8 + 6 * 2 * 4
    assert loaded.storage_breakdown() == dict(covariance_bytes=288, basis_bytes=48)
    torch.testing.assert_close(loaded.covariances['layers.0.proj'], store.covariances['layers.0.proj'])
    torch.testing.assert_close(loaded.bases['layers.0.proj'], store.bases['layers.0.proj'])


def test_fixed_protection_reselects_history_rather_than_append_freezing():
    store = NSCLBasisStore(protection_rank=1)
    store.update({'layers.0.proj@ut0': torch.tensor([[2., 0., 0.]])})
    old = store.bases['layers.0.proj'].clone()
    store.update({'layers.0.proj@ut0': torch.tensor([[0., 10., 0.]])})
    new = store.bases['layers.0.proj']
    assert abs(float(old.T @ new)) < 1e-6
    assert store.null_ranks['layers.0.proj'] == 2
    torch.testing.assert_close(store.covariances['layers.0.proj'], torch.diag(torch.tensor([2., 50., 0.], dtype=torch.float64)))


def test_released_adam_multistep_update_and_unprojected_moments_match_numpy():
    rng = np.random.default_rng(17)
    initial = rng.normal(size=(3, 4))
    parameter = torch.nn.Parameter(torch.tensor(initial))
    q = torch.eye(4, dtype=torch.float64)[:, [0]]
    store = NSCLBasisStore()
    store.bases = {'x': q}; store.representations = {'x': 'protected'}; store.null_ranks = {'x': 3}
    module = torch.nn.Linear(4, 3, bias=False, dtype=torch.float64)
    module.weight = parameter
    controller = NSCLUpdateProjection(module, store, linears=[('x', module)])
    optimizer = controller.make_optimizer([parameter], lr=.03, betas=(.8, .95), eps=.001, weight_decay=.2)
    expected = initial.copy(); mean = np.zeros_like(initial); square = np.zeros_like(initial)
    projector = np.diag([0., 1., 1., 1.]) / np.sqrt(3)
    for step in range(1, 5):
        gradient = rng.normal(size=initial.shape)
        parameter.grad = torch.tensor(gradient)
        adjusted = gradient + .2 * expected
        mean = .8 * mean + .2 * adjusted
        square = .95 * square + .05 * adjusted ** 2
        candidate = -.03 * np.sqrt(1 - .95 ** step) / (1 - .8 ** step) * mean / (np.sqrt(square) + .001)
        expected += candidate @ projector
        optimizer.step(); controller.after_step()
        np.testing.assert_allclose(parameter.detach().numpy(), expected, atol=1e-14)
    np.testing.assert_allclose(optimizer.state[parameter]['exp_avg'].numpy(), mean, atol=1e-14)
    assert controller.diagnostics()['optimizer_steps_checked'] == 4
    assert controller.diagnostics()['max_update_basis_scaled_error'] == 0.


def test_decoupled_candidate_matches_torch_adamw_and_projects_decay_too():
    torch.manual_seed(11)
    model = torch.nn.Linear(4, 3, bias=False, dtype=torch.float64)
    reference = copy.deepcopy(model)
    q = torch.eye(4, dtype=torch.float64)[:, :1]
    store = NSCLBasisStore()
    store.bases = {'x': q}; store.representations = {'x': 'protected'}; store.null_ranks = {'x': 3}
    guard = NSCLUpdateProjection(model, store, linears=[('x', model)], decay_mode='decoupled')
    optimizer = guard.make_optimizer(model.parameters(), lr=.03, weight_decay=.1, eps=.002)
    other = torch.optim.AdamW(reference.parameters(), lr=.03, weight_decay=.1, eps=.002, foreach=False)
    for _ in range(3):
        reference.weight.data.copy_(model.weight)
        gradient = torch.randn_like(model.weight)
        model.weight.grad = gradient.clone(); reference.weight.grad = gradient.clone()
        before = reference.weight.detach().clone()
        other.step()
        candidate = reference.weight.detach() - before
        expected = before + candidate @ torch.diag(torch.tensor([0., 1., 1., 1.], dtype=torch.float64)) / math.sqrt(3)
        optimizer.step()
        torch.testing.assert_close(model.weight, expected, atol=1e-14, rtol=1e-13)
        # The protected column is unchanged even though weight decay is nonzero.
        torch.testing.assert_close(model.weight[:, 0], before[:, 0], atol=0, rtol=0)


def test_optimizer_recovery_keeps_moments_and_next_step_identical():
    torch.manual_seed(1)
    p = torch.nn.Parameter(torch.randn(3, 4))
    optimizer = NSCLAdam([p], decay_mode='decoupled', weight_decay=.1)
    p.grad = torch.randn_like(p); optimizer.step()
    restored = torch.nn.Parameter(p.detach().clone())
    other = NSCLAdam([restored], decay_mode='decoupled', weight_decay=.1)
    other.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    gradient = torch.randn_like(p)
    p.grad = gradient.clone(); restored.grad = gradient.clone()
    optimizer.step(); other.step()
    torch.testing.assert_close(p, restored, atol=0, rtol=0)


@pytest.mark.parametrize('alpha,rank', [(0.5, None), (float('nan'), None), (10, -1), (10, True)])
def test_invalid_options_fail(alpha, rank):
    with pytest.raises(ValueError):
        NSCLBasisStore(alpha, rank)


def test_empty_update_space_and_invalid_covariance_are_rejected():
    with pytest.raises(ValueError, match='at least one'):
        select_projection(torch.eye(3), protection_rank=3)
    with pytest.raises(ValueError, match='indefinite'):
        select_projection(torch.diag(torch.tensor([-1., 2.])))
    with pytest.raises(ValueError, match='symmetric'):
        select_projection(torch.tensor([[1., 1.], [0., 1.]]))


def test_changed_modules_do_not_mutate_existing_history():
    store = NSCLBasisStore()
    store.update({'layers.0.proj@ut0': torch.eye(3)})
    old = store.covariances['layers.0.proj'].clone()
    with pytest.raises(ValueError):
        store.update({'layers.1.proj@ut0': torch.eye(3)})
    assert store.task_count == 1
    torch.testing.assert_close(store.covariances['layers.0.proj'], old, atol=0, rtol=0)
