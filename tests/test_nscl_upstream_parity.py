"""Check the adapter against the pinned author's actual optimizer, not a rewrite."""
import importlib.util
from pathlib import Path

import pytest
import torch

from ouro_pipeline.nscl import NSCLAdam, NSCLBasisStore, NSCLUpdateProjection


def upstream_optimizer():
    path = Path(__file__).resolve().parents[1] / 'external/Adam-NSCL-reference/optim/adam_svd.py'
    if not path.is_file():
        pytest.skip('Optional pinned author reference is not installed')
    spec = importlib.util.spec_from_file_location('pinned_author_nscl', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adam


@pytest.mark.parametrize('null_rank', [2, 5])
@pytest.mark.parametrize('weight_decay', [0., .07])
def test_coupled_optimizer_matches_pinned_author_across_steps(null_rank, weight_decay):
    torch.manual_seed(19)
    model = torch.nn.Linear(7, 3, bias=False).double()
    reference = torch.nn.Parameter(model.weight.detach().clone())
    orthogonal = torch.linalg.qr(torch.randn(7, 7, dtype=torch.float64))[0]
    null = orthogonal[:, :null_rank]
    mode = 'null' if null_rank <= 7-null_rank else 'protected'
    store = NSCLBasisStore()
    store.bases['probe'] = null if mode == 'null' else orthogonal[:, null_rank:]
    store.representations['probe'] = mode
    store.null_ranks['probe'] = null_rank
    guard = NSCLUpdateProjection(model, store, linears=[('probe', model)], decay_mode='coupled')
    ours = guard.make_optimizer(model.parameters(), lr=.004, betas=(.7, .91), eps=.003,
                                weight_decay=weight_decay)
    author = upstream_optimizer()([dict(params=[reference], svd=True)], lr=.004,
                                  betas=(.7, .91), eps=.003, weight_decay=weight_decay)
    transform = null @ null.T
    author.transforms[reference] = transform / torch.linalg.vector_norm(transform)
    for _ in range(5):
        grad = torch.randn_like(reference)
        model.weight.grad = grad.clone()
        reference.grad = grad.clone()
        ours.step()
        author.step()
        torch.testing.assert_close(model.weight, reference, atol=3e-15, rtol=3e-14)
        for key in ('exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(ours.state[model.weight][key], author.state[reference][key],
                                       atol=3e-15, rtol=3e-14)


def test_spectral_rule_matches_pinned_author_svd_transform():
    # Well-separated diagonal spectrum avoids ambiguous threshold/tied null modes.
    covariance = torch.diag(torch.tensor([1., 2., 5., 20., 40., 80., 100.], dtype=torch.float64))
    rows = torch.diag(covariance.diagonal().sqrt()) * 7**.5
    store = NSCLBasisStore(alpha=10.)
    store.update({'probe@ut0': rows})
    model = torch.nn.Linear(7, 3, bias=False).double()
    reference = torch.nn.Parameter(model.weight.detach().clone())
    author = upstream_optimizer()([dict(params=[reference], svd=True, thres=10.)])
    reference.grad = torch.zeros_like(reference)
    author.get_eigens({reference: covariance})
    author.get_transforms()
    guard = NSCLUpdateProjection(model, store, linears=[('probe', model)])
    update = torch.arange(21, dtype=torch.float64).reshape(3, 7) / 10
    torch.testing.assert_close(guard.apply(model.weight, update), update @ author.transforms[reference],
                               atol=1e-14, rtol=1e-14)
