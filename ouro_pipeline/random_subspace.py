"""Isotropic random protection with the same history and rank rule as Joint.

Historical spectra and a shadow Joint selection are retained for rank matching
and diagnostics. Only the constraint directions are randomized. Sampling uses a
private CPU generator keyed by experiment seed, completed stage and module, so
it cannot perturb training RNG state or depend on activation directions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import torch

from ouro_pipeline.adaptive_subspace import AdaptiveBasisStore


def random_orthonormal_basis(dimension, rank, seed, stage, module):
    if not 0 <= rank <= dimension or dimension <= 0 or stage <= 0:
        raise ValueError('Expected a positive dimension/stage and rank within dimension')
    identity = f'ouro-random-protection-v1:{seed}:{stage}:{module}'
    derived_seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big') % (2**63)
    generator = torch.Generator(device='cpu').manual_seed(derived_seed)
    gaussian = torch.randn(dimension, rank, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(gaussian, mode='reduced')
    # The sign convention gives a Haar-distributed orthonormal frame. Projection
    # depends only on QQ^T, but canonical signs also make saved tensors stable.
    signs = torch.where(r.diagonal() < 0, -1., 1.)
    return (q * signs).float().contiguous(), derived_seed


class RandomBasisStore(AdaptiveBasisStore):
    def __init__(self, history_rank=128, svd_method='randomized', seed=42):
        super().__init__(history_rank, 'joint_greedy', svd_method)
        self.seed = int(seed)

    @torch.no_grad()
    def update(self, activations, max_rank, device='cpu'):
        reports = super().update(activations, max_rank, device)
        for report in reports:
            started = time.perf_counter()
            module = report['layer']
            keys = [f'{module}@ut{depth}' for depth in report['source_depths']]
            stages = {self.history[key]['task_count'] for key in keys}
            if len(stages) != 1:
                raise ValueError('History depths disagree about the completed task count')
            stage = stages.pop()
            reference = self.bases[module]
            q, derived_seed = random_orthonormal_basis(*reference.shape, self.seed, stage, module)
            coverage = [float(((self.history[key]['basis'].T @ q).square().sum(1)
                               * self.history[key]['eigenvalues']).sum()
                              / max(self.history[key]['full_trace'], 1e-30)) for key in keys]
            shadow = {key: report[key] for key in ('source_counts', 'coverage', 'joint_coverage', 'new_rank')}
            report.update(source_counts=None, coverage=coverage,
                          joint_coverage=sum(coverage) / len(coverage),
                          selection='isotropic Gaussian QR in full input space',
                          random_seed=derived_seed, completed_stage=stage,
                          rank_reference_selector='joint_greedy', rank_reference=shadow)
            report['randomization_seconds'] = time.perf_counter() - started
            report['allocation_seconds'] += report['randomization_seconds']
            self.bases[module] = q
        return reports

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(format_version='random_orthogonal_v1', seed=self.seed,
                        history_rank=self.history_rank, svd_method=self.svd_method,
                        history=self.history, bases=self.bases), path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('format_version') != 'random_orthogonal_v1':
            raise ValueError('Unsupported random protection checkpoint')
        store = cls(state['history_rank'], state['svd_method'], state['seed'])
        store.history, store.bases = state['history'], state['bases']
        return store
