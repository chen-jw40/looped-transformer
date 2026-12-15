"""GORP's released LLaMA variant: q/v adapters plus low-rank gate optimization.

Historical bases come from final Adam first moments, not activation samples.
The released strict first-task energy count and pre-moment projection are kept.
Historical projectors are applied in factored form without materializing S S^T.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from ouro_pipeline.olora import ContinualOLoRA

PAPER_URL = 'https://aclanthology.org/2025.acl-long.721/'
REFERENCE_COMMIT = 'd4dbcdde8df6faea54c39823379a3003296fec7f'
REFERENCE_URL = f'https://github.com/Wcxwcxw/GORP/tree/{REFERENCE_COMMIT}'


def _svd(matrix):
    # Match the numerically stable CUDA driver already used by the retained SVD baselines.
    options = dict(driver='gesvd') if matrix.is_cuda else {}
    return torch.linalg.svd(matrix, full_matrices=False, **options)


@torch.no_grad()
def update_moment_basis(moment, previous=None, energy=.9):
    if moment.ndim != 2 or not torch.isfinite(moment).all():
        raise ValueError('GORP needs a finite matrix first moment')
    x = moment.float()
    total = x.square().sum()
    if not total > 0:
        return x.new_empty((x.shape[0], 0)).cpu() if previous is None else previous.clone().cpu()
    if previous is None:
        u, s, _ = _svd(x)
        keep = int((torch.cumsum(s.square()/s.square().sum(), 0) < energy).sum())
        return u[:, :keep].contiguous().cpu()
    q = previous.to(x)
    residual = x - q @ (q.T @ x)
    u, s, _ = _svd(residual)
    captured = (total-s.square().sum())/total
    keep = 0
    for value in s.square()/total:
        if captured >= energy:
            break
        captured += value
        keep += 1
    return torch.cat((q, u[:, :keep]), 1)[:, :x.shape[0]].contiguous().cpu()


class GORPAdamW(torch.optim.Optimizer):
    """Serializable, matrix-only adaptation of the official Proj_torch AdamW."""
    def __init__(self, params, lr=1e-5, weight_decay=.01, betas=(.9, .999), eps=1e-6):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('GORP does not support sparse gradients')
                state = self.state[p]
                step = state.get('step', 0)
                if 'rank' in group:
                    if grad.ndim != 2 or grad.shape[0] < grad.shape[1]:
                        raise ValueError('The released Ouro/LLaMA gate variant requires tall gate matrices')
                    if 'projection' not in state or step % group['refresh_gap'] == 0:
                        _, _, vh = _svd(grad.float())
                        state['projection'] = vh[:min(group['rank'], *grad.shape)].contiguous()
                    grad = grad @ state['projection'].T
                basis = group.get('history_basis')
                if basis is not None and basis.numel():
                    basis = basis.to(grad)
                    group['history_basis'] = basis
                    if basis.shape[0] != grad.shape[0]:
                        raise ValueError('Historical GORP moment coordinates changed')
                    grad = grad - basis @ (basis.T @ grad)
                if 'exp_avg' not in state:
                    state['exp_avg'] = torch.zeros_like(grad)
                    state['exp_avg_sq'] = torch.zeros_like(grad)
                beta1, beta2 = group['betas']
                state['exp_avg'].mul_(beta1).add_(grad, alpha=1-beta1)
                state['exp_avg_sq'].mul_(beta2).addcmul_(grad, grad, value=1-beta2)
                state['step'] = step+1
                update = state['exp_avg'] / (state['exp_avg_sq'].sqrt()+group['eps'])
                step_size = group['lr'] * math.sqrt(1-beta2**(step+1))/(1-beta1**(step+1))
                if 'rank' in group:
                    update = (update @ state['projection']) * group['scale']
                p.add_(update, alpha=-step_size)
                if group['weight_decay']:
                    p.add_(p, alpha=-group['lr']*group['weight_decay'])
        return loss


class ContinualGORP(ContinualOLoRA):
    def __init__(self, model, rank=8, alpha=32., dropout=.1, projection_rank=8,
                 refresh_gap=20, scale=.25, energy=.9, *, targets=None, gates=None):
        if projection_rank < 1 or refresh_gap < 1 or not 0 < energy < 1 or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid GORP projection settings')
        super().__init__(model, rank, alpha, dropout, orthogonality_weight=0, norm_weight=0, targets=targets)
        self.gates = dict(gates) if gates is not None else {name: module for name, module in model.named_modules()
                      if isinstance(module, nn.Linear) and name.endswith('.mlp.gate_proj')}
        if not self.gates:
            raise ValueError('No physical Ouro MLP gate projections found')
        for module in self.gates.values():
            module.weight.requires_grad_(True)
        self.projection_rank, self.refresh_gap, self.scale, self.energy = projection_rank, refresh_gap, scale, energy
        self.history, self.steps, self.optimizer = {}, 0, None

    def make_optimizer(self, parameters, lr, weight_decay):
        groups = []
        for name, module in self.modules.items():
            groups.append(dict(params=[module.A], moment_key=name+'.A', history_basis=self.history.get(name+'.A')))
            groups.append(dict(params=[module.B]))
        for name, module in self.gates.items():
            groups.append(dict(params=[module.weight], moment_key=name+'.weight',
                history_basis=self.history.get(name+'.weight'), rank=self.projection_rank,
                refresh_gap=self.refresh_gap, scale=self.scale))
        expected = {id(p) for p in parameters}
        assert expected == {id(p) for group in groups for p in group['params']}
        self.optimizer = GORPAdamW(groups, lr=lr, weight_decay=weight_decay)
        return self.optimizer

    def after_step(self):
        self.steps += 1

    @torch.no_grad()
    def consolidate(self):
        if self.optimizer is None:
            raise ValueError('GORP needs trained optimizer moments before consolidation')
        for group in self.optimizer.param_groups:
            if 'moment_key' in group:
                key = group['moment_key']
                moment = self.optimizer.state[group['params'][0]].get('exp_avg')
                if moment is None:
                    raise ValueError(f'Missing GORP first moment: {key}')
                self.history[key] = update_moment_basis(moment, self.history.get(key), self.energy)
        super().consolidate()
        self.optimizer = None

    def diagnostics(self):
        return dict(variant='official LLaMA q/v LoRA + gate-proj low-rank Adam; pre-moment historical projection',
                    optimizer_steps_checked=self.steps, adapter_modules=len(self.modules), gate_modules=len(self.gates),
                    projection_rank=self.projection_rank, refresh_gap=self.refresh_gap, scale=self.scale,
                    energy=self.energy, history_ranks={k:q.shape[1] for k,q in self.history.items()},
                    trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def adapter_state(self):
        return dict(format='gorp_v1', reference_commit=REFERENCE_COMMIT, adapters=super().adapter_state(),
                    history=self.history, gate_weights={n:m.weight.detach().cpu().clone() for n,m in self.gates.items()},
                    projection_rank=self.projection_rank, refresh_gap=self.refresh_gap, scale=self.scale, energy=self.energy)

    @torch.no_grad()
    def load_adapter_state(self, state):
        if state.get('format') != 'gorp_v1' or state.get('reference_commit') != REFERENCE_COMMIT:
            raise ValueError('Incompatible GORP boundary state')
        for key in ('projection_rank','refresh_gap','scale','energy'):
            if state[key] != getattr(self,key):
                raise ValueError(f'GORP {key} changed')
        super().load_adapter_state(state['adapters'])
        if state['gate_weights'].keys() != self.gates.keys():
            raise ValueError('GORP gate modules changed')
        for name, module in self.gates.items():
            module.weight.copy_(state['gate_weights'][name])
        self.history = {name:q.clone().cpu() for name,q in state['history'].items()}

    def state_dict(self):
        return dict(history=self.history, steps=self.steps)

    def load_state_dict(self, state):
        self.history, self.steps = state['history'], state['steps']
