"""ELLA's cumulative-update Hadamard penalty for fresh per-task q/v adapters."""
from __future__ import annotations

import math
import torch
from torch import nn

from ouro_pipeline.olora import ContinualOLoRA, OLoRALinear, TARGET_SUFFIXES

PAPER_URL = 'https://aclanthology.org/2026.eacl-long.84/'
PROJECT_URL = 'https://sites.google.com/view/ella-llm/home'


class ELLALinear(OLoRALinear):
    def __init__(self, linear, rank=8, alpha=32., dropout=.1):
        super().__init__(linear, rank, alpha, dropout)
        self.initial_weight = linear.weight.detach().cpu().clone()
        self.register_buffer('past_update', torch.zeros_like(linear.weight))

    def alignment_penalty(self):
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            delta = (self.B @ self.A) * self.scaling
            return (delta * self.past_update).square().sum()

    @torch.no_grad()
    def consolidate(self):
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            self.past_update.add_((self.B @ self.A) * self.scaling)
            # Reconstruct from the original base and aggregate, so boundary restore
            # does not depend on the associativity of repeated FP32 weight additions.
            self.base.weight.copy_(self.initial_weight.to(self.base.weight) + self.past_update)
        self.B.zero_()
        self.A.requires_grad_(False)
        self.B.requires_grad_(False)


class ContinualELLA(ContinualOLoRA):
    def __init__(self, model, rank=8, alpha=32., dropout=.1, coefficient=5e8, *, targets=None):
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError('ELLA coefficient must be finite and nonnegative')
        self.model, self.coefficient = model, coefficient
        targets = targets if targets is not None else [(name, module) for name, module in model.named_modules()
                   if isinstance(module, nn.Linear) and any(name.endswith('.'+s) for s in TARGET_SUFFIXES)]
        if not targets:
            raise ValueError('No physical Ouro q/v projections found')
        model.requires_grad_(False)
        self.modules = {}
        for name, linear in targets:
            parent, _, leaf = name.rpartition('.')
            wrapper = ELLALinear(linear, rank, alpha, dropout)
            setattr(model.get_submodule(parent), leaf, wrapper)
            self.modules[name] = wrapper
        self.stage, self.consolidated = 1, False

    def regularization_loss(self):
        if self.stage == 1 or self.coefficient == 0:
            return next(iter(self.modules.values())).A.new_zeros(())
        return self.coefficient * sum(m.alignment_penalty() for m in self.modules.values())

    @torch.no_grad()
    def diagnostics(self):
        raw = sum(m.alignment_penalty() for m in self.modules.values())
        if not torch.isfinite(raw):
            raise FloatingPointError('Non-finite ELLA alignment penalty')
        return dict(variant='paper Eq4: sum ||scaled(B A) * sum(previous scaled(B A))||_F^2',
                    physical_target_modules=len(self.modules), coefficient=self.coefficient,
                    alignment_penalty=float(raw), weighted_penalty=float(raw * self.coefficient),
                    accumulated_update_bytes=sum(m.past_update.numel()*m.past_update.element_size() for m in self.modules.values()),
                    trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                    historical_adapter_factors=0)

    def adapter_state(self):
        if not self.consolidated:
            raise ValueError('Consolidate ELLA before saving the task boundary')
        return dict(format='ella_v1', stage=self.stage, coefficient=self.coefficient,
                    modules={name: dict(past_update=m.past_update.detach().cpu().clone(), scaling=m.scaling)
                             for name, m in self.modules.items()})

    @torch.no_grad()
    def load_adapter_state(self, state):
        if (state.get('format') != 'ella_v1' or state['coefficient'] != self.coefficient
                or state['modules'].keys() != self.modules.keys()):
            raise ValueError('Incompatible ELLA task-boundary state')
        for name, module in self.modules.items():
            value = state['modules'][name]
            if value['scaling'] != module.scaling or value['past_update'].shape != module.past_update.shape:
                raise ValueError('ELLA dimensions or scaling changed')
            module.past_update.copy_(value['past_update'])
            module.base.weight.copy_(module.initial_weight.to(module.base.weight) + module.past_update)
            module.B.zero_()
            module.A.requires_grad_(False)
            module.B.requires_grad_(False)
        self.stage, self.consolidated = state['stage'], True
