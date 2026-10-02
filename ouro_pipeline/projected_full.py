"""Task-depth activation constraints for full weight matrices."""
from __future__ import annotations

import re

import torch
from torch import nn

from ouro_pipeline.projected_lora import union_basis


_DECODER_LINEAR = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def canonical_full_linear_name(name):
    match = _DECODER_LINEAR.search(name)
    if match is not None:
        return f"layers.{int(match.group(1))}.{match.group(2)}"
    if name == "lm_head" or name.endswith(".lm_head"):
        return "lm_head"
    if name == "early_exit_gate" or name.endswith(".early_exit_gate"):
        return "early_exit_gate"
    raise ValueError(f"Not a supported Ouro linear: {name}")


def iter_full_linears(model, scope="all-linear"):
    if scope not in ("all-linear", "o-proj"):
        raise ValueError(f"Unknown projection scope: {scope}")
    seen = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or not module.weight.requires_grad:
            continue
        try:
            key = canonical_full_linear_name(name)
        except ValueError:
            continue
        if scope == "o-proj" and not key.endswith("self_attn.o_proj"):
            continue
        if key in seen:
            raise ValueError(f"Duplicate physical linear module: {key}")
        seen.add(key)
        yield key, module


class HistoricalFullWeightProjection:
    """After AdamW, enforce W U = W_task_entry U for each selected linear.

    U is the orthogonal union of old task activations collected at their
    respective route depths. This local invariant does not constrain
    non-linear parameters or guarantee unchanged recurrent-network outputs.
    """

    def __init__(self, model, bases, scope="all-linear", tolerance=1e-4):
        if not 0 < tolerance < 1:
            raise ValueError("Projection tolerance must be between zero and one")
        self.constraints = []
        self.tolerance = tolerance
        self.steps = 0
        self.max_relative_error = 0.0
        self.max_absolute_error = 0.0
        self.source_depths = sorted({int(key.rsplit("@ut", 1)[1]) for key, basis in bases.items()
                                     if "@ut" in key and basis.numel()})
        for key, module in iter_full_linears(model, scope=scope):
            basis = union_basis(bases, key)
            if basis is None:
                continue
            weight = module.weight
            if weight.dtype != torch.float32:
                raise ValueError(f"{key}: strict full-weight projection requires FP32 weights")
            u = basis.to(device=weight.device, dtype=weight.dtype)
            if weight.shape[1] != u.shape[0]:
                raise ValueError(f"{key}: basis input dimension {u.shape[0]} != {weight.shape[1]}")
            target = weight.detach() @ u
            bias = module.bias
            bias_target = None if bias is None else bias.detach().clone()
            self.constraints.append((key, weight, u, target, bias, bias_target))

    @torch.no_grad()
    def after_step(self):
        for key, weight, u, target, bias, bias_target in self.constraints:
            residual = weight @ u - target
            weight.addmm_(residual, u.T, beta=1.0, alpha=-1.0)
            if bias is not None:
                bias.copy_(bias_target)
            residual = weight @ u - target
            error = torch.linalg.vector_norm(residual)
            scale = torch.linalg.vector_norm(target).clamp_min(1.0)
            relative = float(error / scale)
            if torch.isfinite(error) and relative > self.tolerance:
                # A second correction can remove FP32 accumulation residuals.
                weight.addmm_(residual, u.T, beta=1.0, alpha=-1.0)
                residual = weight @ u - target
                error = torch.linalg.vector_norm(residual)
                relative = float(error / scale)
            self.max_relative_error = max(self.max_relative_error, relative)
            self.max_absolute_error = max(self.max_absolute_error, float(error))
            if not torch.isfinite(error) or relative > self.tolerance:
                raise FloatingPointError(f"{key}: full-weight history constraint error {relative}")
        self.steps += 1

    def diagnostics(self):
        return {
            "optimizer_steps_checked": self.steps,
            "protected_linear_weights": len(self.constraints),
            "historical_basis_depths": self.source_depths,
            "history_union_ranks": {key: u.shape[1] for key, _, u, _, _, _ in self.constraints},
            "max_WU_history_scaled_error": self.max_relative_error,
            "max_WU_history_absolute_error": self.max_absolute_error,
            "tolerance": self.tolerance,
        }
