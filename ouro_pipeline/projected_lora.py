"""History protection for a single shared LoRA; no depth gradient gating."""
from __future__ import annotations

import re
import torch

LAYER_PATTERN = re.compile(r"layers\.(\d+)\.self_attn\.o_proj")


def canonical_o_proj_name(name):
    match = LAYER_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Not an Ouro o_proj: {name}")
    return f"layers.{int(match.group(1))}.self_attn.o_proj"


def depth_basis_key(layer, depth):
    return f"{layer}@ut{depth}"


def project_activations(x, basis):
    if basis is None or not basis.numel():
        return x
    basis = basis.to(x)
    return x - (x @ basis) @ basis.T


def orthogonal_span(matrix):
    """Rank-revealing span; dependent columns must not add constraints."""
    if not matrix.numel():
        return matrix[:, :0]
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * s[0]
    return u[:, s > tolerance].contiguous()


def union_basis(bases, layer_key, depth=None):
    """Build the orthogonal union for one layer, optionally at one loop depth."""
    prefix = f"{layer_key}@ut"
    selected = [v.float().cpu() for k, v in bases.items()
                if k.startswith(prefix)
                and (depth is None or k == f"{layer_key}@ut{depth}")
                and v.numel()]
    return orthogonal_span(torch.cat(selected, dim=1)) if selected else None


def iter_lora_o_projections(model):
    return [(canonical_o_proj_name(n), m) for n, m in model.named_modules()
            if n.endswith("self_attn.o_proj") and hasattr(m, "lora_A")
            and "default" in m.lora_A]


class HistoricalUpdateProjection:
    """Constrain actual Adam updates without changing the forward/backward.

    At task entry retain A0 U and B0. Enforce A U = A0 U and
    (B-B0)(A0 U)=0 after every optimizer step. Consequently BA U=B0 A0 U
    up to floating-point error. This is a local linear constraint, not a
    guarantee that the full recurrent network preserves task outputs.
    """

    def __init__(self, model, bases, depth=None, tolerance=1e-4):
        self.constraints = []
        self.tolerance = tolerance
        self.steps = 0
        self.max_relative_error = 0.0
        self.max_absolute_error = 0.0
        for key, layer in iter_lora_o_projections(model):
            basis = union_basis(bases, key, depth=depth)
            if basis is None:
                continue
            a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
            if a.dtype != torch.float32 or b.dtype != torch.float32:
                raise ValueError("Strict projection requires FP32 LoRA factors")
            u = basis.to(a.device)
            au = a.detach() @ u
            v = orthogonal_span(au)
            b0 = b.detach().clone()
            self.constraints.append((key, a, b, u, au, v, b0))

    @torch.no_grad()
    def after_step(self):
        for key, a, b, u, au, v, b0 in self.constraints:
            # Two passes suppress FP32 subtraction/orthogonality residuals.
            for _ in range(2):
                a.sub_(((a @ u) - au) @ u.T)
                b.sub_(((b - b0) @ v) @ v.T)
            reference = b0 @ au
            error = torch.linalg.vector_norm(b @ (a @ u) - reference)
            scale = torch.linalg.vector_norm(reference).clamp_min(1.0)
            relative = float(error / scale)
            self.max_relative_error = max(self.max_relative_error, relative)
            self.max_absolute_error = max(self.max_absolute_error, float(error))
            if not torch.isfinite(error) or relative > self.tolerance:
                raise FloatingPointError(f"{key}: BA history constraint error {relative}")
        self.steps += 1

    def diagnostics(self):
        return {"optimizer_steps_checked": self.steps,
                "protected_layers": len(self.constraints),
                "max_BA_history_scaled_error": self.max_relative_error,
                "max_BA_history_absolute_error": self.max_absolute_error,
                "tolerance": self.tolerance,
                "B_constraint_ranks": {k: v.shape[1] for k, a, b, u, au, v, b0 in self.constraints},
                "history_union_ranks": {k: u.shape[1] for k, a, b, u, au, v, b0 in self.constraints}}
