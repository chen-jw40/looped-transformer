"""Adam-NSCL, adapted to shared Ouro linears and sampled activation histories.

The released optimizer projects the *Adam candidate update*, including coupled
L2 decay, and divides the null projector by its Frobenius norm. This scaling is
part of the algorithm; it is not the unscaled post-Adam projection used by Joint.
We retain full sample-weighted uncentered covariance matrices in CPU FP64. Their
spectra are recomputed at task boundaries, without a low-rank history sketch.
Compact null or protected bases implement exactly the same dense projector.
"""
from __future__ import annotations

import math
import mmap
import os
from pathlib import Path
import tempfile

import torch
from torch.optim import Optimizer

from ouro_pipeline.gpm import GPMActivationCollector
from ouro_pipeline.projected_full import iter_full_linears

PAPER_URL = "https://arxiv.org/abs/2103.07113"
REFERENCE_COMMIT = "a2f39b4273aa300739c460b33a5e8d2c674632b2"
REFERENCE_URL = f"https://github.com/ShipengWang/Adam-NSCL/blob/{REFERENCE_COMMIT}/optim/adam_svd.py"
NSCLActivationCollector = GPMActivationCollector


def _validate_options(alpha, protection_rank):
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 1:
        raise ValueError("NSCL alpha must be finite and >= 1 to retain a nonempty update space")
    if protection_rank is not None and (isinstance(protection_rank, bool)
            or not isinstance(protection_rank, int) or protection_rank < 0):
        raise ValueError("NSCL protection rank must be a nonnegative integer or None")


@torch.no_grad()
def select_projection(covariance, alpha=10., protection_rank=None):
    """Return a compact basis, representation, null rank and spectral report.

For a symmetric PSD covariance, absolute eigenvalues are its singular values.
Taking their absolute values also matches SVD for tiny negative roundoff modes;
we reject materially indefinite input instead of silently changing its spectrum.
"""
    _validate_options(alpha, protection_rank)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not covariance.numel() or not torch.isfinite(covariance).all()):
        raise ValueError("NSCL requires a finite nonempty square covariance")
    dimension = covariance.shape[0]
    if protection_rank is not None and protection_rank >= dimension:
        raise ValueError("NSCL protection rank must leave at least one update direction")
    matrix = covariance.double()
    scale = torch.linalg.matrix_norm(matrix).clamp_min(torch.finfo(matrix.dtype).tiny)
    if float(torch.linalg.matrix_norm(matrix - matrix.T) / scale) > 1e-10:
        raise ValueError("NSCL covariance is not symmetric")
    matrix = (matrix + matrix.T) * .5
    try:
        values, vectors = torch.linalg.eigh(matrix)
    except torch.linalg.LinAlgError:
        if matrix.device.type == "cpu":
            raise
        values, vectors = torch.linalg.eigh(matrix.cpu())
        values, vectors = values.to(matrix.device), vectors.to(matrix.device)
    spectral_scale = values.abs().max()
    tolerance = 64 * dimension * torch.finfo(values.dtype).eps * spectral_scale
    if values.min() < -tolerance:
        raise ValueError("NSCL covariance is materially indefinite")
    singular, order = values.abs().sort()
    vectors = vectors[:, order]
    if protection_rank is None:
        selected = singular <= alpha * singular[0]
    else:
        selected = torch.arange(dimension, device=matrix.device) < dimension - protection_rank
    null_rank = int(selected.sum())
    if not 0 < null_rank <= dimension:
        raise RuntimeError("NSCL selected an empty or invalid update space")
    protected = dimension - null_rank
    representation = "null" if null_rank <= protected else "protected"
    keep = selected if representation == "null" else ~selected
    basis = vectors[:, keep].to(device="cpu", dtype=torch.float32).contiguous()
    gram = basis.T @ basis
    identity = torch.eye(basis.shape[1], dtype=basis.dtype)
    orthogonality_error = float((gram - identity).abs().max()) if gram.numel() else 0.
    if not torch.allclose(gram, identity, atol=1e-4, rtol=1e-4):
        raise FloatingPointError("NSCL selected basis lost orthogonality")
    total = singular.sum()
    report = dict(input_dim=dimension, new_rank=protected, protected_rank=protected,
        null_rank=null_rank, selected_basis_rank=basis.shape[1], representation=representation,
        alpha=float(alpha), protection_rank=protection_rank,
        rank_rule="lambda <= alpha * lambda_min" if protection_rank is None else "fixed protected top-r spectrum",
        minimum_singular_value=float(singular[0]), maximum_singular_value=float(singular[-1]),
        null_energy_fraction=float(singular[selected].sum() / total) if total > 0 else 0.,
        negative_roundoff_eigenvalues=int((values < 0).sum()),
        projector_scale=1 / math.sqrt(null_rank), max_orthogonality_error=orthogonality_error,
        decomposition="symmetric FP64 eigendecomposition; absolute eigenvalues equal covariance singular values")
    return basis, representation, null_rank, report


@torch.no_grad()
def project_update(update, basis, representation, null_rank):
    """Apply the released Frobenius-normalized null projector on the right."""
    if (update.ndim != 2 or basis.ndim != 2 or update.shape[1] != basis.shape[0]
            or not isinstance(null_rank, int) or isinstance(null_rank, bool)
            or not 0 < null_rank <= update.shape[1]):
        raise ValueError("Invalid NSCL update or projection dimensions")
    expected = null_rank if representation == "null" else update.shape[1] - null_rank
    if representation not in ("null", "protected") or basis.shape[1] != expected:
        raise ValueError("NSCL compact basis disagrees with its declared null rank")
    q = basis.to(device=update.device, dtype=update.dtype)
    if representation == "null":
        result = (update @ q) @ q.T
    elif q.shape[1]:
        result = update - (update @ q) @ q.T
    else:
        result = update.clone()
    return result / math.sqrt(null_rank)


def _file_backed_covariance(covariance, directory):
    # Each finished module can be paged out while later matrices are built.
    # TemporaryFile unlinks the scratch file, including on worker termination.
    with tempfile.TemporaryFile(dir=directory) as scratch:
        scratch.truncate(covariance.numel() * covariance.element_size())
        mapping = mmap.mmap(scratch.fileno(), 0, access=mmap.ACCESS_WRITE)
    mapped = torch.frombuffer(mapping, dtype=covariance.dtype).view(covariance.shape)
    mapped.copy_(covariance)
    mapping.flush()
    mapping.madvise(mmap.MADV_DONTNEED)
    return mapped


class NSCLBasisStore:
    def __init__(self, alpha=10., protection_rank=None):
        _validate_options(alpha, protection_rank)
        self.alpha, self.protection_rank = float(alpha), protection_rank
        self.covariances, self.counts, self.bases = {}, {}, {}
        self.representations, self.null_ranks = {}, {}
        self.task_count = 0

    @torch.no_grad()
    def update(self, activations, device="cpu", *, covariance_dir=None):
        grouped = {}
        for key, rows in sorted(activations.items()):
            module, depth = key.rsplit("@ut", 1)
            grouped.setdefault(module, []).append((int(depth), rows))
        if not grouped or (self.covariances and grouped.keys() != self.covariances.keys()):
            raise ValueError("Every NSCL task must collect the same nonempty set of physical modules")
        covariances, counts, bases, representations, null_ranks, reports = {}, {}, {}, {}, {}, []
        for module, entries in grouped.items():
            entries.sort(key=lambda pair: pair[0])
            rows = torch.cat([row for _, row in entries], dim=0).to(device=device, dtype=torch.float64)
            if rows.ndim != 2 or not rows.numel() or not torch.isfinite(rows).all():
                raise ValueError(f"{module}: invalid NSCL activation rows")
            count, old_count = rows.shape[0], self.counts.get(module, 0)
            covariance = rows.T @ rows
            del rows
            if old_count:
                old = self.covariances[module].to(device=device)
                if old.shape != covariance.shape:
                    raise ValueError(f"{module}: NSCL input dimension changed")
                covariance.add_(old, alpha=old_count)
                del old
            covariance.div_(old_count + count)
            basis, representation, null_rank, details = select_projection(
                covariance, self.alpha, self.protection_rank)
            if covariance_dir is None:
                covariances[module] = covariance.cpu()
            else:
                covariances[module] = _file_backed_covariance(covariance, covariance_dir)
            counts[module] = old_count + count
            bases[module], representations[module], null_ranks[module] = basis, representation, null_rank
            reports.append(dict(layer=module, source_depths=[d for d, _ in entries],
                sampled_vectors=count, historical_vectors=old_count + count,
                old_rank=(self.covariances[module].shape[0] - self.null_ranks[module]) if old_count else 0,
                **details))
            del covariance
        self.covariances, self.counts, self.bases = covariances, counts, bases
        self.representations, self.null_ranks = representations, null_ranks
        self.task_count += 1
        return reports

    def storage_breakdown(self):
        return dict(covariance_bytes=sum(x.numel() * x.element_size() for x in self.covariances.values()),
                    basis_bytes=sum(x.numel() * x.element_size() for x in self.bases.values()))

    def storage_bytes(self):
        return sum(self.storage_breakdown().values())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = dict(format_version="adam_nscl_v1", alpha=self.alpha,
            protection_rank=self.protection_rank, task_count=self.task_count,
            covariances=self.covariances, counts=self.counts, bases=self.bases,
            representations=self.representations, null_ranks=self.null_ranks)
        # Write through a file path so PyTorch streams tensor storage directly.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".pending",
                                         delete=False) as pending:
            temporary = Path(pending.name)
            try:
                torch.save(state, temporary)
                os.fsync(pending.fileno())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, mmap=False):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
        if state.get("format_version") != "adam_nscl_v1":
            raise ValueError("Invalid Adam-NSCL state")
        store = cls(state["alpha"], state["protection_rank"])
        for field in ("task_count", "covariances", "counts", "bases", "representations", "null_ranks"):
            setattr(store, field, state[field])
        keys = store.covariances.keys()
        if any(getattr(store, name).keys() != keys for name in
               ("counts", "bases", "representations", "null_ranks")):
            raise ValueError("Adam-NSCL checkpoint module sets disagree")
        for key, covariance in store.covariances.items():
            q, rank, mode = store.bases[key], store.null_ranks[key], store.representations[key]
            dimension = covariance.shape[0]
            if (covariance.shape != (dimension, dimension) or covariance.dtype != torch.float64
                    or not torch.isfinite(covariance).all() or not torch.isfinite(q).all()
                    or store.counts[key] <= 0 or not 0 < rank <= dimension
                    or mode not in ("null", "protected")
                    or q.shape != (dimension, rank if mode == "null" else dimension - rank)
                    or (store.protection_rank is not None and dimension - rank != store.protection_rank)):
                raise ValueError(f"Invalid Adam-NSCL checkpoint module: {key}")
        return store


class NSCLUpdateProjection:
    """Build task-fixed update projections; no full weight copies or anchors."""
    def __init__(self, model, store, scope="all-linear", *, linears=None, decay_mode="coupled"):
        if decay_mode not in ("coupled", "decoupled"):
            raise ValueError("NSCL decay mode must be coupled or decoupled")
        self.decay_mode = decay_mode
        self.constraints = []  # Recovery reconstructs task-fixed bases from the store.
        self.projections = {}
        self.names = {}
        self.steps = 0
        self.max_relative_error = self.max_absolute_error = 0.
        selected = iter_full_linears(model, scope) if linears is None else linears
        for name, module in selected:
            if name not in store.bases:
                continue
            weight = module.weight
            q = store.bases[name].to(device=weight.device, dtype=weight.dtype)
            if weight.ndim != 2 or q.shape[0] != weight.shape[1]:
                raise ValueError(f"{name}: NSCL weight and basis dimensions differ")
            gram = q.T @ q
            if not torch.allclose(gram, torch.eye(q.shape[1], device=q.device, dtype=q.dtype), atol=1e-4, rtol=1e-4):
                raise ValueError(f"{name}: NSCL projection basis is not orthonormal")
            self.projections[weight] = (q, store.representations[name], store.null_ranks[name])
            self.names[weight] = name

    def make_optimizer(self, parameters, lr=1e-5, weight_decay=0., **kwargs):
        return NSCLAdam(parameters, lr=lr, weight_decay=weight_decay, projection=self,
                        decay_mode=self.decay_mode, **kwargs)

    @torch.no_grad()
    def apply(self, parameter, update):
        if parameter not in self.projections:
            return update
        q, mode, rank = self.projections[parameter]
        result = project_update(update, q, mode, rank)
        if mode == "protected":
            error = torch.linalg.vector_norm(result @ q)
        else:
            error = torch.linalg.vector_norm(result - (result @ q) @ q.T)
        relative = error / torch.linalg.vector_norm(result).clamp_min(1e-30)
        if not torch.isfinite(relative):
            raise FloatingPointError("Non-finite Adam-NSCL projection")
        self.max_absolute_error = max(self.max_absolute_error, float(error))
        self.max_relative_error = max(self.max_relative_error, float(relative))
        return result

    def after_step(self):
        self.steps += 1

    def diagnostics(self):
        return dict(optimizer_steps_checked=self.steps, protected_linear_weights=len(self.projections),
            max_update_basis_scaled_error=self.max_relative_error,
            max_update_basis_absolute_error=self.max_absolute_error,
            gradient_projection=False, adam_candidate_update_projection=True,
            post_optimizer_weight_projection=False,
            decay_mode=self.decay_mode,
            projector_normalization="1/sqrt(null_rank), released Frobenius normalization",
            history_union_ranks={self.names[p]: p.shape[1] - spec[2] for p, spec in self.projections.items()},
            null_ranks={self.names[p]: spec[2] for p, spec in self.projections.items()},
            gpu_projection_basis_bytes=sum(q.numel() * q.element_size() for q, _, _ in self.projections.values()))

    def state_dict(self):
        return dict(steps=self.steps, max_relative_error=self.max_relative_error,
                    max_absolute_error=self.max_absolute_error)

    def load_state_dict(self, state):
        for key in ("steps", "max_relative_error", "max_absolute_error"):
            setattr(self, key, state[key])


class NSCLAdam(Optimizer):
    """Released Adam candidate formula plus task-fixed normalized projection.

The epsilon placement and coupled L2 decay intentionally match the reference
optimizer, rather than silently substituting AdamW or modern Adam arithmetic.
"""
    def __init__(self, params, lr=1e-5, betas=(.9, .999), eps=1e-8,
                 weight_decay=0., projection=None, decay_mode="coupled"):
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid NSCL Adam learning rate or epsilon")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Invalid NSCL coupled weight decay")
        if len(betas) != 2 or any(not 0 <= value < 1 for value in betas):
            raise ValueError("Invalid NSCL Adam beta values")
        if decay_mode not in ("coupled", "decoupled"):
            raise ValueError("NSCL decay mode must be coupled or decoupled")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                     weight_decay=weight_decay, decay_mode=decay_mode))
        self.projection = projection

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Adam-NSCL does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(parameter),
                                 exp_avg_sq=torch.zeros_like(parameter))
                state["step"] += 1
                if group["weight_decay"] and group["decay_mode"] == "coupled":
                    gradient = gradient.add(parameter, alpha=group["weight_decay"])
                mean, square = state["exp_avg"], state["exp_avg_sq"]
                mean.mul_(beta1).add_(gradient, alpha=1 - beta1)
                square.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                correction1, correction2 = 1 - beta1 ** state["step"], 1 - beta2 ** state["step"]
                if group["decay_mode"] == "decoupled":
                    # Formal Ouro adaptation matches PyTorch AdamW candidate
                    # arithmetic, including its bias-corrected epsilon.
                    denominator = square.sqrt().div_(math.sqrt(correction2)).add_(group["eps"])
                    step_size = group["lr"] / correction1
                else:
                    denominator = square.sqrt().add_(group["eps"])
                    step_size = group["lr"] * math.sqrt(correction2) / correction1
                update = mean.div(denominator).mul_(-step_size)
                if group["weight_decay"] and group["decay_mode"] == "decoupled":
                    update.add_(parameter, alpha=-group["lr"] * group["weight_decay"])
                if self.projection is not None:
                    update = self.projection.apply(parameter, update)
                parameter.add_(update)
        return loss


# Short alias retained for standalone diagnostics and launcher scripts.
NSCLStore = NSCLBasisStore
