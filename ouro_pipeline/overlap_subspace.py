"""Task-entry, forward-only selection against new/old cross-depth input overlap.

Keep Joint's historical spectra and rank. Replace a bounded number of columns
only when mean cross-depth residual overlap decreases and every historical
depth retains its prescribed fraction of Joint coverage. This is a frozen-input
proxy, not signed gradient interference or an end-to-end retention guarantee.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch


def paired_current_covariances(current, pair_mode):
    """For each old depth, return the normalized sum of paired new covariances."""
    k = current.shape[0]
    if k < 2 or pair_mode not in {"cross", "same", "all"}:
        raise ValueError("Overlap selection requires >=2 depths and cross/same/all pairs")
    if pair_mode == "cross":
        return (current.sum(0)[None] - current) / (k * (k - 1))
    if pair_mode == "same":
        return current / k
    return current.sum(0)[None].expand_as(current) / k**2


def overlap_objective(old, paired_new, residual):
    return (old * (residual @ paired_new @ residual).transpose(-1, -2)).sum()


def coverage(old, q):
    return (q[None] * (old @ q)).sum((1, 2))


@torch.no_grad()
def select_overlap(histories, current_rows, reference, *, pair_mode="cross",
                   coverage_floor=.95, swap_fraction=.25, device="cpu"):
    if (len(histories) != len(current_rows) or len(histories) < 2
            or not math.isfinite(coverage_floor) or not 0 < coverage_floor <= 1
            or not math.isfinite(swap_fraction) or not 0 <= swap_fraction <= 1):
        raise ValueError("Invalid overlap depths, coverage floor, or swap fraction")
    d, rank = reference.shape
    if (not rank or not torch.isfinite(reference).all()
            or not torch.allclose(reference.T @ reference, torch.eye(rank), atol=1e-4, rtol=1e-4)):
        raise ValueError("Expected a nonempty orthonormal CPU reference basis")
    for h, x in zip(histories, current_rows):
        if (h["basis"].shape[0] != d or x.ndim != 2 or x.shape[1] != d
                or not x.numel() or not torch.isfinite(x).all() or x.norm() <= 0):
            raise ValueError("Invalid or zero-energy current activation rows")

    # QR may include unused completion directions when the candidate bank is
    # rank deficient. All proposals remain projections of the original bank.
    bank = torch.cat([h["basis"].to(device=device, dtype=torch.float64) for h in histories], dim=1)
    frame, _ = torch.linalg.qr(bank, mode="reduced")
    candidates = frame.T @ bank
    q = frame.T @ reference.to(device=device, dtype=torch.float64)
    if not torch.allclose(q.T @ q, torch.eye(rank, device=device, dtype=q.dtype), atol=2e-5, rtol=2e-5):
        raise ValueError("Reference is outside the historical candidate span")
    q, _ = torch.linalg.qr(q, mode="reduced")
    old, current = [], []
    for h, x in zip(histories, current_rows):
        u = frame.T @ h["basis"].to(frame)
        eigenvalues = h["eigenvalues"].to(frame) / max(h["full_trace"], 1e-30)
        old.append((u * eigenvalues) @ u.T)
        rows = x.to(frame)
        projected = (rows / rows.norm()) @ frame
        current.append(projected.T @ projected)
    old, current = torch.stack(old), torch.stack(current)
    paired_new = paired_current_covariances(current, pair_mode)
    identity = torch.eye(frame.shape[1], dtype=frame.dtype, device=device)
    residual = identity - q @ q.T
    before = overlap_objective(old, paired_new, residual)
    value = before.clone()
    baseline_coverage = coverage(old, q)
    covered = baseline_coverage.clone()
    floor = coverage_floor * baseline_coverage
    max_swaps = math.ceil(rank * swap_fraction)
    swaps = []
    attempted = 0
    # Deterministic single coordinate sweep, weakest historical columns first.
    column_energy = (q * (old.mean(0) @ q)).sum(0)
    order = column_energy.argsort(stable=True).tolist()
    tolerance = max(1e-12, abs(float(before)) * 1e-8)
    for slot in order:
        if len(swaps) >= max_swaps:
            break
        attempted += 1
        u = q[:, slot]
        free = residual + torch.outer(u, u)
        proposals = free @ candidates
        norms = proposals.norm(dim=0)
        valid = norms.square() > 1e-6
        proposals /= norms.clamp_min(1e-15)[None]
        old_proposals = old @ proposals
        new_proposals = paired_new @ proposals
        old_energy = (proposals[None] * old_proposals).sum(1)
        new_energy = (proposals[None] * new_proposals).sum(1)
        cross_term = (old_proposals * (free @ new_proposals)).sum((0, 1))
        free_value = overlap_objective(old, paired_new, free)
        trials = free_value - 2 * cross_term + (old_energy * new_energy).sum(0)
        removed_coverage = (u[None] * (old @ u)).sum(1)
        trial_coverage = covered[:, None] - removed_coverage[:, None] + old_energy
        valid &= (trial_coverage >= floor[:, None] - 1e-10).all(0)
        trials.masked_fill_(~valid, torch.inf)
        index = int(trials.argmin())
        if float(trials[index]) >= float(value) - tolerance:
            continue
        trial_q = q.clone()
        trial_q[:, slot] = proposals[:, index]
        trial_q, _ = torch.linalg.qr(trial_q, mode="reduced")
        trial_residual = identity - trial_q @ trial_q.T
        actual = overlap_objective(old, paired_new, trial_residual)
        actual_coverage = coverage(old, trial_q)
        if (float(actual) >= float(value) - tolerance
                or bool((actual_coverage < floor - 1e-10).any())):
            continue
        swaps.append(dict(slot=slot, candidate=index, objective_before=float(value), objective_after=float(actual)))
        q, residual, value, covered = trial_q, trial_residual, actual, actual_coverage

    selected = (frame @ q).float().cpu() if swaps else reference.clone()
    # Check the actual exported FP32 basis, and retain the reference on failure.
    actual_q = frame.T @ selected.to(frame)
    after = overlap_objective(old, paired_new, identity - actual_q @ actual_q.T)
    after_coverage = coverage(old, actual_q)
    orth_error = float((selected.T @ selected - torch.eye(rank)).abs().max())
    accepted = (torch.isfinite(selected).all() and orth_error < 1e-4
                and float(after) <= float(before) + 1e-9
                and bool((after_coverage >= floor - 1e-7).all()))
    fallback = not bool(accepted)
    if fallback:
        selected, after, after_coverage = reference.clone(), before, baseline_coverage
    return selected, dict(
        pair_mode=pair_mode, reference_rank=rank, new_rank=selected.shape[1],
        candidate_count=bank.shape[1], reduced_dimension=frame.shape[1],
        coverage_floor_fraction=coverage_floor, swap_fraction=swap_fraction,
        max_swaps=max_swaps, attempted_slots=attempted, accepted_swaps=0 if fallback else len(swaps),
        proposed_swaps=swaps, fallback=fallback,
        objective_before=float(before), objective_after=float(after),
        relative_objective_reduction=float((before - after) / before.clamp_min(1e-30)),
        coverage_before=baseline_coverage.tolist(), coverage_after=after_coverage.tolist(),
        projector_overlap=float((reference.T @ selected).double().square().sum() / rank),
        max_orthogonality_error=float((selected.T @ selected - torch.eye(rank)).abs().max()),
    )


@torch.no_grad()
def select_store(store, activations, *, pair_mode="cross", coverage_floor=.95,
                 swap_fraction=.25, device="cpu"):
    if set(activations) != set(store.history):
        raise ValueError("Current and historical module/depth keys must match")
    selected, reports = {}, []
    for module, reference in store.bases.items():
        started = time.perf_counter()
        entries = sorted((int(key.rsplit("@ut", 1)[1]), key) for key in store.history
                         if key.rsplit("@ut", 1)[0] == module)
        if not module.startswith("layers."):
            selected[module] = reference.clone()
            reports.append(dict(layer=module, selection="unchanged_joint_head", new_rank=reference.shape[1]))
            continue
        if [d for d, _ in entries] != list(range(len(entries))):
            raise ValueError(f"{module}: non-contiguous depths")
        q, report = select_overlap([store.history[key] for _, key in entries],
                                  [activations[key] for _, key in entries], reference,
                                  pair_mode=pair_mode, coverage_floor=coverage_floor,
                                  swap_fraction=swap_fraction, device=device)
        selected[module] = q
        reports.append(dict(layer=module, source_depths=[d for d, _ in entries],
                            sampled_vectors=[activations[key].shape[0] for _, key in entries],
                            selection_seconds=time.perf_counter() - started, **report))
        if len(reports) % 20 == 0:
            print(f"Overlap selection: {len(reports)}/{len(store.bases)} modules", flush=True)
    return selected, reports


def save_selection(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_selection(path, config, task, stage, store):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format_version") != "overlap_entry_v1" or payload["config"] != config
            or payload["task"] != task or payload["stage"] != stage
            or set(payload["bases"]) != set(store.bases)
            or any(h["task_count"] != stage - 1 for h in store.history.values())):
        raise ValueError("Saved overlap selection does not match task/config/history")
    for key, q in payload["bases"].items():
        if (q.shape != store.bases[key].shape or not torch.isfinite(q).all()
                or not torch.allclose(q.T @ q, torch.eye(q.shape[1]), atol=1e-4, rtol=1e-4)):
            raise ValueError(f"{key}: invalid saved overlap basis")
    return payload["bases"], payload["report"]
