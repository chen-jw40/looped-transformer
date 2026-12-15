"""Released GPM activation memory and pre-optimizer gradient projection.

Ouro adaptation: pool raw input rows from every use of a physical linear,
grow one append-only basis per physical module, and project the accumulated
shared gradient before AdamW. There is no fixed rank cap, depth weighting,
historical spectral reselection, or post-optimizer weight projection.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ouro_pipeline.projected_full import iter_full_linears
from ouro_pipeline.subspace import FullDepthActivationCollector

REFERENCE_COMMIT = '1a238ec9d2ca30bae8fd1707f161cc6bd093c72a'
REFERENCE_URL = f'https://github.com/sahagobinda/GPM/blob/{REFERENCE_COMMIT}/main_pmnist.py'
PAPER_URL = 'https://arxiv.org/abs/2103.09762'


class GPMActivationCollector(FullDepthActivationCollector):
    """Repeated decoder modules use all loops; shared heads use the final exit."""
    def __init__(self,*args,loops=4,**kwargs):
        self.loops=loops
        super().__init__(*args,**kwargs)

    def _record(self,key,value):
        module,depth=key.rsplit('@ut',1)
        if not module.startswith('layers.') and int(depth)!=self.loops-1:
            return
        super()._record(key,value)


def _svd(matrix):
    # The release uses NumPy/LAPACK SVD. CUDA's default Jacobi driver can
    # return poorly orthogonal vectors on these large activation matrices.
    # Use the accuracy-oriented QR driver rather than waiting for a solver
    # exception: the observed bad output did not raise LinAlgError.
    try:
        options = {'driver': 'gesvd'} if matrix.device.type == 'cuda' else {}
        u, s, _ = torch.linalg.svd(matrix, full_matrices=False, **options)
    except torch.linalg.LinAlgError:
        if matrix.device.type != 'cuda':
            raise
        # Fall back to the author's NumPy backend, with FP64 working arrays.
        # This is slower, but preserves the SVD and energy selection rules.
        import numpy as np
        u, s, _ = np.linalg.svd(matrix.detach().cpu().double().numpy(), full_matrices=False)
        u = torch.from_numpy(u).to(device=matrix.device, dtype=matrix.dtype)
        s = torch.from_numpy(s).to(device=matrix.device, dtype=matrix.dtype)
    return u, s


@torch.no_grad()
def update_memory(rows, old, threshold=.95, max_rank=None):
    """Use the released first-task rank rule and subsequent residual rule.

    The released first task counts cumulative energy strictly below threshold;
    it omits the crossing component. Subsequent tasks append until threshold
    is reached. This boundary convention is preserved and reported explicitly.
    Global trace normalization leaves both rules and pooled depth weights intact.
    """
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('GPM energy threshold must be finite and in (0,1)')
    if max_rank is not None and (not isinstance(max_rank, int) or isinstance(max_rank, bool) or max_rank <= 0):
        raise ValueError('GPM rank cap must be a positive integer or None')
    if rows.ndim != 2 or not rows.numel() or not torch.isfinite(rows).all():
        raise ValueError('Expected finite nonempty activation rows')
    dtype = torch.float64 if rows.dtype == torch.float64 else torch.float32
    x = rows.to(dtype=dtype)
    previous = x.new_empty(x.shape[1], 0) if old is None else old.to(device=x.device, dtype=dtype)
    if previous.ndim != 2 or previous.shape[0] != x.shape[1]:
        raise ValueError('GPM history input dimension changed')
    norm = torch.linalg.vector_norm(x)
    if not torch.isfinite(norm):
        raise FloatingPointError('Non-finite GPM activation energy')
    old_rank = previous.shape[1]
    limit = min(x.shape[1], max_rank) if max_rank is not None else x.shape[1]
    if old_rank > limit:
        raise ValueError('Existing GPM memory exceeds the requested cap; do not silently truncate old memory')
    budget = dict(rank_cap=max_rank, budget_policy='append-only; stop when full') if max_rank is not None else {}
    if norm == 0:
        return previous.cpu(), dict(old_rank=old_rank, added_rank=0, new_rank=old_rank,
            threshold=threshold, covered_fraction=1., zero_energy=True, **budget)
    x = x / norm
    total = x.double().square().sum()
    first = old is None
    residual = x if not old_rank else x - (x @ previous) @ previous.T
    covered = (1-residual.double().square().sum()/total).clamp(0,1)
    capacity = limit-old_rank
    if not first and (covered >= threshold or capacity == 0):
        return previous.cpu(), dict(old_rank=old_rank, added_rank=0, new_rank=old_rank,
            threshold=threshold, covered_fraction=float(covered), zero_energy=False,
            threshold_satisfied=bool(covered >= threshold), budget_saturated=capacity == 0, **budget)
    u, singular = _svd(residual.T)
    cumulative = singular.double().square().cumsum(0)/total
    if first:
        added = int((cumulative < threshold).sum())
    else:
        target = threshold-float(covered)
        added = min(int(torch.searchsorted(cumulative, target))+1, len(singular))
    added = min(added,capacity)
    candidate = u[:,:added]
    if added:
        # Also orthonormalize the FIRST task's vectors. Previously only later
        # appends received this cleanup, allowing inaccurate CUDA SVD output
        # to enter memory. QR preserves the selected span and rank; retained
        # historical columns are never replaced.
        if old_rank:
            for _ in range(2):
                candidate -= previous @ (previous.T @ candidate)
        candidate = torch.linalg.qr(candidate, mode='reduced')[0]
    basis = torch.cat([previous,candidate],dim=1)
    gram = basis.T @ basis
    identity = torch.eye(basis.shape[1], device=basis.device, dtype=basis.dtype)
    orthogonality_error = float((gram - identity).abs().max()) if gram.numel() else 0.
    if not torch.allclose(gram, identity, atol=1e-4, rtol=1e-4):
        raise FloatingPointError('GPM memory lost orthonormality during its update')
    remaining = x-(x@basis)@basis.T
    fraction = float((1-remaining.double().square().sum()/total).clamp(0,1))
    return basis.cpu(), dict(old_rank=old_rank, added_rank=added, new_rank=basis.shape[1],
        threshold=threshold, covered_fraction=fraction, zero_energy=False,
        released_first_task_rule=first, threshold_satisfied=fraction>=threshold,
        max_orthogonality_error=orthogonality_error,
        new_direction_cleanup='QR; selected rank/span and old columns preserved',
        budget_saturated=basis.shape[1] == limit, **budget)


class GPMBasisStore:
    def __init__(self, threshold=.95, max_rank=None):
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError('GPM energy threshold must be finite and in (0,1)')
        self.threshold=threshold
        if max_rank is not None and (not isinstance(max_rank, int) or isinstance(max_rank, bool) or max_rank <= 0):
            raise ValueError('GPM rank cap must be a positive integer or None')
        self.max_rank=max_rank
        self.bases={}
        self.task_count=0

    def update(self, activations, device='cpu'):
        grouped={}
        for key in sorted(activations):
            module,depth=key.rsplit('@ut',1)
            grouped.setdefault(module,[]).append((int(depth),activations[key]))
        if self.bases and grouped.keys()!=self.bases.keys():
            raise ValueError('Every GPM task must collect the same physical modules')
        updated={};reports=[]
        for module,entries in grouped.items():
            entries.sort(key=lambda item:item[0])
            rows=torch.cat([x for _,x in entries],dim=0).to(device)
            q,details=update_memory(rows,self.bases.get(module),self.threshold,self.max_rank)
            updated[module]=q
            reports.append(dict(layer=module,source_depths=[d for d,_ in entries],
                sampled_vectors=rows.shape[0],**details))
        if not updated:
            raise ValueError('Empty GPM activations')
        self.bases=updated
        self.task_count+=1
        return reports

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        state=dict(format_version='gpm_v1',threshold=self.threshold,task_count=self.task_count,bases=self.bases)
        if self.max_rank is not None:state['max_rank']=self.max_rank
        torch.save(state,path)

    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('format_version')!='gpm_v1':raise ValueError('Invalid GPM state')
        store=cls(state['threshold'],state.get('max_rank'));store.bases=state['bases'];store.task_count=state['task_count']
        if store.max_rank is not None and any(q.shape[1]>store.max_rank for q in store.bases.values()):
            raise ValueError('Saved GPM state exceeds its declared cap')
        return store

    def storage_bytes(self):
        return sum(q.numel()*q.element_size() for q in self.bases.values())


class GPMGradientProjection:
    """Project G, then let AdamW act normally; do not constrain its weight step."""
    def __init__(self,model,bases,scope='all-linear',*,linears=None):
        self.constraints=[];self.steps=0
        self.max_relative_error=0.;self.max_absolute_error=0.
        for key,module in (iter_full_linears(model,scope) if linears is None else linears):
            if key not in bases or not bases[key].numel():continue
            q=bases[key].to(device=module.weight.device,dtype=torch.float32)
            if module.weight.dtype!=torch.float32 or q.shape[0]!=module.weight.shape[1]:
                raise ValueError('GPM projection requires matching FP32 weights and bases')
            if not torch.allclose(q.T@q,torch.eye(q.shape[1],device=q.device),atol=1e-4,rtol=1e-4):
                raise ValueError('GPM history is not orthonormal')
            # Six-slot interface remains compatible with optimizer recovery;
            # no weight targets or bias constraints are stored by GPM.
            self.constraints.append((key,module.weight,q,module.weight.new_empty(0),None,None))

    @torch.no_grad()
    def before_step(self):
        for _,weight,q,_,_,_ in self.constraints:
            g=weight.grad
            if g is None:continue
            with torch.autocast(device_type=weight.device.type,enabled=False):
                scale=torch.linalg.vector_norm(g).clamp_min(1e-30)
                g.sub_((g@q)@q.T)
                error=torch.linalg.vector_norm(g@q)
                if not torch.isfinite(error):raise FloatingPointError('Non-finite GPM projected gradient')
                self.max_absolute_error=max(self.max_absolute_error,float(error))
                self.max_relative_error=max(self.max_relative_error,float(error/scale))

    def after_step(self):
        self.steps+=1

    def diagnostics(self):
        return dict(optimizer_steps_checked=self.steps,protected_linear_weights=len(self.constraints),
            history_ranks={key:q.shape[1] for key,_,q,_,_,_ in self.constraints},
            max_gradient_basis_scaled_error=self.max_relative_error,
            max_gradient_basis_absolute_error=self.max_absolute_error,
            gradient_projection='before AdamW',post_optimizer_weight_projection=False)
