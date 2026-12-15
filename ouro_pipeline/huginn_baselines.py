"""Additional continual baselines on the frozen Huginn SuperNI protocol.

Only architecture-specific target discovery and tokenized Fisher collection live
here. The mathematical methods are shared with the existing Ouro baselines.
"""
from contextlib import contextmanager, nullcontext
import gc
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ouro_pipeline import huginn_superni as s
from ouro_pipeline.huginn import HuginnActivationCollector, physical_linears
from ouro_pipeline.adaptive_subspace import AdaptiveBasisStore
from ouro_pipeline.random_subspace import RandomBasisStore
from ouro_pipeline.gpm import GPMBasisStore, GPMGradientProjection
from ouro_pipeline.nscl import NSCLBasisStore, NSCLUpdateProjection
from ouro_pipeline.osft import StageOSFT
from ouro_pipeline.ewc import ContinualEWC, _fisher_mode
from ouro_pipeline.olora import ContinualOLoRA
from ouro_pipeline.lora import ContinualLoRA
from ouro_pipeline.ella import ContinualELLA
from ouro_pipeline.gorp import ContinualGORP

VARIANTS = ('local', 'random', 'gpm', 'nscl', 'ewc', 'osft', 'lora', 'olora', 'gorp', 'ella')
ADAPTERS = ('lora', 'olora', 'gorp', 'ella')


def dense(weight):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device='meta')
    layer.weight = nn.Parameter(weight)
    return layer


def replace(model, name, module):
    parent, _, leaf = name.rpartition('.')
    setattr(model.get_submodule(parent), leaf, module)


class FusedQV(nn.Module):
    """Retain the original fused GEMM; separate q/v modules represent deltas."""
    def __init__(self, linear, chunks):
        super().__init__()
        assert linear.bias is None and sum(chunks) == linear.out_features
        self.base, self.chunks = linear, list(chunks)
        self.q_proj = dense(linear.weight.new_zeros((chunks[0], linear.in_features)))
        self.v_proj = dense(linear.weight.new_zeros((chunks[2], linear.in_features)))

    def forward(self, x):
        q, k, v = self.base(x).split(self.chunks, dim=-1)
        return torch.cat((q + self.q_proj(x), k, v + self.v_proj(x)), dim=-1)

    def to_linear(self):
        # Called inside ContinualOLoRA.dense_export(), with dense delta modules.
        weight = self.base.weight.detach().clone()
        weight[:self.chunks[0]].add_(self.q_proj.weight)
        weight[-self.chunks[2]:].add_(self.v_proj.weight)
        return dense(weight).requires_grad_(False).train(self.training)


class FusedGate(nn.Module):
    """Only the SiLU gate half is trainable for GORP; preserve one fused GEMM."""
    def __init__(self, linear):
        super().__init__()
        assert linear.bias is None and linear.out_features % 2 == 0
        gate, up = linear.weight.detach().chunk(2, dim=0)
        self.gate_proj = dense(gate.clone())
        self.up_proj = dense(up.clone()).requires_grad_(False)

    def forward(self, x):
        return F.linear(x, torch.cat((self.gate_proj.weight, self.up_proj.weight)))

    def to_linear(self):
        return dense(torch.cat((self.gate_proj.weight, self.up_proj.weight))).train(self.training)


class HuginnAdapters:
    def __init__(self, model, config):
        self.model, self.variant, self.fused = model, config['variant'], {}
        targets, gates = [], []
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and name.endswith('.attn.Wqkv'):
                attn = model.get_submodule(name.rsplit('.', 1)[0])
                wrapper = FusedQV(module, attn.chunks)
                replace(model, name, wrapper); self.fused[name] = wrapper
                targets.extend((name + '.' + part, getattr(wrapper, part)) for part in ('q_proj', 'v_proj'))
            elif self.variant == 'gorp' and isinstance(module, nn.Linear) and name.endswith('.mlp.fc'):
                wrapper = FusedGate(module)
                replace(model, name, wrapper); self.fused[name] = wrapper
                gates.append((name + '.gate_proj', wrapper.gate_proj))
        kwargs = dict(rank=config['lora_rank'], alpha=config['lora_alpha'],
                      dropout=config['lora_dropout'], targets=targets)
        if self.variant == 'lora':
            self.controller = ContinualLoRA(model, **kwargs)
        elif self.variant == 'olora':
            self.controller = ContinualOLoRA(model, **kwargs,
                orthogonality_weight=config['olora_orthogonality_weight'], norm_weight=config['olora_norm_weight'])
        elif self.variant == 'ella':
            self.controller = ContinualELLA(model, **kwargs, coefficient=config['ella_lambda'])
        else:
            self.controller = ContinualGORP(model, **kwargs, gates=gates,
                projection_rank=config['gorp_rank'], refresh_gap=config['gorp_projection_gap'],
                scale=config['gorp_scale'], energy=config['gorp_energy_threshold'])

    @contextmanager
    def dense_export(self):
        with self.controller.dense_export():
            try:
                for name, module in self.fused.items():
                    replace(self.model, name, module.to_linear())
                yield
            finally:
                for name, module in self.fused.items():
                    replace(self.model, name, module)


def new_store(config):
    variant = config['variant']
    if variant == 'local':
        return AdaptiveBasisStore(config['history_rank'], 'joint_local', 'randomized')
    if variant == 'random':
        return RandomBasisStore(config['history_rank'], 'randomized', config['seed'])
    if variant == 'gpm':
        return GPMBasisStore(config['gpm_energy_threshold'], config['protection_rank'])
    if variant == 'nscl':
        return NSCLBasisStore(config['nscl_alpha'], config['protection_rank'])
    return None


def make_controller(model, store, config, stage, adapters=None):
    variant = config['variant']
    if variant in ('local', 'random'):
        return s.make_projection(model, store)
    if variant == 'gpm':
        return GPMGradientProjection(model, store.bases, linears=physical_linears(model))
    if variant == 'nscl':
        return NSCLUpdateProjection(model, store, linears=physical_linears(model), decay_mode=config['nscl_decay_mode'])
    if variant == 'osft':
        names = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, nn.Linear) and name.endswith(('.attn.Wqkv', '.attn.proj', '.mlp.fc', '.mlp.proj'))]
        return StageOSFT(model, stage, len(config['tasks']), config['osft_tolerance'], linears=names)
    return adapters.controller if variant == 'gorp' else None


def update_store(model, tokenizer, rows, config, store, stage):
    chosen = random.Random(config['seed']).sample(rows, min(config['stat_samples'], len(rows)))
    device = next(model.parameters()).device
    model.eval(); started = time.perf_counter()
    with s.isolated_rng(config['seed'] + 100000 + stage), HuginnActivationCollector(
            model, config['loops'], 'all', config['stat_vectors_per_layer'], config['stat_vectors_per_call']) as collector:
        for row in chosen:
            ids = torch.tensor([row['prompt']], device=device)
            mask = torch.ones_like(ids)
            collector.set_batch(ids, mask, tokenizer.all_special_ids)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16,
                                                enabled=device.type == 'cuda', cache_enabled=False):
                model(input_ids=ids, attention_mask=mask)
        activations = collector.tensors()
    collected = time.perf_counter() - started
    with s.isolated_rng(config['seed'] + 1000 * stage):
        if isinstance(store, (GPMBasisStore, NSCLBasisStore)):
            updates = store.update(activations, device=device)
        else:
            updates = store.update(activations, config['protection_rank'], device=device)
    return dict(collection_seconds=collected, total_seconds=time.perf_counter() - started,
                activation_keys=sorted(activations), sampled_ids=[r['id'] for r in chosen],
                updates=updates, state_tensor_bytes=store.storage_bytes())


def collect_fisher(controller, tokenizer, rows, config, stage):
    model = controller.model; device = next(model.parameters()).device
    selected = random.Random(config['seed']).sample(rows, min(config['ewc_fisher_samples'], len(rows)))
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    fisher = {name: torch.zeros_like(p) for name, p in parameters.items()}
    started = time.perf_counter(); used = set()
    try:
        with s.isolated_rng(config['seed'] + 200000 + stage), _fisher_mode(model), torch.enable_grad():
            for row in selected:
                model.zero_grad(set_to_none=True)
                batch = s.collate([row], tokenizer, device)
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == 'cuda', cache_enabled=False):
                    loss, logits = s.final_exit_loss(model, batch, config['loops'])
                    del logits
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite Fisher loss')
                loss.backward()
                for name, parameter in parameters.items():
                    if parameter.grad is not None:
                        if not torch.isfinite(parameter.grad).all():
                            raise FloatingPointError(f'Nonfinite Fisher gradient: {name}')
                        fisher[name].addcmul_(parameter.grad, parameter.grad, value=1 / len(selected))
                        used.add(name)
                del loss, batch
    finally:
        model.zero_grad(set_to_none=True)
    controller.consolidate(fisher)
    return dict(split='train', samples=len(selected), sampled_ids=[r['id'] for r in selected],
                historical_tasks=controller.tasks, seconds=time.perf_counter() - started,
                parameters_without_gradient=sorted(parameters.keys() - used))


def run(config):
    assert config['variant'] in VARIANTS
    from scripts.parameters import REPO_ROOT
    root = Path(config['output_dir'])
    assert root.resolve().is_relative_to((REPO_ROOT / 'runs').resolve())
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'summary.json'
    summary = s.read(path) if path.exists() else dict(config=config, training=[], stages=[], evaluations={},
        stage_status={}, training_status='running', benchmark='SuperNI15',
        precision='FP32 model/optimizer; BF16 autocast; TF32 disabled',
        data_sources=s.read(config['data_manifest']), primary_metric='first-reference stemmed ROUGE-L,0-100')
    assert summary['config'] == config
    if summary['training_status'] == 'complete':
        return
    random.seed(config['seed']); torch.manual_seed(config['seed']); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    completed = len(summary['stages']); variant = config['variant']
    key = summary['stages'][-1]['checkpoint_name'] if completed else None
    source = root / 'checkpoints' / key if completed and variant not in ADAPTERS else config['model']
    model = s.load_huginn(source, config['loops'], config['backprop_depth'])
    tokenizer = s.load_tokenizer(config['model']); tokens = s.read(config['tokens'])
    store = new_store(config)
    adapters = HuginnAdapters(model, config) if variant in ADAPTERS else None
    ewc = ContinualEWC(model, config['ewc_lambda']) if variant == 'ewc' else None
    if completed:
        if store is not None:
            store = type(store).load(root / 'bases' / f'{key}.pt')
        if adapters:
            adapters.controller.load_adapter_state(torch.load(root / 'adapters' / f'{key}.pt', map_location='cpu', weights_only=True))
        if ewc:
            ewc.load(root / 'ewc' / f'{key}.pt')
        s.restore_rng(torch.load(root / 'continuation' / f'{key}.pt', map_location='cpu', weights_only=False))
    summary['training_status'] = 'running'; summary.pop('training_error', None)
    s.save_json(path, summary)
    try:
        if completed:
            with adapters.dense_export() if adapters else nullcontext():
                s.evaluate_stage(model, tokenizer, config, summary, tokens, completed)
        for stage, task in enumerate(config['tasks'], 1):
            if stage <= completed:
                continue
            summary['current_training_stage'] = dict(stage=stage, task=task, status='running')
            s.save_json(path, summary)
            if adapters:
                adapters.controller.begin_task(stage)
            controller = make_controller(model, store, config, stage, adapters)
            regularizer = ewc or (adapters.controller if variant in ('olora', 'ella') else None)
            torch.cuda.reset_peak_memory_stats()
            report = s.train_task(model, tokenizer, tokens[task]['train'], config, task, controller, regularizer=regularizer)
            if variant == 'osft':
                controller.materialize()
            if adapters:
                report['adapter_diagnostics'] = adapters.controller.diagnostics()
                adapters.controller.consolidate()
            del controller; gc.collect(); torch.cuda.empty_cache()
            if ewc:
                report['ewc_fisher'] = collect_fisher(ewc, tokenizer, tokens[task]['train'], config, stage)
            key = f'{stage:02d}_after_{task}'; target = root / 'checkpoints' / key
            for pending in (target, target.with_name(target.name + '.pending')):
                if pending.exists():
                    quarantine = root / 'recovery/uncommitted'; quarantine.mkdir(parents=True, exist_ok=True)
                    pending.rename(quarantine / (pending.name + f'.{time.time_ns()}'))
            with adapters.dense_export() if adapters else nullcontext():
                s.export_model(model, tokenizer, target, config['model'])
            row = dict(stage=stage, task=task, checkpoint=str(target), checkpoint_name=key)
            if store is not None:
                row['basis_update'] = update_store(model, tokenizer, tokens[task]['train'], config, store, stage)
                store.save(root / 'bases' / f'{key}.pt')
            if adapters:
                state_path = root / 'adapters' / f'{key}.pt'
                s.save_torch(state_path, adapters.controller.adapter_state()); row['adapter_factors'] = str(state_path)
            if ewc:
                state_path = root / 'ewc' / f'{key}.pt'; ewc.save(state_path); row['ewc_state'] = str(state_path)
            s.save_torch(root / 'continuation' / f'{key}.pt', s.rng_state())
            report.update(stage=stage, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            summary['training'].append(report); summary['stages'].append(row)
            summary['current_training_stage']['status'] = 'complete'; s.save_json(path, summary)
            (root / 'recovery' / f'{task}.pt').unlink(missing_ok=True)
            with adapters.dense_export() if adapters else nullcontext():
                s.evaluate_stage(model, tokenizer, config, summary, tokens, stage)
            if s.deadline():
                raise s.Paused('Stage and full test committed at allocation deadline')
        summary['training_status'] = 'complete'; s.save_json(path, summary)
        s.save_json(root / 'paper_metrics.json', dict(**s.score(summary),
            multi_reference=s.score(summary, 'rougeL_multi_ref'), source_summary=str(path), source_summary_sha256=s.digest(path)))
    except BaseException as error:
        summary.update(training_status='paused' if isinstance(error, s.Paused) else 'failed',
                       training_error=f'{type(error).__name__}: {error}')
        s.save_json(path, summary)
        raise


if __name__ == '__main__':
    import sys
    try:
        run(s.read(sys.argv[1]))
    except s.Paused as error:
        print(str(error), flush=True)
        sys.exit(75)
