"""Frozen SuperNI protocol for Huginn, with optimizer and prediction recovery."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import string
import time

import torch

from ouro_pipeline.adaptive_subspace import AdaptiveBasisStore
from ouro_pipeline.huginn import (HuginnActivationCollector, export_model, greedy_predictions,
                                  load_huginn, load_tokenizer, physical_linears)
from ouro_pipeline.modeling import final_exit_loss
from ouro_pipeline.projected_full import HistoricalFullWeightProjection
from ouro_pipeline.subspace import BasisStore
from ouro_pipeline.superni_rouge.rouge_scorer import RougeScorer


class Paused(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(value, f); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rng_state():
    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def isolated_rng(seed):
    prior = rng_state()
    random.seed(seed); torch.manual_seed(seed)
    try:
        yield
    finally:
        restore_rng(prior)


def deadline():
    pause_dir = os.environ.get('DORY_PAUSE_DIR')
    return (time.time() >= float(os.environ.get('HUGINN_DEADLINE', 'inf'))
            or bool(pause_dir and next(Path(pause_dir).glob('*.json'), None)))


def collate(rows, tokenizer, device):
    sequences = [r['prompt'] + r['answer'] + [tokenizer.eos_token_id] for r in rows]
    ids = torch.full((len(rows), max(map(len, sequences))), tokenizer.pad_token_id,
                     dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (row, seq) in enumerate(zip(rows, sequences)):
        ids[i, :len(seq)] = torch.tensor(seq, device=device)
        labels[i, len(row['prompt']):len(seq)] = ids[i, len(row['prompt']):len(seq)]
        mask[i, :len(seq)] = 1
    return dict(input_ids=ids, attention_mask=mask, labels=labels)


def epoch_windows(rows, seed, epoch, micro_batch=4, accumulation=32):
    indices = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(indices)
    batches = [indices[i:i + micro_batch] for i in range(0, len(indices), micro_batch)]
    for start in range(0, len(batches), accumulation):
        yield batches[start:start + accumulation]


def projection_payload(projection):
    if projection is None:
        return None
    if hasattr(projection, 'state_dict'):
        return dict(format='controller_state_v1', state=projection.state_dict())
    return dict(constraints=[(key, q, target, bias_target)
        for key, _, q, target, _, bias_target in projection.constraints],
        steps=projection.steps, relative=projection.max_relative_error,
        absolute=projection.max_absolute_error)


def restore_projection(projection, state):
    if state is None:
        assert projection is None
        return
    assert projection is not None
    if state.get('format') == 'controller_state_v1':
        projection.load_state_dict(state['state'])
        return
    assert [x[0] for x in state['constraints']] == [x[0] for x in projection.constraints]
    with torch.no_grad():
        for (_, _, q, target, _, bias), (_, saved_q, saved_target, saved_bias) in zip(
                projection.constraints, state['constraints']):
            q.copy_(saved_q); target.copy_(saved_target)
            if bias is not None:
                bias.copy_(saved_bias)
    projection.steps = state['steps']
    projection.max_relative_error = state['relative']
    projection.max_absolute_error = state['absolute']


def accumulate_window(model, tokenizer, rows, window, config, location, *, device, regularizer):
    """Accumulate and validate without committing optimizer or progress changes."""
    losses = []
    for indices in window:
        batch = collate([rows[i] for i in indices], tokenizer, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                            enabled=device == 'cuda', cache_enabled=False):
            if hasattr(model, 'answer_loss'):
                loss = model.answer_loss(batch)
            else:
                loss, logits = final_exit_loss(model, batch, config['loops'])
                del logits
        if regularizer is not None:
            loss = loss + regularizer.regularization_loss()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite training loss at {location}')
        # Include every microbatch, including the shorter final accumulation window.
        (loss / len(window)).backward()
        losses.append(float(loss.detach()))
        del loss, batch
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f'Non-finite gradient in {name} at {location}')
    core_parameters = (model.recurrent_parameters() if hasattr(model, 'recurrent_parameters')
                       else model.network.transformer.core_block.parameters())
    core = [p.grad for p in core_parameters if p.requires_grad and p.grad is not None]
    if not core or not any(g.norm() > 0 for g in core):
        raise FloatingPointError(f'Missing/zero recurrent gradient at {location}')
    return losses


def train_task(model, tokenizer, rows, config, task, projection, *, device='cuda', regularizer=None,
               window_context=None, retry_window_context=None):
    root = Path(config['output_dir'])
    recovery = root / 'recovery' / f'{task}.pt'
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = (projection.make_optimizer(parameters, lr=config['learning_rate'],
                 weight_decay=config['weight_decay']) if hasattr(projection, 'make_optimizer') else
                 torch.optim.AdamW(parameters, lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'], foreach=False))
    progress = dict(epoch=0, next_window=0, optimizer_steps=0, micro_steps=0,
                    examples=0, loss_sum=0., training_seconds=0.)
    if recovery.exists():
        state = torch.load(recovery, map_location='cpu', weights_only=False,
                           mmap=config.get('model_family') == 'dory')
        assert state['config'] == config and state['task'] == task
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        restore_projection(projection, state['projection'])
        progress = state['progress']; restore_rng(state['rng'])
        del state
        print(f'Resume {task}: {progress}', flush=True)
    model.train()
    started = time.perf_counter()
    initial_seconds = progress['training_seconds']
    for epoch in range(progress['epoch'], config['epochs']):
        skip = progress['next_window'] if epoch == progress['epoch'] else 0
        windows = list(epoch_windows(rows, config['seed'], epoch,
                        config['micro_batch_size'], config['gradient_accumulation']))
        for wi, window in enumerate(windows):
            if wi < skip:
                continue
            location = f'{task} epoch={epoch + 1} window={wi + 1} step={progress["optimizer_steps"] + 1}'
            starting_rng = rng_state() if retry_window_context else None
            for attempt in range(2):
                optimizer.zero_grad(set_to_none=True)
                if attempt:
                    restore_rng(starting_rng)
                    context = retry_window_context(task, epoch, wi, window, rows, failure)
                else:
                    context = window_context(task, epoch, wi, window, rows) if window_context else nullcontext()
                try:
                    # Forward and checkpoint recomputation must use the same backend.
                    with context:
                        losses = accumulate_window(model, tokenizer, rows, window, config, location,
                                                   device=device, regularizer=regularizer)
                    break
                except FloatingPointError as error:
                    if attempt or retry_window_context is None:
                        raise
                    failure = str(error)
            # Only a finite attempt contributes to progress or an optimizer update.
            for loss in losses:
                progress['loss_sum'] += loss
            progress['micro_steps'] += len(window)
            progress['examples'] += sum(map(len, window))
            if hasattr(projection, 'before_step'):
                projection.before_step()
            optimizer.step()
            if projection is not None:
                projection.after_step()
                if getattr(projection, 'max_relative_error', 0.) >= 1e-4:
                    raise FloatingPointError('Historical projection residual exceeds1e-4')
            optimizer.zero_grad(set_to_none=True)
            progress.update(epoch=epoch, next_window=wi + 1,
                            optimizer_steps=progress['optimizer_steps'] + 1,
                            training_seconds=initial_seconds + time.perf_counter() - started)
            final = epoch == config['epochs'] - 1 and wi == len(windows) - 1
            stop_now = deadline()
            if progress['optimizer_steps'] == 1 or progress['optimizer_steps'] % 20 == 0 or final or stop_now:
                save_torch(recovery, dict(config=config, task=task, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), projection=projection_payload(projection),
                    progress=progress, rng=rng_state()))
            if progress['optimizer_steps'] % 10 == 0 or final:
                print(task, progress, flush=True)
            if stop_now:
                raise Paused('Optimizer checkpoint saved at stop request or allocation deadline')
        progress.update(epoch=epoch + 1, next_window=0)
    assert progress['examples'] == len(rows) * config['epochs']
    report = dict(task=task, samples=len(rows), epochs_requested=config['epochs'], **progress,
                  mean_loss=progress['loss_sum'] / progress['micro_steps'])
    if projection is not None:
        report['projection_diagnostics'] = projection.diagnostics()
    del optimizer
    return report


def new_store(config):
    if config['variant'] in ('local', 'random', 'gpm', 'nscl'):
        from ouro_pipeline.huginn_baselines import new_store as new_baseline_store
        return new_baseline_store(config)
    if config['variant'] == 'joint':
        return AdaptiveBasisStore(config['history_rank'], 'joint_greedy', 'randomized')
    if config['variant'] == 'cdjsp-svd':
        return AdaptiveBasisStore(config['history_rank'], 'joint_svd', 'randomized')
    return BasisStore() if config['variant'] in ('first', 'last') else None


def load_store(config, path):
    expected = new_store(config)
    store_type = type(expected)
    if config.get('model_family') == 'dory' and config['variant'] == 'nscl':
        return store_type.load(path, mmap=True)
    store = store_type.load(path)
    if isinstance(store, AdaptiveBasisStore) and store.selector != expected.selector:
        raise ValueError('Restored subspace selector differs from the training configuration')
    return store


def make_projection(model, store, *, linears=None, config=None):
    if store is None:
        return None
    linears = physical_linears if linears is None else linears
    if config and config['variant'] == 'gpm':
        from ouro_pipeline.gpm import GPMGradientProjection
        return GPMGradientProjection(model, store.bases, linears=linears(model))
    if config and config['variant'] == 'nscl':
        from ouro_pipeline.nscl import NSCLUpdateProjection
        return NSCLUpdateProjection(model, store, linears=linears(model), decay_mode=config['nscl_decay_mode'])
    return HistoricalFullWeightProjection(model, {} if isinstance(store, AdaptiveBasisStore) else store.bases,
        joint_bases=store.bases if isinstance(store, AdaptiveBasisStore) else None,
        linears=linears(model))


def update_store(model, tokenizer, rows, config, store, stage, *, collector_type=None):
    collector_type = HuginnActivationCollector if collector_type is None else collector_type
    mode = config['variant'] if config['variant'] in ('first', 'last') else 'all'
    device = next(model.parameters()).device
    chosen = random.Random(config['seed']).sample(rows, min(config['stat_samples'], len(rows)))
    model.eval()
    started = time.perf_counter()
    with isolated_rng(config['seed'] + 100000 + stage), collector_type(
            model, config['loops'], mode, config['stat_vectors_per_layer'],
            config['stat_vectors_per_call']) as collector:
        for row in chosen:
            ids = torch.tensor([row['prompt']], device=device)
            mask = torch.ones_like(ids)
            collector.set_batch(ids, mask, tokenizer.all_special_ids)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda', cache_enabled=False):
                model(input_ids=ids, attention_mask=mask)
        activations = collector.tensors()
    collected = time.perf_counter() - started
    keys = sorted(activations)
    with isolated_rng(config['seed'] + 1000 * stage):
        if config.get('model_family') == 'dory' and config['variant'] == 'nscl':
            scratch = Path(config['output_dir']) / 'bases'
            scratch.mkdir(parents=True, exist_ok=True)
            updates = store.update(activations, device=device, covariance_dir=scratch)
        elif config['variant'] in ('gpm', 'nscl'):
            updates = store.update(activations, device=device)
        elif isinstance(store, AdaptiveBasisStore):
            updates = store.update(activations, config['protection_rank'], device=device)
        else:
            updates = store.update(activations, config['protection_rank'], config['basis_residual_tolerance'])
    return dict(collection_seconds=collected, total_seconds=time.perf_counter() - started,
                activation_keys=keys, sampled_ids=[r['id'] for r in chosen], updates=updates,
                state_tensor_bytes=store.storage_bytes())


def normalize_answer(text):
    return ' '.join(''.join(c for c in text.lower() if c not in string.punctuation).split())


def metrics(predictions, references):
    assert len(predictions) == len(references) and predictions
    scorer = RougeScorer(['rougeL'], use_stemmer=True)
    single, multiple, em = [], [], []
    for pred, refs in zip(predictions, references):
        assert refs and all(isinstance(ref, str) for ref in refs)
        scores = [scorer.score(target=ref, prediction=pred)['rougeL'].fmeasure for ref in refs]
        single.append(scores[0]); multiple.append(max(scores))
        em.append(float(normalize_answer(pred) == normalize_answer(refs[0])))
    return dict(rougeL=100 * sum(single) / len(single),
                rougeL_multi_ref=100 * sum(multiple) / len(multiple),
                exact_match=100 * sum(em) / len(em), samples=len(predictions))


def prediction_batches(rows, cap):
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[len(row['prompt'])].append(i)
    for length in sorted(buckets):
        indices = buckets[length]
        for start in range(0, len(indices), cap):
            yield indices[start:start + cap]


def read_partial(path, raw):
    saved = {}
    if not path.exists():
        return saved
    # An interrupted write may leave only the last JSONL record incomplete.
    with path.open('r+b') as stream:
        end = 0
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                stream.truncate(end)
                break
            row = json.loads(line)
            i = row['index']
            assert i not in saved and 0 <= i < len(raw)
            assert row['id'] == raw[i]['id'] and row['references'] == raw[i]['references']
            assert row['prompt'] == raw[i]['prompt']
            saved[i] = row; end = stream.tell()
    return saved


def evaluate_stage(model, tokenizer, config, summary, tokens, stage, *, generate=None, checkpoint_name=None):
    generate = greedy_predictions if generate is None else generate
    root = Path(config['output_dir'])
    checkpoint = checkpoint_name or f'{stage:02d}_after_{config["tasks"][stage - 1]}'
    evaluated = summary['evaluations'].setdefault(checkpoint, {})
    model.eval()
    with isolated_rng(config['seed']):
        for task in config['tasks'][:stage]:
            if task in evaluated:
                continue
            rows = tokens[task]['test']
            raw = read(Path(config['data_root']) / task / 'test.json')
            path = root / 'predictions' / checkpoint / f'{task}.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix('.partial.jsonl')
            saved = read_partial(path if path.exists() else partial, raw)
            started = time.perf_counter()
            with partial.open('a') as stream:
                for indices in prediction_batches(rows, config['eval_batch_size']):
                    if all(i in saved for i in indices):
                        continue
                    batch_seed = int.from_bytes(hashlib.sha256(
                        f'{config["seed"]}/{checkpoint}/{task}/{indices[0]}'.encode()).digest()[:4], 'little')
                    torch.manual_seed(batch_seed)
                    generated = generate(model, tokenizer, [rows[i]['prompt'] for i in indices],
                        config['loops'], config['max_new_tokens'], return_details=True)
                    for j, i in enumerate(indices):
                        if i not in saved:
                            row = dict(index=i, id=raw[i]['id'], prompt=raw[i]['prompt'],
                                references=raw[i]['references'], prediction=generated['texts'][j],
                                generated_tokens=generated['generated_tokens'][j], hit_limit=generated['hit_limit'][j])
                            stream.write(json.dumps(row, ensure_ascii=False) + '\n'); saved[i] = row
                    stream.flush(); os.fsync(stream.fileno())
                    if deadline():
                        raise Paused('Full-test partial predictions saved at allocation deadline')
            assert set(saved) == set(range(len(raw)))
            ordered = [saved[i] for i in range(len(raw))]
            tmp = path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in ordered))
            tmp.replace(path); partial.unlink(missing_ok=True)
            evaluated[task] = dict(**metrics([r['prediction'] for r in ordered], [r['references'] for r in ordered]),
                predictions=str(path), predictions_sha256=digest(path), seconds=time.perf_counter() - started,
                generated_tokens=sum(r['generated_tokens'] for r in ordered),
                generation_cap_hits=sum(r['hit_limit'] for r in ordered))
            save_json(root / 'summary.json', summary)
            print(f'Evaluated {checkpoint}/{task}: {evaluated[task]["rougeL"]:.4f}', flush=True)
    summary['stage_status'][checkpoint] = dict(evaluation='complete')
    save_json(root / 'summary.json', summary)


def score(summary, metric='rougeL'):
    tasks = summary['config']['tasks']
    matrix = {f'{i:02d}_after_{task}': {t: summary['evaluations'][f'{i:02d}_after_{task}'][t][metric]
                    for t in tasks[:i]} for i, task in enumerate(tasks, 1)}
    final = matrix[f'{len(tasks):02d}_after_{tasks[-1]}']
    diagonal = {t: matrix[f'{i:02d}_after_{t}'][t] for i, t in enumerate(tasks, 1)}
    return dict(metric=metric, scale='0-100', scores=final, performance_matrix=matrix,
                final_macro_100=sum(final.values()) / len(tasks),
                acquisition_macro_100=sum(diagonal.values()) / len(tasks),
                bwt_pp=sum(final[t] - diagonal[t] for t in tasks[:-1]) / (len(tasks) - 1))


def run(config, *, load_model=None, tokenizer_loader=None, export=None,
        linears=None, collector_type=None, generate=None, window_context=None, retry_window_context=None,
        adapter_factory=None):
    load_model = load_huginn if load_model is None else load_model
    tokenizer_loader = load_tokenizer if tokenizer_loader is None else tokenizer_loader
    export = export_model if export is None else export
    linears = physical_linears if linears is None else linears
    root = Path(config['output_dir'])
    from scripts.parameters import REPO_ROOT
    assert root.resolve().is_relative_to((REPO_ROOT / 'runs').resolve())
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'summary.json'
    summary = read(path) if path.exists() else dict(config=config, training=[], stages=[], evaluations={},
        stage_status={}, training_status='running', benchmark=config['benchmark'],
        precision='FP32 model/AdamW; BF16 autocast; TF32 disabled',
        data_sources=read(config['data_manifest']),
        primary_metric='ROUGE-L with stemming against first released reference,0-100; multi-reference maximum separately reported')
    assert summary['config'] == config, 'Resume must use the identical scientific configuration'
    if summary['training_status'] == 'complete':
        return
    random.seed(config['seed']); torch.manual_seed(config['seed']); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    completed = len(summary['stages'])
    source = root / 'checkpoints' / summary['stages'][-1]['checkpoint_name'] if completed and adapter_factory is None else config['model']
    model = load_model(source, config['loops'], config['backprop_depth'])
    tokenizer = tokenizer_loader(config['model']); tokens = read(config['tokens'])
    store = new_store(config)
    adapter = adapter_factory(model, config) if adapter_factory else None
    if completed:
        key = summary['stages'][-1]['checkpoint_name']
        if adapter:
            adapter.load_adapter_state(torch.load(root / 'adapters' / f'{key}.pt', map_location='cpu', weights_only=True))
        restore_rng(torch.load(root / 'continuation' / f'{key}.pt', map_location='cpu', weights_only=False))
        if store is not None:
            store = load_store(config, root / 'bases' / f'{key}.pt')
    summary['training_status'] = 'running'; summary.pop('training_error', None)
    save_json(path, summary)
    try:
        if completed:
            with adapter.dense_export() if adapter else nullcontext():
                evaluate_stage(model, tokenizer, config, summary, tokens, completed, generate=generate)
        for stage, task in enumerate(config['tasks'], 1):
            if stage <= completed:
                continue
            summary['current_training_stage'] = dict(stage=stage, task=task, status='running')
            save_json(path, summary)
            if adapter:
                adapter.begin_task(stage)
            projection = make_projection(model, store, linears=linears, config=config)
            if store is not None and stage > 1:
                if set(store.bases) != {key for key, _ in linears(model)} and config['variant'] not in ('first', 'last'):
                    raise RuntimeError('Incomplete physical-module history')
                if config['variant'] == 'nscl':
                    assert len(projection.projections) == len(store.bases)
                elif config['variant'] in ('gpm', 'cdjsp-svd'):
                    assert len(projection.constraints) == sum(q.numel() > 0 for q in store.bases.values())
                else:
                    assert len(projection.constraints) == len(list(linears(model)))
            torch.cuda.reset_peak_memory_stats()
            report = train_task(model, tokenizer, tokens[task]['train'], config, task, projection,
                                window_context=window_context, retry_window_context=retry_window_context)
            del projection; gc.collect(); torch.cuda.empty_cache()
            key = f'{stage:02d}_after_{task}'
            target = root / 'checkpoints' / key
            for uncommitted in (target, target.with_name(target.name + '.pending')):
                if uncommitted.exists():
                    quarantine = root / 'recovery/uncommitted'
                    quarantine.mkdir(parents=True, exist_ok=True)
                    uncommitted.rename(quarantine / (uncommitted.name + f'.{time.time_ns()}'))
            if adapter:
                adapter.consolidate()
                report['adapter_diagnostics'] = adapter.diagnostics()
            with adapter.dense_export() if adapter else nullcontext():
                export(model, tokenizer, target, config['model'])
            row = dict(stage=stage, task=task, checkpoint=str(target), checkpoint_name=key)
            if adapter:
                state_path = root / 'adapters' / f'{key}.pt'
                save_torch(state_path, adapter.adapter_state())
                row['adapter_factors'] = str(state_path)
            if store is not None:
                row['basis_update'] = update_store(model, tokenizer, tokens[task]['train'], config, store, stage,
                                                  collector_type=collector_type)
                basis_path = root / 'bases' / f'{key}.pt'
                store.save(basis_path)
                if config.get('model_family') == 'dory' and config['variant'] == 'nscl':
                    del store  # Release the temporary covariance files before the next task.
                    store = load_store(config, basis_path)
            save_torch(root / 'continuation' / f'{key}.pt', rng_state())
            report.update(stage=stage, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
            summary['training'].append(report); summary['stages'].append(row)
            summary['current_training_stage']['status'] = 'complete'
            save_json(path, summary)
            (root / 'recovery' / f'{task}.pt').unlink(missing_ok=True)
            with adapter.dense_export() if adapter else nullcontext():
                evaluate_stage(model, tokenizer, config, summary, tokens, stage, generate=generate)
            if deadline():
                raise Paused('Stage and full test committed at allocation deadline')
        summary['training_status'] = 'complete'
        save_json(path, summary)
        save_json(root / 'paper_metrics.json', dict(**score(summary),
            multi_reference=score(summary, 'rougeL_multi_ref'), source_summary=str(path), source_summary_sha256=digest(path)))
    except BaseException as error:
        summary.update(training_status='paused' if isinstance(error, Paused) else 'failed',
                       training_error=f'{type(error).__name__}: {error}')
        save_json(path, summary)
        raise


if __name__ == '__main__':
    import sys
    try:
        run(read(sys.argv[1]))
    except Paused as error:
        print(str(error), flush=True)
        sys.exit(75)
