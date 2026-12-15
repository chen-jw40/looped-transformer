"""Offline Dory multi-task training with the sequential per-example epoch budget."""
from collections import Counter
import math
from pathlib import Path
import random
import time

import torch

from ouro_pipeline import dory_superni as dory
from ouro_pipeline import huginn_superni as protocol


def prepare_mix(config, tokens):
    tasks = config['tasks']
    if not tasks or len(set(tasks)) != len(tasks) or config['eval_tasks'] != tasks:
        raise ValueError('MTL requires a unique task list and complete matching test coverage')
    rows = []
    for task in tasks:
        train = tokens[task]['train']
        if len(train) != config['counts'][task]['train'] or not train:
            raise ValueError(f'Incomplete released training set: {task}')
        if len(tokens[task]['test']) != config['counts'][task]['test']:
            raise ValueError(f'Incomplete released test set: {task}')
        if len({r['id'] for r in train}) != len(train):
            raise ValueError(f'Duplicate training IDs within {task}')
        rows.extend(dict(row, id=f'{task}/{row["id"]}', _task=task) for row in train)
    counts = Counter(row['_task'] for row in rows)
    return rows, dict(
        version='dory_mtl_full_release_v1', training_split='train',
        tasks=tasks, unique_training_samples=len(rows),
        samples_by_task=dict(counts), epochs_per_task=config['epochs'],
        training_exposures=len(rows) * config['epochs'],
        exposures_by_task={t: counts[t] * config['epochs'] for t in tasks},
        sampling='Shuffle the full concatenated training pool once per epoch; no task rebalancing or subsampling',
        comparison='Per-example exposures match sequential training; batches mix tasks and AdamW state is continuous',
        evaluation='One final model evaluated on every selected task full test; BWT is not defined',
    )


def score(summary, metric='rougeL'):
    cells = summary['evaluations']['joint_final']
    tasks = summary['config']['tasks']
    if set(cells) != set(tasks):
        raise ValueError('MTL score requires every selected task test')
    scores = {task: cells[task][metric] for task in tasks}
    if any(not math.isfinite(x) or not 0 <= x <= 100 for x in scores.values()):
        raise ValueError('Invalid MTL metric')
    return dict(metric=metric, scale='0-100', scores=scores,
                final_macro_100=sum(scores.values()) / len(tasks), bwt_pp=None,
                acquisition_macro_100=None, evaluation_protocol='offline_joint_final_only')


def validate_complete(root, config):
    """Read-only validation shared by the worker and post-run audit."""
    root = Path(root)
    path = root / 'summary.json'
    if not path.exists():
        return False
    summary = protocol.read(path)
    if summary.get('training_status') != 'complete':
        return False
    if summary['config'] != config or len(summary['training']) != 1 or len(summary['stages']) != 1:
        raise ValueError('MTL completed configuration/stage mismatch')
    report = summary['training'][0]
    expected = sum(config['counts'][t]['train'] for t in config['tasks'])
    if (report['task'] != 'mtl' or report['samples'] != expected
            or report['examples'] != expected * config['epochs']
            or report['epochs_requested'] != config['epochs']
            or summary['stages'][0]['checkpoint_name'] != 'joint_final'
            or summary['stage_status'].get('joint_final', {}).get('evaluation') != 'complete'
            or set(summary['evaluations']) != {'joint_final'}):
        raise ValueError('Incomplete MTL training or evaluation')
    cells = summary['evaluations']['joint_final']
    if set(cells) != set(config['tasks']):
        raise ValueError('Missing MTL test task')
    for task, cell in cells.items():
        prediction = root / 'predictions' / 'joint_final' / f'{task}.jsonl'
        if (Path(cell['predictions']) != prediction or cell['samples'] != config['counts'][task]['test']
                or len(prediction.read_bytes().splitlines()) != cell['samples']
                or protocol.digest(prediction) != cell['predictions_sha256']):
            raise ValueError(f'Invalid MTL predictions: {task}')
    paper = protocol.read(root / 'paper_metrics.json')
    if paper['source_summary_sha256'] != protocol.digest(path):
        raise ValueError('Stale MTL metrics')
    for field, recorded in [('rougeL', paper), ('rougeL_multi_ref', paper['multi_reference'])]:
        actual = score(summary, field)
        if (recorded['metric'] != field or recorded['scores'] != actual['scores']
                or not math.isclose(recorded['final_macro_100'], actual['final_macro_100'], abs_tol=1e-10)
                or recorded['bwt_pp'] is not None):
            raise ValueError('MTL reported metrics disagree with full test')
    return True


def run(config, *, device='cuda', model_loader=None, tokenizer_loader=None, export=None, generate=None):
    from scripts.parameters import REPO_ROOT
    root = Path(config['output_dir'])
    if not root.resolve().is_relative_to((REPO_ROOT / 'runs').resolve()):
        raise ValueError('Experiment output must be inside runs/')
    if (config['model_family'] != 'dory' or config['variant'] != 'mtl'
            or config['loops'] != config['backprop_depth'] or config['eval_split'] != 'test'
            or config.get('train_limit') is not None or config.get('eval_limit') is not None):
        raise ValueError('Unsupported MTL configuration')
    root.mkdir(parents=True, exist_ok=True)
    for path_key in ('tokens', 'data_manifest'):
        expected_hash = config.get(path_key + '_sha256')
        if expected_hash and protocol.digest(config[path_key]) != expected_hash:
            raise ValueError(f'MTL source fingerprint changed: {path_key}')
    tokens = protocol.read(config['tokens'])
    rows, mixture = prepare_mix(config, tokens)
    path = root / 'summary.json'
    summary = protocol.read(path) if path.exists() else dict(
        config=config, benchmark=config['benchmark'], method='MTL (offline reference)',
        joint_protocol=mixture, training=[], stages=[], evaluations={}, stage_status={},
        training_status='running', data_sources=protocol.read(config['data_manifest']),
        precision='FP32 model/AdamW; BF16 autocast; TF32 disabled',
        primary_metric='ROUGE-L against first released reference, 0-100; multi-reference maximum separately reported',
    )
    if summary['config'] != config or summary['joint_protocol'] != mixture:
        raise ValueError('Resume must use the identical MTL configuration and data')
    if validate_complete(root, config):
        return
    model_loader = model_loader or dory.load_model
    tokenizer_loader = tokenizer_loader or dory.load_tokenizer
    export = export or dory.export_model
    generate = generate or dory.generate
    random.seed(config['seed']); torch.manual_seed(config['seed']); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    target = root / 'checkpoints' / 'joint_final'
    source = str(target) if summary['stages'] else config['model']
    summary['training_status'] = 'running'; summary.pop('training_error', None)
    protocol.save_json(path, summary)
    try:
        model = model_loader(source, config['loops'], config['backprop_depth'], device=device)
        tokenizer = tokenizer_loader(config['model'])
        if not summary['stages']:
            summary['current_training_stage'] = dict(stage=1, task='mtl', status='running')
            protocol.save_json(path, summary)
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            report = protocol.train_task(model, tokenizer, rows, config, 'mtl', None, device=device,
                                         retry_window_context=dory.math_attention_retry(config) if device == 'cuda' else None)
            for uncommitted in (target, target.with_name(target.name + '.pending')):
                if uncommitted.exists():
                    quarantine = root / 'recovery' / 'uncommitted'
                    quarantine.mkdir(parents=True, exist_ok=True)
                    uncommitted.rename(quarantine / (uncommitted.name + f'.{time.time_ns()}'))
            export(model, tokenizer, target, config['model'])
            report.update(stage=1, samples_by_task=mixture['samples_by_task'],
                          exposures_by_task=mixture['exposures_by_task'])
            summary['training'].append(report)
            summary['stages'].append(dict(stage=1, task='mtl', checkpoint=str(target), checkpoint_name='joint_final'))
            summary['current_training_stage']['status'] = 'complete'
            protocol.save_json(path, summary)
        protocol.evaluate_stage(model, tokenizer, config, summary, tokens, len(config['tasks']),
                                generate=generate, checkpoint_name='joint_final')
        summary['training_status'] = 'complete'
        protocol.save_json(path, summary)
        protocol.save_json(root / 'paper_metrics.json', dict(
            **score(summary), multi_reference=score(summary, 'rougeL_multi_ref'),
            source_summary=str(path), source_summary_sha256=protocol.digest(path)))
        if not validate_complete(root, config):
            raise ValueError('MTL completion validation failed')
    except BaseException as error:
        summary.update(training_status='paused' if isinstance(error, protocol.Paused) else 'failed',
                       training_error=f'{type(error).__name__}: {error}')
        protocol.save_json(path, summary)
        raise


if __name__ == '__main__':
    import sys
    try:
        run(protocol.read(sys.argv[1]))
    except protocol.Paused as error:
        print(str(error), flush=True)
        sys.exit(75)
