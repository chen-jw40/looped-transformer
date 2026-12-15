"""Summarize arbitrary complete runs without study-specific launchers."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from scripts.parameters import REPO_ROOT


def score_100(cell):
    return cell['value'] * (1 if cell['metric'] in {'similarity', 'sari'} else 100)


def method_name(config):
    if config['method'] == 'projected':
        return {'joint_greedy': 'joint', 'joint_local': 'local', 'joint_svd': 'cdjsp-svd'}.get(config.get('basis_strategy'), 'projected')
    return 'mixed' if config['method'] == 'joint' else config['method']


def run(args):
    output = args.output_dir.resolve()
    if output.is_relative_to((REPO_ROOT / 'result').resolve()):
        raise ValueError('Statistics must write outside result/')
    groups, sources, seen = defaultdict(list), [], set()
    for run_dir in args.runs:
        path = (run_dir / 'summary.json').resolve()
        if path in seen:
            raise ValueError(f'Duplicate run: {path}')
        seen.add(path)
        raw = path.read_bytes()
        summary = json.loads(raw)
        config = summary['config']
        tasks = config['tasks']
        mixed = config['method'] == 'joint'
        if summary.get('training_status') != 'complete' or config['eval_split'] != 'test' or config.get('eval_limit') is not None:
            raise ValueError(f'Run requires completed training and full test: {path}')
        stages = ['joint_final'] if mixed else [f'{i:02d}_after_{t}' for i, t in enumerate(tasks, 1)]
        counts = {}
        for i, stage in enumerate(stages, 1):
            cells = summary['evaluations'].get(stage, {})
            if set(cells) != set(tasks if mixed else tasks[:i]) or summary['stage_status'][stage]['evaluation'] != 'complete':
                raise ValueError(f'Incomplete test stage: {path}/{stage}')
            for task, cell in cells.items():
                if cell['samples'] <= 0 or task in counts and counts[task] != cell['samples']:
                    raise ValueError(f'Inconsistent test sample counts: {path}/{task}')
                counts[task] = cell['samples']
        matrix = summary['performance_matrix']
        final = {t: score_100(matrix[stages[-1]][t]) for t in tasks}
        diagonal = None if mixed else [score_100(matrix[stage][task]) for stage, task in zip(stages, tasks)]
        values = dict(final_macro_100=statistics.mean(final.values()),
                      acquisition_macro_100=statistics.mean(diagonal) if diagonal else None,
                      bwt_pp=statistics.mean(final[t] - diagonal[i] for i, t in enumerate(tasks[:-1]))
                      if diagonal and len(tasks) > 1 else None)
        method = method_name(config)
        protocol = {k:v for k,v in config.items() if k not in {'output_dir', 'seed', 'wandb_run_name', 'wandb_mode'}}
        hashes = sorted((d['task'], d['split'], d['sha256']) for d in summary['data_sources'])
        key = (method, json.dumps(protocol, sort_keys=True), json.dumps(hashes), json.dumps(counts, sort_keys=True))
        if any(r['seed'] == config['seed'] for r in groups[key]):
            raise ValueError(f'Duplicate seed within one protocol: {path}')
        groups[key].append(dict(seed=config['seed'], scores=final, **values))
        sources.append(dict(method=method, seed=config['seed'], summary=str(path),
                            sha256=hashlib.sha256(raw).hexdigest(), config=config,
                            split='test', status='complete', test_samples=counts,
                            data_sources=summary['data_sources'], metrics=values,
                            algorithm_protocols={k:v for k,v in summary.items() if k.endswith('_protocol')}))
    aggregates = []
    for key, rows in groups.items():
        metrics = {}
        for metric in ('final_macro_100', 'acquisition_macro_100', 'bwt_pp'):
            values = [r[metric] for r in rows if r[metric] is not None]
            metrics[metric] = dict(n=len(values), mean=statistics.mean(values) if values else None,
                                   sample_sd=statistics.stdev(values) if len(values) > 1 else None)
        aggregates.append(dict(method=key[0], n=len(rows), seeds=sorted(r['seed'] for r in rows),
                               protocol=json.loads(key[1]), statistics=metrics, per_seed=rows))
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    payload = dict(split='test', score_scale='0-100; task macro average; BWT in points', sd_ddof=1,
                   groups=aggregates, sources=sources)
    (output / 'statistics.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    with (output / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['group', 'method', 'n', 'metric', 'mean', 'sample_sd'])
        writer.writeheader()
        for i, group in enumerate(aggregates, 1):
            for metric, stat in group['statistics'].items():
                writer.writerow(dict(group=i, method=group['method'], n=stat['n'], metric=metric,
                                     mean=stat['mean'], sample_sd=stat['sample_sd']))
    print(f'Saved {len(sources)} complete runs in {len(aggregates)} protocol groups to {output}')
