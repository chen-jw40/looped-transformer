"""Keep one final model after complete full-test evaluation, preserving raw results."""
from __future__ import annotations

import hashlib
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import time


STATE_FOLDERS = ('bases', 'ewc', 'adapters', 'continuation')
DTYPE_BYTES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'I16': 2, 'U16': 2, 'I32': 4,
               'U32': 4, 'I64': 8, 'U64': 8, 'F16': 2, 'BF16': 2, 'F32': 4, 'F64': 8}


def _read(path):
    return json.loads(path.read_text())


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def evaluated_checkpoints(summary):
    """Return the required checkpoint names only for complete original full tests."""
    config = summary.get('config', {})
    tasks = config.get('tasks', [])
    complete = summary.get('training_status') == 'complete'
    if (not complete or not tasks
            or config.get('eval_split') != 'test' or config.get('eval_limit') is not None
            or set(config.get('eval_tasks') or tasks) != set(tasks)):
        return []
    if config.get('method') == 'joint':
        expected = [('joint_final', tasks)]
    else:
        completed = len(summary.get('stages', []))
        if complete and completed != len(tasks):
            return []
        expected = [(f'{i:02d}_after_{task}', tasks[:i]) for i, task in enumerate(tasks[:completed], 1)]
    required = expected[-1:] if config.get('checkpoint_scope') == 'final' else expected
    for checkpoint, seen in required:
        results = summary.get('evaluations', {}).get(checkpoint, {})
        if set(results) != set(seen):
            return []
        if summary.get('stage_status', {}).get(checkpoint, {}).get('evaluation') != 'complete':
            return []
        if any(not isinstance(value.get('samples'), int) or value['samples'] <= 0 for value in results.values()):
            return []
    return [checkpoint for checkpoint, _ in expected]


def _under_runs(run, repository):
    run = Path(run).absolute()
    repository = Path(repository).resolve()
    if (not run.is_relative_to(repository / 'runs')
            or not run.resolve().is_relative_to(repository / 'runs')
            or any(parent.is_symlink() for parent in (run, *run.parents) if parent != repository)):
        raise ValueError('Checkpoint cleanup is restricted to real directories inside runs/')
    return run


def _files(target):
    if target.is_symlink():
        raise ValueError(f'Refusing symlink artifact: {target}')
    paths = [target] if target.is_file() else list(target.rglob('*'))
    records = []
    for path in paths:
        if path.is_symlink():
            raise ValueError(f'Refusing symlink artifact: {path}')
        if path.is_file():
            stat = path.stat()
            records.append(dict(path=str(path), bytes=stat.st_size, allocated_bytes=stat.st_blocks * 512,
                                inode=stat.st_ino, mtime_ns=stat.st_mtime_ns))
    return records


def validate_model_export(directory):
    """Validate every safetensors header/extent without loading tensor payloads."""
    directory = Path(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f'Missing final checkpoint: {directory}')
    config = directory / 'config.json'
    if config.is_symlink() or not config.is_file() or not isinstance(_read(config), dict):
        raise ValueError(f'Incomplete final model config: {directory}')
    index = directory / 'model.safetensors.index.json'
    if index.is_symlink():
        raise ValueError(f'Refusing symlink model index: {index}')
    weight_map = None
    if index.exists():
        manifest = _read(index)
        weight_map = manifest.get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f'Empty final model index: {index}')
        if any(not isinstance(value, str) for value in weight_map.values()):
            raise ValueError(f'Invalid final model shard names: {index}')
        shards = set(weight_map.values())
    else:
        manifest, shards = {}, {'model.safetensors'}
    tensors, total_bytes, protected = {}, 0, _files(config)
    if index.exists():
        protected += _files(index)
    for name in sorted(shards):
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f'Invalid final model shard name: {name!r}')
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Incomplete final model export: {path}')
        size = path.stat().st_size
        with path.open('rb') as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f'Incomplete final model header: {path}')
            header_size = struct.unpack('<Q', prefix)[0]
            if not 2 <= header_size <= min(64 * 1024**2, size - 8):
                raise ValueError(f'Invalid final model header size: {path}')
            header = json.loads(stream.read(header_size))
        if not isinstance(header, dict):
            raise ValueError(f'Invalid final model header: {path}')
        extents = []
        payload_bytes = size - 8 - header_size
        for key, value in header.items():
            if key == '__metadata__':
                continue
            if key in tensors or not isinstance(value, dict):
                raise ValueError(f'Invalid or duplicate final model tensor: {key}')
            shape, offsets, dtype = value.get('shape'), value.get('data_offsets'), value.get('dtype')
            if (not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(v) is not int for v in offsets) or dtype not in DTYPE_BYTES):
                raise ValueError(f'Unsupported final model tensor metadata: {key}')
            start, end = offsets
            if not 0 <= start <= end <= payload_bytes or end - start != math.prod(shape) * DTYPE_BYTES[dtype]:
                raise ValueError(f'Truncated or invalid final model tensor: {path}:{key}')
            if end > start:
                extents.append((start, end))
            tensors[key] = name
        position = 0
        for start, end in sorted(extents):
            if start != position:
                raise ValueError(f'Unindexed or overlapping final model payload: {path}')
            position = end
        if position != payload_bytes:
            raise ValueError(f'Incomplete or unindexed final model payload: {path}')
        total_bytes += payload_bytes
        protected += _files(path)
    if not tensors or (weight_map is not None and tensors != weight_map):
        raise ValueError(f'Final model tensors do not match the index: {directory}')
    metadata = manifest.get('metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError(f'Invalid final model index metadata: {directory}')
    expected_size = metadata.get('total_size')
    if expected_size is not None and expected_size != total_bytes:
        raise ValueError(f'Final model size differs from index metadata: {directory}')
    return dict(directory=str(directory), tensors=len(tensors), tensor_bytes=total_bytes,
                shards=sorted(shards), files=protected)


def _check_final_unchanged(model):
    for row in model['files']:
        path = Path(row['path'])
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Final model changed during cleanup: {path}')
        stat = path.stat()
        if (stat.st_size, stat.st_ino, stat.st_mtime_ns) != (row['bytes'], row['inode'], row['mtime_ns']):
            raise ValueError(f'Final model changed during cleanup: {path}')


def plan(run, repository):
    run = _under_runs(run, repository)
    summary_path = run / 'summary.json'
    raw = summary_path.read_bytes()
    summary = json.loads(raw)
    expected = evaluated_checkpoints(summary)
    if not expected:
        return dict(run=str(run), eligible=False, reason='Training or complete full-test evaluation still pending', targets=[])
    final = expected[-1]
    checkpoint_root = run / 'checkpoints'
    if checkpoint_root.is_symlink():
        raise ValueError('Refusing symlink checkpoint root')
    final_path = checkpoint_root / final
    model = validate_model_export(final_path)
    metrics = run / 'paper_metrics.json'
    if metrics.exists():
        stored = _read(metrics)
        if stored.get('source_summary_sha256') != _digest(raw):
            raise ValueError('Saved metrics do not match the current summary')
    targets = []
    for checkpoint in expected[:-1]:
        path = checkpoint_root / checkpoint
        if path.exists() or path.is_symlink():
            targets.append(path)
    for folder in STATE_FOLDERS:
        directory = run / folder
        if directory.is_symlink():
            raise ValueError(f'Refusing symlink state root: {directory}')
        historical = [directory / (checkpoint + '.pt') for checkpoint in expected[:-1]]
        final_state = directory / (final + '.pt')
        if any(path.exists() for path in historical) and (
                not final_state.is_file() or final_state.is_symlink() or not final_state.stat().st_size):
            raise ValueError(f'Missing final method state: {final_state}')
        for checkpoint in expected[:-1]:
            path = directory / (checkpoint + '.pt')
            if path.exists() or path.is_symlink():
                targets.append(path)
    recovery = run / 'recovery'
    if recovery.is_symlink():
        raise ValueError('Refusing symlink recovery root')
    if recovery.is_dir() and summary.get('training_status') == 'complete':
        # Only known task optimizer states; unrelated files are preserved.
        for task in summary['config']['tasks']:
            suffixes = ('.pt', '.tmp')
            if summary['config'].get('basis_strategy') == 'joint_overlap':
                suffixes += ('.overlap.pt', '.overlap.tmp')
            for suffix in suffixes:
                path = recovery / (task + suffix)
                if path.exists() or path.is_symlink():
                    targets.append(path)
        uncommitted = recovery / 'uncommitted'
        if uncommitted.exists() or uncommitted.is_symlink():
            targets.append(uncommitted)
    artifacts = [dict(path=str(path), files=_files(path)) for path in targets]
    return dict(run=str(run), eligible=True, source_summary_sha256=_digest(raw), final_checkpoint=str(final_path),
                final_model=model,
                training_complete=summary.get('training_status') == 'complete',
                expected_test_cells=sum(len(v) for v in summary['evaluations'].values()),
                targets=artifacts, allocated_bytes=sum(f['allocated_bytes'] for a in artifacts for f in a['files']),
                policy='Retain one latest model/state after full-test evaluation; incomplete Ouro runs keep all unevaluated stages; Huginn may prune evaluated past stages while preserving the latest model/state and live optimizer recovery; preserve summaries, predictions, logs, configuration and data')


def _prune_locked(run, repository):
    """Audit before deletion; never modify the summary or prediction files."""
    row = plan(run, repository)
    if not row['eligible'] or not row['targets']:
        return row
    run = Path(row['run'])
    audit = run / 'checkpoint_retention.json'
    previous = _read(audit) if audit.exists() else dict(events=[])
    event = dict(row, status='planned', planned_at_unix=time.time())
    previous['events'].append(event)
    _save(audit, previous)
    for artifact in row['targets']:
        _check_final_unchanged(row['final_model'])
        if _digest((run / 'summary.json').read_bytes()) != row['source_summary_sha256']:
            raise ValueError('Summary changed during cleanup; remaining artifacts preserved')
        target = Path(artifact['path'])
        if _files(target) != artifact['files']:
            raise ValueError(f'Artifact changed during cleanup: {target}')
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    if _digest((run / 'summary.json').read_bytes()) != row['source_summary_sha256']:
        raise ValueError('Summary changed during cleanup')
    _check_final_unchanged(row['final_model'])
    event.update(status='complete', finished_at_unix=time.time())
    _save(audit, previous)
    return row


def prune(run, repository):
    run = _under_runs(run, repository)
    with (run / '.checkpoint_retention.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prune_locked(run, repository)


def after_evaluation(run, repository):
    """Storage cleanup must not invalidate a successfully completed evaluation."""
    if os.environ.get('OURO_KEEP_ALL_CHECKPOINTS') == '1':
        return
    if not Path(run).resolve().is_relative_to(Path(repository).resolve() / 'runs'):
        return
    try:
        prune(run, repository)
    except (OSError, ValueError, KeyError) as error:
        logging.getLogger(__name__).warning('Checkpoint cleanup deferred for %s: %s', run, error)
