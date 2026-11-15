import hashlib
import json
import struct
from pathlib import Path

import pytest

from ouro_pipeline import checkpoint_retention as retention


def write_weights(path, name='weight'):
    header = json.dumps({name: {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
    header += b' ' * (-len(header) % 8)
    path.write_bytes(struct.pack('<Q', len(header)) + header + struct.pack('<ff', 1., 2.))


def make_run(tmp_path):
    root = tmp_path / 'repo'
    run = root / 'runs/study/seed42'
    run.mkdir(parents=True)
    tasks = ['A', 'B']
    summary = dict(config=dict(tasks=tasks, method='ewc', eval_split='test', eval_limit=None),
        training_status='complete', stages=[dict(stage=i, task=t) for i, t in enumerate(tasks, 1)],
        training=[dict(stage=i, task=t) for i, t in enumerate(tasks, 1)],
        evaluations={}, stage_status={})
    for i, task in enumerate(tasks, 1):
        checkpoint = f'{i:02d}_after_{task}'
        directory = run / 'checkpoints' / checkpoint
        directory.mkdir(parents=True)
        (directory / 'config.json').write_text('{}')
        write_weights(directory / 'model.safetensors')
        summary['evaluations'][checkpoint] = {t: dict(samples=100, accuracy=.8) for t in tasks[:i]}
        summary['stage_status'][checkpoint] = dict(evaluation='complete')
        for folder in retention.STATE_FOLDERS:
            (run / folder).mkdir(exist_ok=True)
            (run / folder / (checkpoint + '.pt')).write_bytes(b'state')
    (run / 'recovery').mkdir()
    (run / 'recovery/A.pt').write_bytes(b'optimizer')
    (run / 'recovery/uncommitted').mkdir()
    (run / 'recovery/uncommitted/export.pending').write_bytes(b'interrupted export')
    (run / 'predictions').mkdir()
    (run / 'predictions/keep.jsonl').write_text('raw predictions')
    (run / 'summary.json').write_text(json.dumps(summary))
    digest = hashlib.sha256((run / 'summary.json').read_bytes()).hexdigest()
    (run / 'paper_metrics.json').write_text(json.dumps(dict(source_summary_sha256=digest)))
    return root, run, summary


def test_keep_final_model_and_state_preserve_raw_results_and_hashes(tmp_path):
    root, run, _ = make_run(tmp_path)
    protected = {p: p.read_bytes() for p in [run/'summary.json',run/'paper_metrics.json',run/'predictions/keep.jsonl']}
    row = retention.prune(run, root)
    assert row['eligible'] and row['allocated_bytes'] > 0
    assert not (run/'checkpoints/01_after_A').exists()
    assert (run/'checkpoints/02_after_B/model.safetensors').exists()
    for folder in retention.STATE_FOLDERS:
        assert not (run/folder/'01_after_A.pt').exists()
        assert (run/folder/'02_after_B.pt').exists()
    assert not (run/'recovery/A.pt').exists()
    assert not (run/'recovery/uncommitted').exists()
    assert all(p.read_bytes() == raw for p, raw in protected.items())
    audit = json.loads((run/'checkpoint_retention.json').read_text())
    assert audit['events'][0]['status'] == 'complete'
    assert retention.prune(run, root)['targets'] == []


@pytest.mark.parametrize('change', ['running', 'missing_cell', 'unfinished_report', 'limited_eval'])
def test_never_delete_pending_training_or_full_tests(tmp_path, change):
    root, run, summary = make_run(tmp_path)
    if change == 'running': summary['training_status'] = 'running'
    elif change == 'missing_cell': del summary['evaluations']['02_after_B']['A']
    elif change == 'unfinished_report': summary['stage_status']['01_after_A']['evaluation'] = 'pending'
    elif change == 'limited_eval': summary['config']['eval_limit'] = 10
    (run/'summary.json').write_text(json.dumps(summary))
    assert not retention.prune(run, root)['eligible']
    assert (run/'checkpoints/01_after_A/model.safetensors').exists()
    assert (run/'recovery/A.pt').exists()


def test_refuse_result_and_symlink_targets(tmp_path):
    root, run, _ = make_run(tmp_path)
    with pytest.raises(ValueError): retention.plan(root/'result/study', root)
    (root/'result').mkdir()
    secret = root/'result/keep'
    secret.write_bytes(b'protected')
    old = run/'checkpoints/01_after_A/model.safetensors'
    old.unlink()
    old.symlink_to(secret)
    with pytest.raises(ValueError, match='symlink'): retention.prune(run, root)
    assert secret.read_bytes() == b'protected' and old.is_symlink()


def test_refuse_cleanup_if_final_export_or_metric_provenance_is_invalid(tmp_path):
    root, run, _ = make_run(tmp_path)
    final = run/'checkpoints/02_after_B/model.safetensors'
    raw = final.read_bytes()
    final.unlink()
    with pytest.raises(ValueError, match='Incomplete final'): retention.prune(run, root)
    final.write_bytes(raw)
    (run/'paper_metrics.json').write_text(json.dumps(dict(source_summary_sha256='stale')))
    with pytest.raises(ValueError, match='metrics'): retention.prune(run, root)
    assert (run/'checkpoints/01_after_A/model.safetensors').exists()


def test_refuse_truncated_final_shard_even_when_it_is_nonempty(tmp_path):
    root, run, _ = make_run(tmp_path)
    final = run/'checkpoints/02_after_B/model.safetensors'
    final.write_bytes(final.read_bytes()[:-1])
    with pytest.raises(ValueError, match='Truncated'):
        retention.prune(run, root)
    assert (run/'checkpoints/01_after_A/model.safetensors').exists()


def test_sharded_final_export_checks_tensor_index_and_total_size(tmp_path):
    root, run, _ = make_run(tmp_path)
    final = run/'checkpoints/02_after_B'
    (final/'model.safetensors').unlink()
    write_weights(final/'shard1.safetensors', 'first')
    write_weights(final/'shard2.safetensors', 'second')
    index = {'metadata':{'total_size':16}, 'weight_map':{'first':'shard1.safetensors','second':'shard2.safetensors'}}
    path = final/'model.safetensors.index.json'
    path.write_text(json.dumps(index))
    assert retention.plan(run, root)['final_model']['tensors'] == 2
    index['weight_map']['missing'] = 'shard1.safetensors'
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match='do not match'):
        retention.prune(run, root)
    assert (run/'checkpoints/01_after_A/model.safetensors').exists()


def test_refuse_to_remove_old_method_states_without_the_final_state(tmp_path):
    root, run, _ = make_run(tmp_path)
    (run/'ewc/02_after_B.pt').unlink()
    with pytest.raises(ValueError, match='final method state'):
        retention.prune(run, root)
    assert (run/'ewc/01_after_A.pt').exists()
    assert (run/'checkpoints/01_after_A/model.safetensors').exists()


def test_explicit_final_only_evaluation_keeps_final_and_removes_unneeded_history(tmp_path):
    root, run, summary = make_run(tmp_path)
    summary['config']['checkpoint_scope'] = 'final'
    del summary['evaluations']['01_after_A']
    del summary['stage_status']['01_after_A']
    (run/'summary.json').write_text(json.dumps(summary))
    (run/'paper_metrics.json').unlink()
    assert retention.prune(run, root)['eligible']
    assert not (run/'checkpoints/01_after_A').exists()
    assert (run/'checkpoints/02_after_B/model.safetensors').exists()


def test_default_evaluation_entry_automatically_prunes_after_required_tests(tmp_path, monkeypatch):
    from scripts.parameters import parse_args
    from ouro_pipeline import evaluation
    root, run, _ = make_run(tmp_path)
    monkeypatch.setattr(evaluation, 'REPO_ROOT', root)
    monkeypatch.setattr(evaluation, 'run_in_container', lambda *args: None)
    monkeypatch.delenv('OURO_KEEP_ALL_CHECKPOINTS', raising=False)
    args = parse_args(['evaluate','--run-dir',str(run),'--checkpoint-scope','all'])
    evaluation.run(args)
    assert not (run/'checkpoints/01_after_A').exists()
    assert (run/'checkpoints/02_after_B/model.safetensors').exists()








def test_completed_run_resume_accepts_only_audited_pruning(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import training_resume
    root, run, summary = make_run(tmp_path)
    args = SimpleNamespace(output_dir=run, tasks=['A','B'], method='ewc', model='base')
    monkeypatch.setattr(training_resume, 'training_config', lambda _: summary['config'])
    final = run/'checkpoints/02_after_B'
    for name in ('tokenizer_config.json','modeling_ouro.py','configuration_ouro.py'):
        (final/name).write_text('{}')
    retention.prune(run, root)
    assert training_resume.resume_plan(args)[1:] == (2, str(final))
    (run/'checkpoint_retention.json').unlink()
    with pytest.raises(FileNotFoundError): training_resume.resume_plan(args)


def test_reporting_preserves_past_task_metrics_after_weight_pruning(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import checkpoint_reporting
    root, run, summary = make_run(tmp_path)
    summary['config'].update(tasks=['FOMC','ScienceQA'],primary_metrics={'FOMC':'accuracy','ScienceQA':'accuracy'},wandb_mode='disabled')
    summary['evaluations'] = {'01_after_FOMC':{'FOMC':{'samples':100,'accuracy':.8}},
        '02_after_ScienceQA':{'FOMC':{'samples':100,'accuracy':.6},'ScienceQA':{'samples':100,'accuracy':.9}}}
    summary['stage_status'] = {name: {'evaluation':'complete'} for name in summary['evaluations']}
    (run/'summary.json').write_text(json.dumps(summary))
    (run/'paper_metrics.json').unlink()
    (run/'checkpoints/02_after_B').rename(run/'checkpoints/02_after_ScienceQA')
    # Stage one weights are absent, but the original evaluations remain.
    monkeypatch.setattr(checkpoint_reporting, 'write_summary', lambda value, _: summary.update(value))
    checkpoint_reporting.run(SimpleNamespace(run_dir=run,checkpoint='02_after_ScienceQA'))
    assert set(summary['performance_matrix']) == {'01_after_FOMC','02_after_ScienceQA'}
    assert summary['continual_aggregates']['backward_transfer'] == pytest.approx(-.2)
