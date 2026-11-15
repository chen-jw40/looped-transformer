"""NSCL production-path configuration, recurrent statistics and recovery checks."""
from contextlib import ExitStack, contextmanager, nullcontext
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from ouro_pipeline import full_training, recovery, training
from ouro_pipeline.nscl import NSCLBasisStore, NSCLUpdateProjection
from scripts.parameters import parse_args, training_config
from tests.test_early_stopping import Tokenizer
from tests.test_osft import tiny_ouro
from tests.test_training_recovery import Model


def test_nscl_config_retains_own_options_without_changing_other_methods():
    args = parse_args(['train', '--method', 'nscl', '--output-dir', 'runs/unused', '--resume'])
    config = training_config(args)
    assert config['nscl_alpha'] == 10.
    assert config['nscl_protection_rank'] is None
    assert config['nscl_decay_mode'] == 'decoupled'
    assert config['checkpoint_scope'] == 'all'
    assert not {'basis_max_rank', 'history_rank', 'basis_strategy', 'basis_svd_method',
                'gpm_energy_threshold', 'gpm_max_rank'} & config.keys()
    for method in ['full', 'projected', 'gpm', 'osft', 'ewc', 'olora', 'lora', 'joint']:
        legacy = training_config(parse_args(['train', '--method', method, '--output-dir', 'runs/unused']))
        assert not {key for key in legacy if key.startswith('nscl_')}


@pytest.mark.parametrize('extra', [
    ['--basis-depth-mode', 'last'], ['--basis-strategy', 'joint_greedy'],
    ['--update-projection', 'depth_compensated'], ['--nscl-alpha', 'nan'],
    ['--nscl-alpha', '.5'], ['--nscl-protection-rank', '0'],
])
def test_nscl_rejects_incompatible_settings(extra):
    with pytest.raises(SystemExit):
        parse_args(['train', '--method', 'nscl', '--output-dir', 'runs/unused', *extra])


def test_nscl_options_do_not_silently_apply_to_other_methods():
    for extra in [['--nscl-alpha', '30'], ['--nscl-protection-rank', '128'],
                  ['--nscl-decay-mode', 'coupled']]:
        with pytest.raises(SystemExit):
            parse_args(['train', '--method', 'gpm', '--output-dir', 'runs/unused', *extra])


def test_nscl_training_refuses_to_fall_back_to_adamw(tmp_path):
    args = parse_args(['train', '--method', 'nscl', '--output-dir', str(tmp_path),
                       '--tasks', 'FOMC', '--epochs', '1', '--max-length', '20'])
    with pytest.raises(ValueError, match='requires its optimizer projection controller'):
        training.train_task(Model(), Tokenizer(), [dict(prompt='Q', answer='A')], args, 'FOMC')


@contextmanager
def cpu_pipeline(initial, tokenizer):
    real_fork = torch.random.fork_rng
    def load_model(path, *args, **kwargs):
        if str(path) == 'models/Ouro-1.4B':
            return copy.deepcopy(initial)
        return AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32)
    with ExitStack() as stack:
        for name, value in [('is_available', True), ('is_bf16_supported', True), ('current_device', 0),
                            ('get_device_name', 'CPU mock'), ('max_memory_allocated', 0), ('max_memory_reserved', 0)]:
            stack.enter_context(patch.object(torch.cuda, name, return_value=value))
        for name in ('reset_peak_memory_stats', 'synchronize'):
            stack.enter_context(patch.object(torch.cuda, name))
        stack.enter_context(patch.object(full_training, 'load_ouro', side_effect=load_model))
        stack.enter_context(patch.object(full_training, 'load_tokenizer', return_value=tokenizer))
        stack.enter_context(patch.object(training, 'move', side_effect=lambda batch, _: batch))
        stack.enter_context(patch('torch.autocast', side_effect=lambda *args, **kwargs: nullcontext()))
        stack.enter_context(patch('torch.random.fork_rng', side_effect=lambda **kwargs: real_fork(devices=[])))
        stack.enter_context(patch.dict(os.environ, {'OURO_RECOVERY_ENABLED': '1'}))
        yield


def setup_pipeline(tmp_path, cap):
    torch.manual_seed(73)
    initial = tiny_ouro()
    records = [dict(prompt='Q', answer='A'), dict(prompt='QQ', answer='AA')]
    for task in ('FOMC', 'ScienceQA'):
        folder = tmp_path / 'data' / task
        folder.mkdir(parents=True)
        for split in ('train', 'eval', 'test'):
            (folder / f'{split}.json').write_text(json.dumps(records))
    tokenizer = Tokenizer()
    tokenizer.save_pretrained = lambda path: (Path(path) / 'tokenizer_config.json').write_text('{}')
    args = ['train', '--method', 'nscl', '--data-root', str(tmp_path / 'data'),
            '--tasks', 'FOMC', 'ScienceQA', '--epochs', '1', '--max-length', '20',
            '--loops', '4', '--train-limit', '2', '--micro-batch-size', '2',
            '--gradient-accumulation', '1', '--stat-samples', '2',
            '--stat-vectors-per-layer', '4', '--stat-vectors-per-call', '2',
            '--weight-decay', '.01', '--no-early-stopping']
    if cap is not None:
        args.extend(['--nscl-protection-rank', str(cap)])
    return initial, tokenizer, args


@pytest.mark.parametrize('cap', [None, 2])
def test_two_task_nscl_collects_all_decoder_loops_and_final_heads(tmp_path, cap):
    initial, tokenizer, base = setup_pipeline(tmp_path, cap)
    output = tmp_path / 'run'
    with cpu_pipeline(initial, tokenizer):
        full_training.run(parse_args(base + ['--output-dir', str(output)]))
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['training_status'] == 'complete'
    protocol = summary['projection_protocol']
    assert protocol['fixed_protection_rank'] == cap
    assert protocol['nscl_alpha'] == 10.
    assert protocol['decay_mode'] == 'decoupled'
    assert protocol['parameter_update_projection'] is True
    assert protocol['post_optimizer_weight_projection'] is False
    assert summary['training'][1]['projection_diagnostics']['adam_candidate_update_projection'] is True
    assert summary['training'][1]['projection_diagnostics']['max_update_basis_scaled_error'] < 2e-5
    stores = [NSCLBasisStore.load(stage['basis']) for stage in summary['stages']]
    assert stores[-1].task_count == 2
    for stage, store in zip(summary['stages'], stores):
        assert stage['basis_storage_bytes'] == sum(stage['basis_storage_breakdown'].values())
        rows = stage['sampled_vectors_by_depth']
        assert 'lm_head@ut3' in rows and 'lm_head@ut0' not in rows
        assert all(f'layers.0.self_attn.q_proj@ut{d}' in rows for d in range(4))
        assert store.counts['layers.0.self_attn.q_proj'] == sum(
            s['sampled_vectors_by_depth'][f'layers.0.self_attn.q_proj@ut{d}']
            for s in summary['stages'][:store.task_count] for d in range(4))
        if cap is not None:
            assert all(r['new_rank'] == cap for r in stage['basis_updates'])
    assert (output / 'continuation/02_after_ScienceQA.pt').is_file()


def test_nscl_task_boundary_resume_preserves_training_and_covariance(tmp_path):
    initial, tokenizer, base = setup_pipeline(tmp_path, 2)
    reference, partial = tmp_path / 'reference', tmp_path / 'partial'
    real_train = training.train_task
    def pause(*args, **kwargs):
        if args[4] == 'ScienceQA':
            raise recovery.TrainingPaused('task-boundary test pause')
        return real_train(*args, **kwargs)
    with cpu_pipeline(initial, tokenizer):
        full_training.run(parse_args(base + ['--output-dir', str(reference)]))
        with patch.object(training, 'train_task', side_effect=pause), pytest.raises(recovery.TrainingPaused):
            full_training.run(parse_args(base + ['--output-dir', str(partial)]))
        state_path = partial / 'bases/01_after_FOMC.pt'
        history = NSCLBasisStore.load(state_path)
        history.task_count = 2
        history.save(state_path)
        with pytest.raises(ValueError, match='Restored NSCL history differs'):
            full_training.run(parse_args(base + ['--output-dir', str(partial), '--resume']))
        history.task_count = 1
        history.save(state_path)
        full_training.run(parse_args(base + ['--output-dir', str(partial), '--resume']))
    left = load_file(reference / 'checkpoints/02_after_ScienceQA/model.safetensors')
    right = load_file(partial / 'checkpoints/02_after_ScienceQA/model.safetensors')
    for name in left:
        torch.testing.assert_close(left[name], right[name], rtol=1e-6, atol=1e-8)
    a, b = [NSCLBasisStore.load(p / 'bases/02_after_ScienceQA.pt') for p in (reference, partial)]
    assert a.counts == b.counts and a.task_count == b.task_count == 2
    for key in a.covariances:
        # Reloading dense HF weights changes strides and FP32 reduction order;
        # covariance accumulation is FP64 but consumes those FP32 activations.
        torch.testing.assert_close(a.covariances[key], b.covariances[key], rtol=2e-6, atol=1e-7)
        torch.testing.assert_close(a.bases[key] @ a.bases[key].T, b.bases[key] @ b.bases[key].T,
                                   rtol=1e-5, atol=1e-6)


def test_nscl_optimizer_resume_is_bit_exact(tmp_path):
    torch.manual_seed(61)
    initial = Model()
    args = parse_args(['train', '--method', 'nscl', '--output-dir', str(tmp_path), '--tasks', 'FOMC',
        '--epochs', '2', '--max-length', '24', '--micro-batch-size', '1', '--gradient-accumulation', '2',
        '--weight-decay', '.01', '--nscl-protection-rank', '2'])
    records = [dict(prompt='Q' * (i % 3 + 1), answer='AA') for i in range(5)]
    store = NSCLBasisStore(protection_rank=2)
    store.update({'lm_head@ut3': torch.randn(15, 8)})
    def guard(model):
        return NSCLUpdateProjection(model, store, decay_mode='decoupled')
    reference = copy.deepcopy(initial)
    projection = guard(reference)
    with patch.object(training, 'move', side_effect=lambda b, _: b), patch.dict(os.environ, {'OURO_RECOVERY_ENABLED': '0'}):
        torch.manual_seed(71)
        expected = training.train_task(reference, Tokenizer(), records, args, 'FOMC', update_projection=projection)
    model = copy.deepcopy(initial)
    candidate = guard(model)
    with patch.object(training, 'move', side_effect=lambda b, _: b), patch.dict(os.environ, {'OURO_RECOVERY_ENABLED': '1'}), \
         patch.object(recovery, 'deadline_reached', return_value=True):
        torch.manual_seed(71)
        with pytest.raises(recovery.TrainingPaused):
            training.train_task(model, Tokenizer(), records, args, 'FOMC', update_projection=candidate)
    model = copy.deepcopy(initial)
    candidate = guard(model)
    with patch.object(training, 'move', side_effect=lambda b, _: b), patch.dict(os.environ, {'OURO_RECOVERY_ENABLED': '1'}), \
         patch.object(recovery, 'deadline_reached', return_value=False):
        actual = training.train_task(model, Tokenizer(), records, args, 'FOMC', update_projection=candidate)
    assert actual == expected
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert candidate.diagnostics() == projection.diagnostics()
