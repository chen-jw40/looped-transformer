"""Check the generic PBS entry against both retained benchmark protocols."""
import json
import os
import subprocess

import pytest

from scripts.parameters import CL15_TASKS, REPO_ROOT, TASKS, TRACE_EPOCHS


@pytest.mark.parametrize('benchmark', ['trace', 'cl15'])
@pytest.mark.parametrize('algorithm', ['joint', 'local', 'full', 'lora', 'olora', 'ewc', 'osft', 'gpm', 'nscl', 'mixed'])
def test_generic_pbs_is_runnable_without_study_or_smoke_files(tmp_path, benchmark, algorithm):
    output = tmp_path / 'unused'
    env = {**os.environ, 'PBS_DRY_RUN':'1', 'PBS_O_WORKDIR':str(REPO_ROOT),
           'ALGORITHM':algorithm, 'BENCHMARK':benchmark, 'RUN_DIR':str(output), 'SEED':'43'}
    for name in ['DATA_ROOT', 'MODEL', 'RESUME', 'GPM_RANK', 'NSCL_RANK', 'RANK', 'HISTORY_RANK']:
        env.pop(name, None)
    result = subprocess.run(['bash', 'pbs/train.pbs'], env=env, cwd=REPO_ROOT,
                            text=True, capture_output=True, check=True)
    config = json.loads(result.stdout)
    assert config['micro_batch_size'] == 8 and config['gradient_accumulation'] == 16
    assert config['seed'] == 43 and not config['early_stopping']
    assert config['tasks'] == (TASKS if benchmark == 'trace' else CL15_TASKS)
    assert config['train_limit'] == (5000 if benchmark == 'trace' else None)
    assert config['max_length'] == (4096 if benchmark == 'trace' else 512)
    assert config['weight_decay'] == (0 if benchmark == 'trace' else .01)
    assert config['checkpoint_scope'] == ('final' if algorithm == 'mixed' else 'all')
    if benchmark == 'trace':
        assert config['epochs_by_task'] == TRACE_EPOCHS
    else:
        assert config['epochs'] == 2 and config['max_new_tokens'] == 16
    if algorithm in {'joint', 'local'}:
        assert config['basis_strategy'] == ('joint_greedy' if algorithm == 'joint' else 'joint_local')
        assert config['basis_max_rank'] == config['history_rank'] == 128
        assert config['stat_vectors_per_call'] == 16 and config['stat_vectors_per_layer'] == 1024
    assert not output.exists()


def test_generic_pbs_resume_and_fixed_baseline_budget(tmp_path):
    for algorithm, variable, key in [('nscl','NSCL_RANK','nscl_protection_rank'),('gpm','GPM_RANK','gpm_max_rank')]:
        env = {**os.environ, 'PBS_DRY_RUN':'1', 'ALGORITHM':algorithm, variable:'128',
               'BENCHMARK':'trace', 'RUN_DIR':str(tmp_path / algorithm), 'RESUME':'1'}
        result = subprocess.run(['bash','pbs/train.pbs'], env=env, cwd=REPO_ROOT,
                                text=True, capture_output=True, check=True)
        config = json.loads(result.stdout)
        assert config[key] == 128 and config['resume']
