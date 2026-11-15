import json
from types import SimpleNamespace

import pytest

from scripts.study_statistics import run


def make_run(root, seed, accuracy=.8):
    path = root / f'seed{seed}'
    path.mkdir()
    config = dict(method='full', seed=seed, tasks=['FOMC','Py150'], eval_split='test', eval_limit=None,
                  primary_metrics={'FOMC':'accuracy','Py150':'similarity'})
    evaluations = {'01_after_FOMC': {'FOMC': {'accuracy':.9,'samples':10}},
                   '02_after_Py150': {'FOMC': {'accuracy':accuracy,'samples':10}, 'Py150':{'similarity':60.,'samples':20}}}
    matrix = {stage: {task: {'metric':'similarity' if task=='Py150' else 'accuracy',
                            'value': cell.get('accuracy',cell.get('similarity'))} for task,cell in cells.items()}
              for stage,cells in evaluations.items()}
    summary = dict(config=config, training_status='complete', evaluations=evaluations,
                   performance_matrix=matrix, stage_status={s:{'evaluation':'complete'} for s in evaluations},
                   data_sources=[dict(task=t,split=s,sha256='original') for t in config['tasks'] for s in ['train','eval','test']])
    (path/'summary.json').write_text(json.dumps(summary))
    return path


def test_scale_sample_sd_and_all_stage_provenance(tmp_path):
    runs = [make_run(tmp_path,42,.8), make_run(tmp_path,43,.6)]
    output = tmp_path/'stats'
    run(SimpleNamespace(runs=runs, output_dir=output))
    payload = json.loads((output/'statistics.json').read_text())
    group = payload['groups'][0]
    assert group['statistics']['final_macro_100']['mean'] == pytest.approx(65.)
    assert group['statistics']['final_macro_100']['sample_sd'] == pytest.approx(50**.5)
    assert group['statistics']['bwt_pp']['mean'] == pytest.approx(-20.)
    assert payload['sd_ddof'] == 1 and len(payload['sources']) == 2
    assert payload['sources'][0]['test_samples'] == {'FOMC':10,'Py150':20}


@pytest.mark.parametrize('change', ['partial', 'split', 'limit', 'samples'])
def test_incomplete_and_nonformal_results_are_rejected_before_writing(tmp_path,change):
    path = make_run(tmp_path,42)
    summary = json.loads((path/'summary.json').read_text())
    if change=='partial': del summary['evaluations']['01_after_FOMC']['FOMC']
    if change=='split': summary['config']['eval_split']='eval'
    if change=='limit': summary['config']['eval_limit']=1
    if change=='samples': summary['evaluations']['02_after_Py150']['FOMC']['samples']=1
    (path/'summary.json').write_text(json.dumps(summary))
    output=tmp_path/'stats'
    with pytest.raises(ValueError):run(SimpleNamespace(runs=[path],output_dir=output))
    assert not output.exists()


def test_different_rank_protocols_and_datasets_are_kept_separate(tmp_path):
    left,right=make_run(tmp_path,42),make_run(tmp_path,43)
    summary=json.loads((right/'summary.json').read_text())
    summary['config']['basis_max_rank']=32
    (right/'summary.json').write_text(json.dumps(summary))
    output=tmp_path/'stats'
    run(SimpleNamespace(runs=[left,right],output_dir=output))
    result=json.loads((output/'statistics.json').read_text())
    assert len(result['groups']) == 2
    assert all(g['statistics']['final_macro_100']['sample_sd'] is None for g in result['groups'])
