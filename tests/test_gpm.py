import copy
from contextlib import nullcontext
import json
import os
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ouro_pipeline.gpm import GPMBasisStore,GPMGradientProjection,update_memory
from scripts.parameters import parse_args,training_config
from tests.test_early_stopping import Tokenizer


def numpy_reference(rows,old,threshold):
    a=rows.T
    total=np.square(a).sum()
    residual=a if old is None else a-old@(old.T@a)
    u,s,_=np.linalg.svd(residual,full_matrices=False)
    fractions=s*s/total
    if old is None:
        count=int((np.cumsum(fractions)<threshold).sum())
        return u[:,:count]
    covered=(total-np.square(residual).sum())/total
    count=0
    while covered<threshold and count<len(s):
        covered+=fractions[count];count+=1
    return np.concatenate([old,u[:,:count]],axis=1)[:,:a.shape[0]]


def test_released_first_and_later_svd_rules_match_independent_reference():
    rng=np.random.default_rng(12);old=None;q=None
    for _ in range(3):
        rows=rng.normal(size=(19,12))*np.geomspace(1,.03,12)
        expected=numpy_reference(rows,old,.95)
        actual,details=update_memory(torch.tensor(rows),q,.95)
        assert actual.shape[1]==expected.shape[1]
        np.testing.assert_allclose(actual.numpy()@actual.numpy().T,expected@expected.T,atol=2e-10)
        old=expected;q=actual
    # The author's first-task boundary deliberately excludes the crossing term.
    q,report=update_memory(torch.diag(torch.tensor([3.,2.,1.],dtype=torch.float64)),None,.8)
    assert q.shape[1]==1 and report['covered_fraction']<.8
    after,report=update_memory(torch.diag(torch.tensor([3.,2.,1.],dtype=torch.float64)),q,.8)
    assert after.shape[1]==2 and report['covered_fraction']>=.8


def test_pool_all_depths_append_old_span_and_grow_past_rank128(tmp_path):
    store=GPMBasisStore(.95);eye=torch.eye(256)
    for task in range(9):
        old=store.bases.get('layers.0.proj')
        inputs={f'layers.0.proj@ut{d}':eye[task*20+d*5:task*20+(d+1)*5] for d in range(4)}
        reports=store.update(inputs)
        q=store.bases['layers.0.proj']
        assert reports[0]['sampled_vectors']==20
        if old is not None:
            torch.testing.assert_close(q@(q.T@old),old,atol=2e-5,rtol=0)
        torch.testing.assert_close(q.T@q,torch.eye(q.shape[1]),atol=2e-5,rtol=0)
    assert store.bases['layers.0.proj'].shape[1]>128
    store.save(tmp_path/'state.pt');loaded=GPMBasisStore.load(tmp_path/'state.pt')
    assert loaded.task_count==9 and loaded.threshold==.95
    torch.testing.assert_close(loaded.bases['layers.0.proj'],q,atol=0,rtol=0)


def test_projection_is_before_adamw_without_post_weight_constraint():
    from tests.test_projected_full import TinyOuro
    torch.manual_seed(7);model=TinyOuro();reference=copy.deepcopy(model)
    q=torch.linalg.qr(torch.randn(5,2))[0];key='layers.0.self_attn.q_proj'
    guard=GPMGradientProjection(model,{key:q})
    opt=torch.optim.AdamW(model.parameters(),lr=.03,weight_decay=.1)
    other=torch.optim.AdamW(reference.parameters(),lr=.03,weight_decay=.1)
    x=torch.randn(2,3,5)
    model(x).square().mean().backward();reference(x).square().mean().backward()
    before=model.model.layers[0].self_attn.q_proj.weight.detach().clone()@q
    guard.before_step()
    gradient=reference.model.layers[0].self_attn.q_proj.weight.grad
    gradient.sub_((gradient@q)@q.T)
    assert torch.linalg.vector_norm(model.model.layers[0].self_attn.q_proj.weight.grad@q)<1e-6
    opt.step();guard.after_step();other.step()
    for name,value in reference.state_dict().items():torch.testing.assert_close(model.state_dict()[name],value,atol=0,rtol=0)
    assert not torch.allclose(model.model.layers[0].self_attn.q_proj.weight@q,before,atol=1e-5)
    assert guard.diagnostics()['post_optimizer_weight_projection'] is False


def test_gpm_cli_has_energy_memory_without_hidden_fixed_rank():
    args=parse_args(['train','--method','gpm','--output-dir','runs/unused','--resume'])
    config=training_config(args)
    assert config['gpm_energy_threshold']==.95 and config['checkpoint_scope']=='all'
    assert not {'basis_max_rank','history_rank','basis_strategy','basis_svd_method'}&config.keys()
    legacy=training_config(parse_args(['train','--output-dir','runs/unused']))
    assert 'gpm_energy_threshold' not in legacy
    for extra in [['--basis-depth-mode','last'],['--basis-strategy','joint_greedy'],
                  ['--update-projection','depth_compensated'],['--gpm-energy-threshold','1']]:
        with pytest.raises(SystemExit):parse_args(['train','--method','gpm','--output-dir','runs/unused',*extra])


@pytest.mark.parametrize('cap',[None,2])
def test_two_task_gpm_with_real_ouro_and_frozen_old_span(tmp_path,cap):
    from ouro_pipeline import full_training
    from tests.test_osft import tiny_ouro
    model=tiny_ouro();tokenizer=Tokenizer()
    records=[dict(prompt='Q'*(i+1),answer='A') for i in range(3)]
    for task in ['FOMC','ScienceQA']:
        d=tmp_path/'data'/task;d.mkdir(parents=True)
        for split in ['train','eval','test']:(d/f'{split}.json').write_text(json.dumps(records))
    args=parse_args(['train','--method','gpm','--output-dir',str(tmp_path/'run'),
        '--data-root',str(tmp_path/'data'),'--tasks','FOMC','ScienceQA','--epochs','1',
        '--max-length','32','--train-limit','3','--stat-samples','3','--micro-batch-size','1',
        '--gradient-accumulation','2','--stat-vectors-per-call','2','--stat-vectors-per-layer','4',
        *(['--gpm-max-rank',str(cap)] if cap is not None else [])])
    cpu_fork=torch.random.fork_rng
    with patch.object(full_training,'load_ouro',return_value=model), \
         patch.object(full_training,'load_tokenizer',return_value=tokenizer), \
         patch.object(tokenizer,'save_pretrained',create=True), \
         patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.is_bf16_supported',return_value=True), \
         patch('torch.cuda.current_device',return_value=0), \
         patch('torch.autocast',side_effect=lambda *a,**kw:nullcontext()), \
         patch('torch.random.fork_rng',side_effect=lambda **kw:cpu_fork(devices=[])), \
         patch('ouro_pipeline.training.move',side_effect=lambda b,_:b), \
         patch.dict(os.environ,{'OURO_RECOVERY_ENABLED':'0'}):
        full_training.run(args)
    s=json.loads((args.output_dir/'summary.json').read_text())
    assert s['training_status']=='complete'
    assert s['projection_protocol']['fixed_rank_cap']==cap
    assert s['projection_protocol']['post_optimizer_weight_projection'] is False
    assert s['training'][1]['projection_diagnostics']['max_gradient_basis_scaled_error']<1e-5
    stores=[GPMBasisStore.load(stage['basis']) for stage in s['stages']]
    if cap is not None:
        assert all(q.shape[1]<=cap for store in stores for q in store.bases.values())
    assert len(stores[0].bases)==9
    for stage in s['stages']:
        assert 'lm_head@ut3' in stage['sampled_vectors_by_depth']
        assert 'lm_head@ut0' not in stage['sampled_vectors_by_depth']
        assert 'layers.0.self_attn.q_proj@ut0' in stage['sampled_vectors_by_depth']
    for key,q in stores[0].bases.items():
        new=stores[1].bases[key];torch.testing.assert_close(new@(new.T@q),q,atol=2e-5,rtol=0)
    assert (args.output_dir/'continuation/02_after_ScienceQA.pt').exists()


def test_gpm_optimizer_recovery_is_bit_exact(tmp_path):
    from ouro_pipeline import recovery,training
    from tests.test_training_recovery import Model
    torch.manual_seed(61);initial=Model()
    args=parse_args(['train','--method','gpm','--output-dir',str(tmp_path),'--tasks','FOMC',
        '--epochs','2','--max-length','24','--micro-batch-size','1','--gradient-accumulation','2'])
    records=[dict(prompt='Q'*(i%3+1),answer='AA') for i in range(5)]
    def guard(m):return GPMGradientProjection(m,{'lm_head':torch.eye(8)[:,:2]})
    ref=copy.deepcopy(initial);g=guard(ref)
    with patch.object(training,'move',side_effect=lambda b,_:b),patch.dict(os.environ,{'OURO_RECOVERY_ENABLED':'0'}):
        torch.manual_seed(71);expected=training.train_task(ref,Tokenizer(),records,args,'FOMC',update_projection=g)
    model=copy.deepcopy(initial);p=guard(model)
    with patch.object(training,'move',side_effect=lambda b,_:b),patch.dict(os.environ,{'OURO_RECOVERY_ENABLED':'1'}),patch.object(recovery,'deadline_reached',return_value=True):
        torch.manual_seed(71)
        with pytest.raises(recovery.TrainingPaused):training.train_task(model,Tokenizer(),records,args,'FOMC',update_projection=p)
    model=copy.deepcopy(initial);p=guard(model)
    with patch.object(training,'move',side_effect=lambda b,_:b),patch.dict(os.environ,{'OURO_RECOVERY_ENABLED':'1'}),patch.object(recovery,'deadline_reached',return_value=False):
        actual=training.train_task(model,Tokenizer(),records,args,'FOMC',update_projection=p)
    assert actual==expected
    for name,value in ref.state_dict().items():torch.testing.assert_close(model.state_dict()[name],value,atol=0,rtol=0)
    assert p.diagnostics()==g.diagnostics()
