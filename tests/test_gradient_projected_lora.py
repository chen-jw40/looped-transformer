import torch
from torch import nn
from ouro_pipeline.projected_lora import HistoricalUpdateProjection, union_basis


def model():
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Module()])
    layer = root.layers[0]
    layer.self_attn = nn.Module()
    proj = nn.Module()
    layer.self_attn.o_proj = proj
    proj.lora_A = nn.ModuleDict({'default': nn.Linear(8, 3, bias=False)})
    proj.lora_B = nn.ModuleDict({'default': nn.Linear(3, 8, bias=False)})
    return root, proj.lora_A['default'].weight, proj.lora_B['default'].weight


def test_first_task_exact_adam_equivalence_and_rng():
    torch.manual_seed(42)
    m, a, b = model()
    a2, b2 = nn.Parameter(a.detach().clone()), nn.Parameter(b.detach().clone())
    rng = torch.get_rng_state().clone()
    guard = HistoricalUpdateProjection(m, {})
    assert torch.equal(rng, torch.get_rng_state())
    opt = torch.optim.AdamW([a,b], lr=.01)
    ref = torch.optim.AdamW([a2,b2], lr=.01)
    for _ in range(3):
        opt.zero_grad(); ref.zero_grad()
        (b@a).square().sum().backward()
        (b2@a2).square().sum().backward()
        opt.step(); guard.after_step(); ref.step()
        assert torch.equal(a,a2) and torch.equal(b,b2)


def test_actual_adam_updates_preserve_history():
    torch.manual_seed(3)
    m,a,b = model()
    u,_ = torch.linalg.qr(torch.randn(8,2))
    guard = HistoricalUpdateProjection(m, {'layers.0.self_attn.o_proj@ut0':u})
    expected = (b@a@u).detach().clone()
    opt = torch.optim.AdamW([a,b],lr=.03,weight_decay=.1)
    for _ in range(10):
        opt.zero_grad()
        ((b@a)-torch.randn(8,8)).square().sum().backward()
        opt.step(); guard.after_step()
        torch.testing.assert_close(b@a@u,expected,atol=1e-5,rtol=1e-5)
    assert guard.diagnostics()['optimizer_steps_checked']==10


def test_repeated_basis_does_not_add_arbitrary_directions():
    u,_=torch.linalg.qr(torch.randn(8,2))
    joint=union_basis({'layers.0.self_attn.o_proj@ut0':u,
                       'layers.0.self_attn.o_proj@ut1':u},'layers.0.self_attn.o_proj')
    assert joint.shape==(8,2)
    torch.testing.assert_close(joint@joint.T,u@u.T,atol=1e-5,rtol=1e-5)
