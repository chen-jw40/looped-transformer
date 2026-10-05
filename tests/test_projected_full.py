import torch
from torch import nn

from ouro_pipeline.projected_full import HistoricalFullWeightProjection
from ouro_pipeline.subspace import BasisStore, FullDepthActivationCollector


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(5, 5, bias=False)
        self.self_attn.o_proj = nn.Linear(5, 5, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(5, 5, bias=False)

    def forward(self, x, current_ut):
        x = self.self_attn.q_proj(x)
        x = self.self_attn.o_proj(x)
        return self.mlp.down_proj(x)


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyDecoder()])
        self.norm = nn.LayerNorm(5)
        self.early_exit_gate = nn.Linear(5, 1)

    def forward(self, x):
        for depth in range(2):
            x = self.layers[0](x, current_ut=depth)
            x = self.norm(x)
            x = x + self.early_exit_gate(x)
        return x


class TinyOuro(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyCore()
        self.lm_head = nn.Linear(5, 7, bias=False)

    def forward(self, x):
        return self.lm_head(self.model(x))


def test_collects_only_selected_depth_for_every_linear():
    torch.manual_seed(3)
    model = TinyOuro()
    with FullDepthActivationCollector(model, 12, 3, target_depth=1) as collector:
        model(torch.randn(2, 4, 5))
        samples = collector.tensors()
    assert set(samples) == {
        "layers.0.self_attn.q_proj@ut1", "layers.0.self_attn.o_proj@ut1",
        "layers.0.mlp.down_proj@ut1", "lm_head@ut1", "early_exit_gate@ut1",
    }
    assert all(value.shape == (3, 5) for value in samples.values())
    basis = BasisStore()
    basis.update(samples, max_rank=2, residual_tolerance=0.1)
    assert "lm_head@ut1" in basis.bases
    assert collector.handles == []


def test_projected_full_weights_survive_adamw_steps():
    torch.manual_seed(5)
    model = TinyOuro()
    u, _ = torch.linalg.qr(torch.randn(5, 2))
    keys = ("layers.0.self_attn.q_proj", "layers.0.self_attn.o_proj", "lm_head", "early_exit_gate")
    bases = {f"{key}@ut1": u for key in keys}
    bases["layers.0.mlp.down_proj@ut0"] = u
    guard = HistoricalFullWeightProjection(model, bases)
    assert len(guard.constraints) == len(keys) + 1
    reference = {key: weight.detach().clone() @ protected_u
                 for key, weight, protected_u, *_ in guard.constraints}
    gate_bias = model.model.early_exit_gate.bias.detach().clone()
    initial_q = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    initial_mlp = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.1)
    for _ in range(4):
        optimizer.zero_grad()
        model(torch.randn(2, 3, 5)).square().mean().backward()
        optimizer.step()
        guard.after_step()
        for key, weight, protected_u, *_ in guard.constraints:
            torch.testing.assert_close(weight @ protected_u, reference[key], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(model.model.early_exit_gate.bias, gate_bias)
    assert not torch.equal(model.model.layers[0].self_attn.q_proj.weight, initial_q)
    assert not torch.equal(model.model.layers[0].mlp.down_proj.weight, initial_mlp)
    assert guard.diagnostics()["optimizer_steps_checked"] == 4


def test_empty_history_and_o_proj_scope():
    model = TinyOuro()
    empty = HistoricalFullWeightProjection(model, {})
    assert not empty.constraints
    empty.after_step()
    u = torch.linalg.qr(torch.randn(5, 1))[0]
    bases = {
        "layers.0.self_attn.q_proj@ut0": u,
        "layers.0.self_attn.o_proj@ut0": u,
    }
    only_o = HistoricalFullWeightProjection(model, bases, scope="o-proj")
    assert [key for key, *_ in only_o.constraints] == ["layers.0.self_attn.o_proj"]


def test_large_finite_projection_residual_is_reported_without_aborting():
    torch.manual_seed(0)
    model = TinyOuro()
    weight = model.model.layers[0].self_attn.o_proj.weight
    with torch.no_grad():
        weight.zero_()
    u = torch.linalg.qr(torch.randn(5, 2))[0]
    guard = HistoricalFullWeightProjection(
        model, {"layers.0.self_attn.o_proj@ut0": u}, scope="o-proj"
    )
    with torch.no_grad():
        weight.copy_(torch.randn_like(weight) * 1e8)
    guard.after_step()
    assert guard.diagnostics()["max_WU_history_scaled_error"] > 1e-4
    assert guard.diagnostics()["optimizer_steps_checked"] == 1


def test_route_switch_still_protects_every_old_task_depth():
    torch.manual_seed(11)
    model = TinyOuro()
    u = torch.linalg.qr(torch.randn(5, 2))[0]
    key = "layers.0.self_attn.o_proj"
    bases = {f"{key}@ut0": u[:, :1], f"{key}@ut1": u[:, 1:2]}
    guard = HistoricalFullWeightProjection(model, bases, scope="o-proj")
    assert guard.diagnostics()["history_union_ranks"][key] == 2
    assert guard.diagnostics()["historical_basis_depths"] == [0, 1]
    weight = model.model.layers[0].self_attn.o_proj.weight
    before = weight.detach() @ u
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    for _ in range(3):
        optimizer.zero_grad()
        model(torch.randn(2, 3, 5)).square().mean().backward()
        optimizer.step()
        guard.after_step()
        torch.testing.assert_close(weight @ u, before, atol=1e-5, rtol=1e-5)


def test_projected_cli_keeps_task_sampling_depths():
    from scripts.parameters import parse_args

    args = parse_args(["train", "--method", "projected", "--output-dir", "/tmp/projected_full_test", "--tasks", "FOMC", "ScienceQA"])
    assert args.route_depths == [0, 0]
    assert not hasattr(args, "history_scope")
