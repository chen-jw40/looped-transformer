#!/usr/bin/env python3
import argparse
import json

import torch

from ouro_pipeline.data import AnswerOnlyCollator
from ouro_pipeline.modeling import add_shared_lora, final_exit_loss, load_ouro, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Ouro-1.4B")
    parser.add_argument("--loops", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The LoRA smoke test requires a CUDA GPU")
    tokenizer = load_tokenizer(args.model)
    model = add_shared_lora(load_ouro(args.model, args.loops, "cuda"))
    model.train()
    batch = AnswerOnlyCollator(tokenizer)([{"prompt": "1 + 1 = ", "answer": "2"}])
    batch = {key: value.cuda() for key, value in batch.items()}
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
    loss, _ = final_exit_loss(model, batch, args.loops)
    if not torch.isfinite(loss):
        raise AssertionError(f"Non-finite loss: {loss.item()}")
    loss.backward()
    gradient_report = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            finite = parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
            gradient_report[name] = {"has_gradient": parameter.grad is not None, "finite": bool(finite)}
            if parameter.grad is not None and not finite:
                raise AssertionError(f"Non-finite gradient: {name}")
    if not any(item["has_gradient"] for item in gradient_report.values()):
        raise AssertionError("No LoRA gradients were produced")
    b_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_B" in name
    ]
    if not b_gradients or not any(gradient is not None and gradient.abs().max().item() > 0 for gradient in b_gradients):
        raise AssertionError("The zero-initialized LoRA B matrices did not receive a non-zero gradient")
    optimizer.step()
    changed = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if not torch.isfinite(parameter).all():
                raise AssertionError(f"Non-finite updated parameter: {name}")
            if not torch.equal(before[name], parameter):
                changed.append(name)
    if not changed:
        raise AssertionError("Optimizer step did not update any LoRA parameter")
    print(json.dumps({"loss": loss.item(), "trainable_tensors": len(gradient_report), "updated_tensors": len(changed), "passed": True}, indent=2))


if __name__ == "__main__":
    main()
