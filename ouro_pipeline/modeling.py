from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_path: str | Path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_ouro(model_path: str | Path, loop_count: int, device: str, dtype: torch.dtype | None = None):
    """Set loop depth before construction and assert the runtime copy agrees."""
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.total_ut_steps = loop_count
    config.use_cache = False
    if dtype is None:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.config.total_ut_steps = loop_count
    model.model.total_ut_steps = loop_count
    assert model.model.total_ut_steps == loop_count
    return model


def set_loop_count(model, loop_count: int):
    """Set Ouro's runtime loop count through plain and PEFT-wrapped models."""
    if hasattr(model, "config"):
        model.config.total_ut_steps = loop_count
    changed = 0
    for module in model.modules():
        if hasattr(module, "total_ut_steps"):
            module.total_ut_steps = loop_count
            changed += 1
        if hasattr(module, "config") and hasattr(module.config, "total_ut_steps"):
            module.config.total_ut_steps = loop_count
    if changed == 0:
        raise RuntimeError("Could not find Ouro's runtime total_ut_steps field")
    return changed


def add_shared_lora(model, rank: int = 16, alpha: int = 32):
    physical_o_projections = [
        name for name, _ in model.named_modules() if name.endswith("self_attn.o_proj")
    ]
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["o_proj"],
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, config)
    adapter_count = sum(1 for name, _ in model.named_modules() if name.endswith("lora_A.default"))
    if adapter_count != len(physical_o_projections):
        raise RuntimeError(
            f"Expected one LoRA per physical o_proj ({len(physical_o_projections)}), "
            f"found {adapter_count}"
        )
    non_lora_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if non_lora_trainable:
        raise RuntimeError(f"Unexpected trainable base parameters: {non_lora_trainable}")
    return model


def final_exit_loss(model, batch: dict[str, torch.Tensor], loop_count: int):
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=None,
        exit_at_step=loop_count - 1,
        use_weighted_exit=False,
        use_cache=False,
        logits_to_keep=0,
    )
    logits = outputs.logits
    loss = F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
        batch["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
    )
    return loss, logits
