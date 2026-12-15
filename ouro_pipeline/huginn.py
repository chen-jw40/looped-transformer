"""Huginn adapter for answer-only SFT and physical-weight activation protection."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import shutil
import sys
import time

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ouro_pipeline.subspace import FullDepthActivationCollector


def physical_linears(model):
    network = model.network if isinstance(model, HuginnTrainingModel) else model
    for name, module in network.named_modules():
        if isinstance(module, nn.Linear) and module.weight.requires_grad:
            if name.startswith('transformer.') or name == 'lm_head':
                yield name, module


class HuginnTrainingModel(nn.Module):
    """Expose the existing answer-only loop while explicitly controlling TBPTT."""
    def __init__(self, network, loops=32, backprop_depth=8):
        super().__init__()
        if not 0 < backprop_depth <= loops:
            raise ValueError('Require 0 < backprop_depth <= loops')
        self.network = network
        self.total_ut_steps = loops
        self.backprop_depth = backprop_depth
        self.config = network.config

    def forward(self, input_ids, attention_mask=None, exit_at_step=None, **kwargs):
        loops = self.total_ut_steps if exit_at_step is None else exit_at_step + 1
        depth = min(self.backprop_depth, loops) if self.training and torch.is_grad_enabled() else 0
        # The recurrent core shares weights between its no-grad prefix and
        # differentiable suffix. Autocast's cached prefix casts are detached;
        # reusing them in the suffix silently drops core/adapter gradients and
        # can corrupt non-reentrant checkpoint recomputation on older Torch.
        # Retain the caller's precision while disabling only its cast cache.
        device = input_ids.device.type
        mixed_training = depth > 0 and torch.is_autocast_enabled(device)
        context = (torch.autocast(device, dtype=torch.get_autocast_dtype(device), cache_enabled=False)
                   if mixed_training else nullcontext())
        with context:
            return self.network(input_ids=input_ids, attention_mask=attention_mask,
                num_steps=(loops - depth, depth), use_cache=False,
                output_details=dict(return_logits=True, return_latents=False, return_head=False, return_stats=False))


def load_huginn(path, loops=32, backprop_depth=8, device='cuda', dtype=torch.float32):
    network = AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True,
        local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    network.config.mean_recurrence = loops
    network.config.mean_backprop_depth = backprop_depth
    network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    # Huginn's native checkpoint implementation uses its own explicit non-reentrant call.
    network.gradient_checkpointing = True
    return HuginnTrainingModel(network, loops, backprop_depth)


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError('Huginn tokenizer requires BOS/EOS')
    return tokenizer


def export_model(model, tokenizer, destination, source):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.pending')
    if temporary.exists():
        raise RuntimeError(f'Inspect uncommitted checkpoint export: {temporary}')
    temporary.mkdir(parents=True)
    model.network.save_pretrained(temporary, safe_serialization=True, max_shard_size='2GB')
    tokenizer.save_pretrained(temporary)
    for name in ('raven_modeling_minimal.py', 'raven_config_minimal.py'):
        shutil.copy2(Path(source) / name, temporary / name)
    temporary.rename(destination)


class HuginnActivationCollector(FullDepthActivationCollector):
    """Depths count core calls; prelude/coda/head each have one physical call.

    The recurrent adapter is sampled at every recurrence, including the input
    concatenation. Tied embedding/head weights are protected through the head.
    No extra coda/head applications are invented at intermediate depths.
    """
    def __init__(self, model, loops, mode='all', max_vectors=1024, vectors_per_call=16):
        if mode not in {'all', 'first', 'last'}:
            raise ValueError(mode)
        self.max_vectors, self.vectors_per_call = max_vectors, vectors_per_call
        self.chunks, self.counts, self.handles = {}, {}, []
        self.valid_positions = self.position_count = None
        self.depth = -1
        self.loops, self.mode = loops, mode
        network = model.network if isinstance(model, HuginnTrainingModel) else model
        self.names = list(dict(physical_linears(model)))

        def reset(_module, _args):
            self.depth = -1
        self.handles.append(model.register_forward_pre_hook(reset))

        def mark(_module, _args):
            self.depth += 1
            if self.depth >= loops:
                raise RuntimeError('Unexpected extra Huginn recurrent call during calibration')
        self.handles.append(network.transformer.adapter.register_forward_pre_hook(mark))
        for name, module in physical_linears(model):
            recurrent = name.startswith('transformer.core_block.') or name == 'transformer.adapter'
            depth = 0 if name.startswith('transformer.prelude.') else loops - 1

            def record(_module, args, key=name, is_recurrent=recurrent, once_depth=depth):
                current = self.depth if is_recurrent else once_depth
                selected_depth = 0 if mode == 'first' else loops - 1
                if not is_recurrent or mode == 'all' or current == selected_depth:
                    self._record(f'{key}@ut{current}', args[0])
            self.handles.append(module.register_forward_pre_hook(record))

    def expected_keys(self):
        result = set()
        for name in self.names:
            recurrent = name.startswith('transformer.core_block.') or name == 'transformer.adapter'
            depths = range(self.loops) if recurrent and self.mode == 'all' else [
                0 if name.startswith('transformer.prelude.') or (recurrent and self.mode == 'first')
                else self.loops - 1]
            result.update(f'{name}@ut{depth}' for depth in depths)
        return result

    def tensors(self):
        result = super().tensors()
        if set(result) != self.expected_keys():
            raise RuntimeError(f'Huginn activation coverage differs: missing={self.expected_keys() - result.keys()}')
        return result


def recurrent_generation_cache(network):
    """Keep native cache semantics without retaining unused Q/QKV storage."""
    # Transformers4.55 makes DynamicCache.key_cache/value_cache read-only
    # properties. The pinned Huginn class assigns its own per-depth dictionaries.
    # Override those two properties locally while preserving Huginn's update and
    # position logic, without modifying the downloaded model or shared packages.
    original_cache = getattr(sys.modules[type(network).__module__], 'HuginnDynamicCache')
    class CompatibleRecurrentCache(original_cache):
        @property
        def key_cache(self):
            return self._huginn_keys
        @key_cache.setter
        def key_cache(self, value):
            self._huginn_keys = value
        @property
        def value_cache(self):
            return self._huginn_values
        @value_cache.setter
        def value_cache(self, value):
            self._huginn_values = value

        def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
            # Native update stores unbind views for every token and depth. K is
            # a view of the rotated Q+K allocation, V of the fused Q+K+V one;
            # retaining both pins five tensors' worth of storage instead of two.
            # Clone once per layer call, before unbinding, to own just K and V.
            # Values, native stack layout, recurrence, batches and RNG stay exact.
            return super().update(
                key_states.clone(memory_format=torch.contiguous_format),
                value_states.clone(memory_format=torch.contiguous_format),
                step_idx_tensor, lookup_strategy)

    return CompatibleRecurrentCache()


def greedy_predictions(model, tokenizer, prompt_ids, loops, max_new_tokens=16, return_details=False):
    """Equal-length batches avoid the native model's ignored padding mask.

    The caller groups prompts by exact truncated token length. Native recurrent
    KV caches are retained for incremental decoding; no inference-only scalar
    num_steps is ever passed through the training adapter.
    """
    if not prompt_ids or len({len(ids) for ids in prompt_ids}) != 1:
        raise ValueError('Generation requires a nonempty batch of equal-length prompts')
    network = model.network if isinstance(model, HuginnTrainingModel) else model
    device = next(network.parameters()).device
    ids = torch.tensor(prompt_ids, device=device, dtype=torch.long)
    produced = [[] for _ in prompt_ids]
    done = torch.zeros(len(prompt_ids), dtype=torch.bool, device=device)
    cache = recurrent_generation_cache(network)
    length = ids.shape[1]
    decode_cumulative_seconds = []
    decode_started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        for step in range(max_new_tokens):
            kwargs = dict(num_steps=loops, use_cache=True, past_key_values=cache,
                output_details=dict(return_logits=True, return_latents=False, return_head=False, return_stats=False))
            if step:
                kwargs['cache_position'] = torch.tensor([length + step - 1], device=device)
            output = network(input_ids=ids, **kwargs)
            cache = output.past_key_values
            token = output.logits[:, -1].argmax(-1)
            for i, value in enumerate(token.tolist()):
                if not done[i] and value != tokenizer.eos_token_id:
                    produced[i].append(value)
            done |= token == tokenizer.eos_token_id
            all_done = bool(done.all())
            decode_cumulative_seconds.append(time.perf_counter() - decode_started)
            if all_done:
                break
            ids = token[:, None]
    texts = [tokenizer.decode(row, skip_special_tokens=True) for row in produced]
    if return_details:
        return dict(texts=texts, generated_tokens=[len(row) for row in produced],
                    decode_steps=step+1, decode_cumulative_seconds=decode_cumulative_seconds, hit_limit=[not value for value in done.tolist()])
    return texts
