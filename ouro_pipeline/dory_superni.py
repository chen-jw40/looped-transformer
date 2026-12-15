"""Dory sequential training with full-test evaluation on SuperNI."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from ouro_pipeline import huginn_superni as protocol
from ouro_pipeline.subspace import FullDepthActivationCollector


class DoryTrainingModel(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def recurrent_parameters(self):
        cfg = self.network.config
        return self.network.model.layers[cfg.n_input_layers:cfg.n_input_layers + cfg.n_recurrent_layers].parameters()

    def answer_loss(self, batch):
        # Only labeled next-token positions contribute to the original cross entropy.
        # Avoid materializing full-vocabulary logits for the long instruction prefix.
        hidden = self.network.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                    use_cache=False).last_hidden_state
        shifted = batch['labels'][:, 1:]
        valid = shifted != -100
        logits = self.network.lm_head(hidden[:, :-1][valid])
        return nn.functional.cross_entropy(logits.float(), shifted[valid])

    def forward(self, input_ids, attention_mask=None):
        # During calibration the head must see every content position.
        return self.network(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)


def load_model(path, loops, depth, device='cuda'):
    if loops != depth:
        raise ValueError('This training protocol requires full recurrent backpropagation')
    network, info = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, dtype=torch.float32, attn_implementation='sdpa',
        output_loading_info=True)
    for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs', 'conversion_errors'):
        if info.get(key):
            raise RuntimeError(f'Dory checkpoint loading mismatch: {key}={info[key]}')
    cfg = network.config
    if cfg.model_type != 'dory' or len(network.model.layers) != cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers:
        raise ValueError('Unexpected Dory architecture')
    cfg.n_recurrent_loops = loops
    cfg.recurrent_kv_cache_mode = 'per_loop'
    network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    print(f'Dory loaded {sum(p.numel() for p in network.parameters()):,} parameters, {loops} loops, full backward', flush=True)
    return DoryTrainingModel(network.to(device))


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if tokenizer.eos_token_id is None or tokenizer.bos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError('Dory special token configuration is incomplete')
    return tokenizer


def physical_linears(model):
    for name, module in model.network.named_modules():
        if isinstance(module, nn.Linear) and module.weight.requires_grad:
            yield name, module


class DoryActivationCollector(FullDepthActivationCollector):
    def __init__(self, model, loops, mode, max_vectors, vectors_per_call):
        if mode not in ('all', 'first', 'last') or loops != model.network.config.n_recurrent_loops:
            raise ValueError(f'Invalid Dory collection mode or loop count: {mode}, {loops}')
        self.max_vectors, self.vectors_per_call = max_vectors, vectors_per_call
        self.chunks, self.counts, self.handles = {}, {}, []
        self.valid_positions = self.position_count = None
        self.calls = {}
        self.expected = set()
        cfg = model.network.config

        selected_depth = 0 if mode == 'first' else loops - 1

        def reset(module, args):
            self.calls.clear()
        self.handles.append(model.register_forward_pre_hook(reset))
        for name, module in physical_linears(model):
            layer = int(name.split('.')[2]) if name.startswith('model.layers.') else cfg.num_hidden_layers
            recurrent = cfg.n_input_layers <= layer < cfg.n_input_layers + cfg.n_recurrent_layers
            fixed_depth = 0 if layer < cfg.n_input_layers else loops - 1
            depths = range(loops) if recurrent else [fixed_depth]
            if recurrent and mode != 'all':
                depths = [selected_depth]
            self.expected.update(f'{name}@ut{d}' for d in depths)

            def record(_module, args, key=name, repeated=recurrent, singleton=fixed_depth):
                calls = self.calls.get(key, 0)
                if calls >= (loops if repeated else 1):
                    raise RuntimeError(f'Unexpected extra Dory linear call: {key}')
                self.calls[key] = calls + 1
                if not repeated or mode == 'all' or calls == selected_depth:
                    self._record(f'{key}@ut{calls if repeated else singleton}', args[0])
            self.handles.append(module.register_forward_pre_hook(record))

    def tensors(self):
        result = super().tensors()
        if set(result) != self.expected:
            raise RuntimeError(f'Incomplete Dory activation coverage: {self.expected - set(result)}')
        return result


def export_model(model, tokenizer, destination, source):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + '.pending')
    temporary.mkdir(parents=True)
    model.network.save_pretrained(temporary, max_shard_size='4GB')
    tokenizer.save_pretrained(temporary)
    temporary.rename(destination)


@torch.inference_mode()
def generate(model, tokenizer, prompts, loops, max_new_tokens, return_details=True):
    if not prompts or len({len(p) for p in prompts}) != 1 or loops != model.network.config.n_recurrent_loops:
        raise ValueError('Dory generation requires equal-length prompts and matched loop depth')
    ids = torch.tensor(prompts, device=next(model.parameters()).device)
    eos = model.network.generation_config.eos_token_id
    stop_ids = {tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])}
    generated = [[] for _ in prompts]
    done = [False] * len(prompts)
    cache = None
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.is_cuda, cache_enabled=False):
        for _ in range(max_new_tokens):
            output = model.network(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = output.cache
            ids = output.logits[:, -1].argmax(-1, keepdim=True)
            for i, token in enumerate(ids.flatten().tolist()):
                if token in stop_ids:
                    done[i] = True
                elif not done[i]:
                    generated[i].append(token)
            if all(done):
                break
    texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
    if return_details:
        return dict(texts=texts, generated_tokens=list(map(len, generated)), hit_limit=[not d for d in done])
    return texts


def verified_attention_replay(config):
    receipt = Path(config['output_dir']) / 'attention_replay.json'
    if not receipt.is_file():
        return None
    record = protocol.read(receipt)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if record['config_sha256'] != fingerprint:
        raise ValueError(f'Attention replay configuration mismatch in {receipt}')
    windows = {(item['task'], item['epoch_index'], item['window_index']): item['ordered_ids_sha256']
               for item in record['math_sdpa_windows']}

    def context(task, epoch, index, batches, rows):
        expected = windows.get((task, epoch, index))
        if expected is None:
            return nullcontext()
        ids = [rows[i]['id'] for batch in batches for i in batch]
        if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != expected:
            raise ValueError(f'Attention replay sample order mismatch in {receipt}')
        from torch.nn.attention import SDPBackend, sdpa_kernel
        print(f'Using verified math SDPA for {task} epoch={epoch + 1} window={index + 1}', flush=True)
        return sdpa_kernel(SDPBackend.MATH)

    return context


def math_attention_retry(config, *, directory=None):
    """Retry a rejected accumulation window once, before any optimizer update."""
    directory = Path(directory) if directory is not None else Path(config['output_dir']) / 'attention_fallbacks'
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    @contextmanager
    def retry(task, epoch, index, batches, rows, reason):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ids = [rows[i]['id'] for batch in batches for i in batch]
        receipt = directory / f'{task}_epoch{epoch + 1}_window{index + 1}_{time.time_ns()}.json'
        record = dict(config_sha256=fingerprint, seed=config['seed'], task=task,
                      epoch_index=epoch, window_index=index, failure=reason,
                      ordered_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                      examples=len(ids), micro_batches=len(batches), backend='math_sdpa',
                      rng_restored=True, status='started', started=time.time())
        protocol.save_json(receipt, record)
        print(f'Replaying unchanged accumulation window with math SDPA: {reason}', flush=True)
        try:
            with sdpa_kernel(SDPBackend.MATH):
                yield
        except BaseException as error:
            record.update(status='failed', retry_error=str(error), finished=time.time())
            protocol.save_json(receipt, record)
            raise
        else:
            record.update(status='finite_loss_and_gradients', finished=time.time())
            protocol.save_json(receipt, record)

    return retry


def make_lora(model, config):
    from ouro_pipeline.lora import ContinualLoRA
    names = [f'network.model.layers.{i}.self_attn.{part}_proj'
             for i in range(len(model.network.model.layers)) for part in ('q', 'v')]
    targets = [(name, model.get_submodule(name)) for name in names]
    if not all(isinstance(layer, nn.Linear) for _, layer in targets):
        raise ValueError('Sequential LoRA requires physical Dory Q/V projections')
    return ContinualLoRA(model, rank=config['lora_rank'], alpha=config['lora_alpha'],
                         dropout=config['lora_dropout'], targets=targets)


def run(config):
    if config['model_family'] != 'dory' or config['variant'] not in ('seqft', 'joint', 'cdjsp-svd', 'local', 'random', 'gpm', 'nscl', 'first', 'last', 'lora'):
        raise ValueError('Unsupported Dory experiment configuration')
    protocol.run(config, load_model=load_model, tokenizer_loader=load_tokenizer, export=export_model,
                 linears=physical_linears, collector_type=DoryActivationCollector, generate=generate,
                 adapter_factory=make_lora if config['variant'] == 'lora' else None,
                 window_context=verified_attention_replay(config), retry_window_context=math_attention_retry(config))


if __name__ == '__main__':
    try:
        cfg = protocol.read(sys.argv[1])
        run(cfg)
        from ouro_pipeline.checkpoint_retention import after_evaluation
        from scripts.parameters import REPO_ROOT
        after_evaluation(cfg['output_dir'], REPO_ROOT)
    except protocol.Paused as error:
        print(error, flush=True)
        raise SystemExit(75)
