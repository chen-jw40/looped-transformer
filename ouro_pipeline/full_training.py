"""Shared protocol for unconstrained and depth-aware projected full fine-tuning."""
from __future__ import annotations
import json
import hashlib
import random
import shutil
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ouro_pipeline.data import AnswerOnlyCollator, PromptAnswerDataset, fixed_subset, read_split
from ouro_pipeline.modeling import load_ouro, load_tokenizer, set_loop_count
from ouro_pipeline.projected_full import HistoricalFullWeightProjection, iter_full_linears
from ouro_pipeline.subspace import ACTIVATION_SAMPLING_PROTOCOL, BasisStore, FullDepthActivationCollector
from ouro_pipeline.adaptive_subspace import AdaptiveBasisStore, SELECTORS
from ouro_pipeline.random_subspace import RandomBasisStore
from ouro_pipeline.gpm import GPMActivationCollector, GPMBasisStore, GPMGradientProjection
from ouro_pipeline.nscl import NSCLBasisStore, NSCLUpdateProjection
from scripts.parameters import training_config

@torch.inference_mode()
def collect_history(model, tokenizer, records, args, task, depth):
    from ouro_pipeline.training import move, prompt_truncation
    pooled = getattr(args, 'method', None) in {'gpm', 'nscl'}
    selected = fixed_subset(records, args.stat_samples, args.seed)
    loader = DataLoader(
        PromptAnswerDataset(selected),
        batch_size=1,
        shuffle=False,
        collate_fn=AnswerOnlyCollator(
            tokenizer,
            args.max_length,
            prompt_truncation=prompt_truncation(args, task),
        ),
    )
    set_loop_count(model, args.loops)
    model.eval()
    special_token_ids = set(getattr(tokenizer, 'all_special_ids', []))
    special_token_ids.update((getattr(tokenizer, name, None) for name in ('bos_token_id', 'eos_token_id', 'pad_token_id')))
    collector_type = GPMActivationCollector if pooled else FullDepthActivationCollector
    extra = dict(loops=args.loops) if pooled else {}
    with collector_type(
        model,
        args.stat_vectors_per_layer,
        args.stat_vectors_per_call,
        args.projection_scope,
        target_depth=depth,
        **extra,
    ) as collector:
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for batch in loader:
                batch = move(batch, 'cuda')
                collector.set_batch(batch['input_ids'], batch['attention_mask'], special_token_ids)
                model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=None,
                    use_cache=False,
                    exit_at_step=args.loops - 1,
                    logits_to_keep=1,
                )
        activations = collector.tensors()
    depths = range(args.loops) if depth is None else [depth]
    expected = {f'{key}@ut{d}' for (key, _) in iter_full_linears(model, scope=args.projection_scope) for d in depths if not pooled or key.startswith('layers.') or d == args.loops - 1}
    missing = expected - activations.keys()
    if not expected or missing:
        raise RuntimeError(f'{task}: missing history activations: {sorted(missing)}')
    return (activations, len(selected))

def run(args):
    gpm = args.method == 'gpm'
    nscl = args.method == 'nscl'
    projected = args.method in {'projected', 'gpm', 'nscl'}
    overlap = projected and args.basis_strategy == 'joint_overlap'
    random_protection = projected and args.basis_strategy == 'random_orthogonal'
    adaptive = projected and (args.basis_strategy in SELECTORS or overlap or random_protection)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    osft = args.method == 'osft'
    olora = args.method == 'olora'
    lora = args.method == 'lora'
    gorp = args.method == 'gorp'
    ella = args.method == 'ella'
    adapters = olora or lora or gorp or ella
    ewc = args.method == 'ewc'
    if args.output_dir.resolve().is_relative_to(Path('result').resolve()):
        raise ValueError('New training experiments must write to runs/, not result/')
    resuming = getattr(args, 'resume', False)
    (restored_summary, completed, model_path) = (None, 0, args.model)
    if resuming:
        from scripts.training_resume import resume_plan
        (restored_summary, completed, model_path) = resume_plan(args)
        if completed == len(args.tasks):
            print('All training tasks are complete; continuing to evaluation', flush=True)
            return
    elif args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Full fine-tuning requires a CUDA GPU with BF16 autocast support')
    from ouro_pipeline.training import init_wandb, train_task, write_summary
    args.output_dir.mkdir(parents=True, exist_ok=resuming)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    run = init_wandb(args, args.output_dir)
    tokenizer = load_tokenizer(args.model)
    model = load_ouro(args.model if adapters else model_path, args.loops, 'cuda', dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if not all((parameter.requires_grad for parameter in model.parameters())):
        raise RuntimeError('Full fine-tuning requires every model parameter to be trainable')
    olora_controller = None
    ewc_controller = None
    if ewc:
        from ouro_pipeline.ewc import ContinualEWC
        ewc_controller = ContinualEWC(model, args.ewc_lambda)
        if completed:
            ewc_controller.load(args.output_dir / 'ewc' / f'{completed:02d}_after_{args.tasks[completed - 1]}.pt')
    if adapters:
        from ouro_pipeline.olora import ContinualOLoRA
        if gorp:
            from ouro_pipeline.gorp import ContinualGORP
            olora_controller = ContinualGORP(model, args.lora_rank, args.lora_alpha, args.lora_dropout,
                args.gorp_rank, args.gorp_projection_gap, args.gorp_scale, args.gorp_energy_threshold)
        elif ella:
            from ouro_pipeline.ella import ContinualELLA
            olora_controller = ContinualELLA(model, args.lora_rank, args.lora_alpha, args.lora_dropout, args.ella_lambda)
        elif lora:
            from ouro_pipeline.lora import ContinualLoRA
            olora_controller = ContinualLoRA(model, args.lora_rank, args.lora_alpha, args.lora_dropout)
        else:
            olora_controller = ContinualOLoRA(
                model,
                args.olora_rank,
                args.olora_alpha,
                args.olora_dropout,
                args.olora_orthogonality_weight,
                args.olora_norm_weight,
            )
        if completed:
            state = torch.load(
                args.output_dir / 'adapters' / f'{completed:02d}_after_{args.tasks[completed - 1]}.pt',
                map_location='cpu',
                weights_only=True,
            )
            olora_controller.load_adapter_state(state)
    bases = RandomBasisStore(args.history_rank, args.basis_svd_method, args.seed) if random_protection else AdaptiveBasisStore(
        args.history_rank,
        'joint_greedy' if overlap else args.basis_strategy,
        args.basis_svd_method,
    ) if adaptive else NSCLBasisStore(args.nscl_alpha, args.nscl_protection_rank) if nscl else GPMBasisStore(args.gpm_energy_threshold, getattr(args, 'gpm_max_rank', None)) if gpm else BasisStore() if projected else None
    summary = {
        'config': training_config(args),
        'method': 'GORP released LLaMA variant: q/v adapters and gate low-rank Adam with historical first-moment projection' if gorp else 'ELLA: fresh q/v adapters with cumulative-update Hadamard alignment penalty' if ella else 'multi-task diagonal empirical EWC' if ewc else 'Sequential LoRA with one fixed-rank q/v adapter' if lora else 'O-LoRA with incremental frozen adapters and input-A overlap regularization' if olora else 'OSFT with task-stage weight-SVD budgets' if osft else 'Adam-NSCL: pooled historical covariance and projected Adam updates' if nscl else 'GPM: pooled all-depth append-only activation SVD and pre-AdamW gradient projection' if gpm else f'full fine-tuning with {args.basis_strategy} historical protection' if adaptive else 'full fine-tuning with final-depth activation projection' if projected and args.basis_depth_mode == 'last' else 'full fine-tuning with all-depth activation projection' if projected and args.basis_depth_mode == 'all' else 'full fine-tuning with task-depth activation projection' if projected else 'unconstrained full fine-tuning',
        'projection_scope': args.projection_scope if projected else None,
        'precision': 'FP32 parameters and Adam states; FP64 historical covariance; BF16 autocast; gradient checkpointing' if nscl else 'FP32 parameters and AdamW states; BF16 autocast; gradient checkpointing',
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'tf32_allowed': torch.backends.cuda.matmul.allow_tf32,
        'training': [],
        'stages': [],
        'evaluations': {},
        'evaluation_engine': 'vLLM (Python experiment evaluate entry)',
        'wandb_run_id': run.id if run is not None else None,
        'training_status': 'running',
    }
    if lora:
        from ouro_pipeline.lora import PAPER_URL, REFERENCE_URL
        summary['lora_protocol'] = dict(paper=PAPER_URL, reference_code=REFERENCE_URL, variant='one fixed-rank q/v adapter shared across tasks and loops', rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout, target_modules=['q_proj', 'v_proj'], reinitialize_between_tasks=False, historical_adapters=False, regularization=False, replay=False, optimizer_reset_per_task=True, checkpoint_format='dense export plus unmerged adapter state')
    if gorp:
        from ouro_pipeline.gorp import PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary['gorp_protocol'] = dict(paper=PAPER_URL, reference_code=REFERENCE_URL, reference_commit=REFERENCE_COMMIT,
            variant='released LLaMA q/v adapters plus trainable mlp.gate_proj; shared physical weights across loops',
            adapter_rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
            low_rank_optimizer_rank=args.gorp_rank, projection_gap=args.gorp_projection_gap, scale=args.gorp_scale,
            history='final biased Adam first moments; released strict first-task cumulative energy count',
            energy=args.gorp_energy_threshold, gradient_projection='before Adam moments in low-rank coordinates',
            history_projector='factored S(S^T G), algebraically equivalent to the released dense S S^T projector',
            optimizer_reset_per_task=True, epsilon=1e-6, decay='released post-update decoupled decay',
            adaptation='Ouro CL15 fixed lr1e-5 for both parameter groups instead of the original two learning rates; fixed2epochs and existing complete test protocol',
            numerical_guard='zero-energy moments preserve the prior space; CUDA SVD driver gesvd', replay=False)
    if ella:
        from ouro_pipeline.ella import PAPER_URL, PROJECT_URL
        summary['ella_protocol'] = dict(paper=PAPER_URL, project=PROJECT_URL, implementation='paper equations3–5; no usable official code link on the author project page at implementation time',
            adapter_rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout,
            coefficient=args.ella_lambda, coefficient_source='published LLaMA Order4 lambda; transferred without test-set tuning',
            objective='answer-token CE + lambda * sum ||scaled(B A) Hadamard W_past||_F^2',
            history='one dense aggregate of all previous scaled q/v updates per physical module',
            new_adapter_each_task=True, history_merged_into_base=True, replay=False, optimizer_reset_per_task=True,
            adaptation='Ouro K4 and fixed CL15 lr1e-5,2epochs,all55,650 training examples; differs from original models/training budget')
    if ewc:
        from ouro_pipeline.ewc import PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary['ewc_protocol'] = {'paper': PAPER_URL, 'reference_code': REFERENCE_URL, 'reference_commit': REFERENCE_COMMIT, 'variant': 'multi-task diagonal empirical Fisher; all historical task anchors', 'objective': 'CE + lambda/2 * sum_k sum_i F_ki * (theta_i - theta_ki)^2', 'lambda': args.ewc_lambda, 'fisher_samples_per_task': args.ewc_fisher_samples, 'fisher': 'mean of per-example squared gradients of mean answer-token CE', 'fisher_split': 'train', 'fisher_timing': 'after best eval-CE weights restored' if args.early_stopping else 'after final fixed-epoch weights', 'fisher_dropout': 'disabled; activation checkpointing enabled', 'regularization_storage': 'sum Fisher and Fisher-weighted historical center; parameter-independent constant omitted', 'reference_difference': 'TRACE updates Fisher during training and uses latest anchor; this uses post-task Fisher and all task anchors', 'optimizer_reset_per_task': True, 'replay': False, 'shared_across_loops': True, 'validation_metric': 'answer-token CE only, without regularization', 'adaptation': 'Ouro K=4/TRACE and existing project training protocol; not the original paper benchmark', 'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}}
    if olora:
        from ouro_pipeline.olora import PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary['olora_protocol'] = {'paper': PAPER_URL, 'reference_code': REFERENCE_URL, 'reference_commit': REFERENCE_COMMIT, 'variant': 'released code: input-side A, sum(abs(A_old @ A_new.T))', 'norm_penalty': 'sum of unsquared Frobenius norms of current A/B', 'rank_per_task': args.olora_rank, 'alpha': args.olora_alpha, 'dropout': args.olora_dropout, 'orthogonality_weight': args.olora_orthogonality_weight, 'norm_weight': args.olora_norm_weight, 'target_modules': ['q_proj', 'v_proj'], 'shared_across_loops': True, 'base_and_historical_factors_frozen': True, 'optimizer_reset_per_task': True, 'replay': False, 'validation_metric': 'answer-token CE only, without regularization', 'checkpoint_format': 'dense cumulative weights plus separate historical adapter factors', 'adaptation': 'Ouro K=4/TRACE; training hyperparameters recorded in config; differs from original training setup', 'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}}
    if osft:
        from ouro_pipeline.osft import StageOSFT, PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary['osft_protocol'] = {'paper': PAPER_URL, 'reference_code': REFERENCE_URL, 'reference_commit': REFERENCE_COMMIT, 'variant': 'Appendix A.10 task-stage budget; local Ouro adaptation', 'rank_schedule': 'floor((stage - 1) / total_tasks * min(weight.shape))', 'forward': 'FP32 dense reconstruction; BF16 linear autocast', 'svd_driver': 'gesvd', 'float32_matmul_precision': 'highest; TF32 disabled for OSFT', 'gradient_projection': True, 'post_adamw_parameter_projection': True, 'loop_depth_specific': False, 'optimizer_reset_per_task': True, 'checkpoint_format': 'dense Ouro weights after restoring best eval-loss factors', 'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}}
    summary['data_sources'] = [{'task': task, 'split': split, 'path': str((Path(args.data_root) / task / f'{split}.json').resolve()), 'sha256': hashlib.sha256((Path(args.data_root) / task / f'{split}.json').read_bytes()).hexdigest()} for task in args.tasks for split in ('train', 'eval', 'test')]
    if resuming:
        if summary['data_sources'] != restored_summary.get('data_sources'):
            raise ValueError('Recovery data sources differ from the original experiment')
        backup = args.output_dir / f'summary.before_resume.{time.time_ns()}.json'
        shutil.copy2(args.output_dir / 'summary.json', backup)
        summary = restored_summary
        summary['training_status'] = 'running'
        summary.pop('training_error', None)
        summary.setdefault(
            'recovery_history',
            [],
        ).append({'resumed_at': datetime.now(timezone.utc).isoformat(), 'checkpoint': model_path, 'completed_tasks': completed, 'restart_task': args.tasks[completed], 'summary_backup': str(backup), 'mode': 'optimizer boundary; restore model/AdamW/RNG/sampler/projection' if (args.output_dir / 'recovery' / f'{args.tasks[completed]}.pt').exists() else 'task boundary; interrupted task restarted with a fresh AdamW', 'rng': 'saved RNG at optimizer boundary when available; otherwise original seed and per-task DataLoader generator'})
        if projected and completed:
            basis_path = args.output_dir / 'bases' / f'{completed:02d}_after_{args.tasks[completed - 1]}.pt'
            bases = NSCLBasisStore.load(basis_path) if nscl else GPMBasisStore.load(basis_path) if gpm else RandomBasisStore.load(basis_path) if random_protection else AdaptiveBasisStore.load(basis_path) if adaptive else BasisStore.load(basis_path)
            if args.basis_strategy in SELECTORS and (bases.selector != args.basis_strategy
                    or bases.history_rank != args.history_rank or bases.svd_method != args.basis_svd_method):
                raise ValueError('Restored adaptive history differs from the training configuration')
            if random_protection and (bases.seed != args.seed or bases.history_rank != args.history_rank
                                      or bases.svd_method != args.basis_svd_method
                                      or {h['task_count'] for h in bases.history.values()} != {completed}):
                raise ValueError('Restored random protection differs from the frozen configuration/stage')
            if nscl and (bases.alpha != args.nscl_alpha or bases.protection_rank != args.nscl_protection_rank or bases.task_count != completed):
                raise ValueError('Restored NSCL history differs from the frozen configuration')
        print(
            f'Resuming full training after {completed} completed tasks from {model_path}; restarting {args.tasks[completed]}',
            flush=True,
        )
    if projected:
        summary['projection_protocol'] = {'basis_depth_mode': args.basis_depth_mode, 'basis_axes': ['physical_linear_module', 'loop_depth'], 'history_update': 'append residual directions; preserve existing basis', 'basis_max_rank_per_bank': args.basis_max_rank, 'stat_vectors_per_module_per_depth': args.stat_vectors_per_layer, 'constraint': 'W U = W_task_entry U; U is the orthogonal union of all stored depths', 'basis_max_rank_per_module_per_depth': args.basis_max_rank, 'scope': args.projection_scope}
        if adaptive:
            summary['projection_protocol'] = {'basis_depth_mode': args.basis_depth_mode, 'basis_strategy': args.basis_strategy, 'basis_axes': ['physical_linear_module'], 'history_axes': ['physical_linear_module', 'loop_depth'], 'history_update': 'task-equal trace-normalized second moments; truncated spectral merge; reselect directions', 'history_rank_per_depth': args.history_rank, 'basis_max_rank_per_module': args.basis_max_rank, 'svd_method': args.basis_svd_method, 'depth_weights': 'uniform over collected depths', 'stat_vectors_per_module_per_depth': args.stat_vectors_per_layer, 'constraint': 'W Q = W_task_entry Q; Q fixed during each task', 'scope': args.projection_scope}
            if args.basis_strategy in {'joint_greedy', 'joint_local'}:
                summary['projection_protocol'].update(selection_gain_scope='source_depth_only' if args.basis_strategy == 'joint_local' else 'all_depths', candidate_orthogonalization='global across all depths')
            elif args.basis_strategy == 'joint_svd':
                summary['projection_protocol'].update(selection='exact cross-depth factor SVD',
                    history_svd_method=args.basis_svd_method, joint_solver='FP64 factor Gram eigh, FP32 reduced QR')
            if random_protection:
                summary['projection_protocol'].update(
                    selection='isotropic Gaussian QR in the full module input space',
                    rank_rule='exact rank of shadow Joint greedy selection on this run history; same configured rank cap',
                    randomness='private CPU generator; SHA256(experiment seed, completed stage, physical module)',
                    redraw='after each completed task; frozen during the next task',
                    history_role='same Joint statistics and shadow selection for rank matching/diagnostics only',
                    first_task='unconstrained; no historical basis',
                    allocation_reference='same-run shadow Joint, not another run checkpoint',
                    ablation='replace protection directions only; same post-AdamW weight constraint')
            if overlap:
                summary['projection_protocol'].update(
                    selection='task-entry bounded coordinate swaps from Joint; frozen during each task',
                    selection_objective='mean tr(C_new[a] R C_old[b] R), R=I-QQ^T',
                    overlap_pair_mode=args.overlap_pair_mode,
                    overlap_coverage_floor=args.overlap_coverage_floor,
                    overlap_swap_fraction=args.overlap_swap_fraction,
                    floor_scope='each historical depth relative to its Joint reference coverage',
                    current_statistics='64 by default: current-task train samples BEFORE its training; exact sampled covariance in historical candidate span',
                    historical_statistics='unchanged task-equal H-rank per-depth Joint history; current task merged only AFTER training',
                    head_policy='unchanged Joint; overlap selection only on recurrent decoder linears',
                    extra_backward_passes=0, first_task='unconstrained; no historical memory',
                    limitation='frozen-input overlap proxy, not signed gradient interference or end-to-end retention')
        if gpm:
            from ouro_pipeline.gpm import PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
            summary['projection_protocol'] = dict(method='GPM', paper=PAPER_URL, reference_code=REFERENCE_URL, reference_commit=REFERENCE_COMMIT, basis_axes=['physical_linear_module'], activation_pool='raw concatenation across all loop depths', history_update='append residual singular directions; no spectral reselection', energy_threshold=args.gpm_energy_threshold, fixed_rank_cap=getattr(args, 'gpm_max_rank', None), svd='exact', first_task_rule='released code: count cumulative singular energy strictly below threshold', later_task_rule='append until old coverage plus residual singular energy reaches threshold', gradient_projection='before AdamW', post_optimizer_weight_projection=False, heads='final-exit input only; decoder physical linears pool all repeated calls', optimizer_adaptation='AdamW matches Ouro CL15; original released GPM uses SGD', scope=args.projection_scope, non_linear_parameters='existing Ouro trainability unchanged')
            if getattr(args, 'gpm_max_rank', None) is not None:
                summary['projection_protocol']['budget_policy'] = 'Append-only capped adaptation; keep old columns and stop appending when full; energy threshold may remain unmet'
        if nscl:
            summary['projection_protocol'] = dict(method='Adam-NSCL', paper='https://arxiv.org/abs/2103.07113', reference_code='https://github.com/ShipengWang/Adam-NSCL/blob/a2f39b4273aa300739c460b33a5e8d2c674632b2/optim/adam_svd.py', reference_commit='a2f39b4273aa300739c460b33a5e8d2c674632b2', basis_axes=['physical_linear_module'], activation_pool='raw sampled input rows pooled across all decoder loop calls; heads use final exit only', history_update='sampled-row-count weighted full uncentered covariance; no spectral history truncation', covariance_precision='FP64', nscl_alpha=args.nscl_alpha, null_space_rule='covariance singular value <= alpha * minimum singular value', fixed_protection_rank=args.nscl_protection_rank, budget_policy='original adaptive spectral threshold' if args.nscl_protection_rank is None else 'budget adaptation: protect top-r covariance directions; permit complement updates', optimizer='AdamW candidate update including decoupled weight decay, then null-space projection' if args.nscl_decay_mode == 'decoupled' else 'released Adam candidate update with coupled L2 weight decay, then null-space projection', decay_mode=args.nscl_decay_mode, projector_normalization='divide null projector by its Frobenius norm, sqrt(null rank)', optimizer_reset_per_task=True, gradient_projection=False, post_optimizer_weight_projection=False, parameter_update_projection=True, scope=args.projection_scope, non_linear_parameters='existing Ouro trainability unchanged; no additional BN/EWC rule', adaptation='Ouro shared-loop, sampled-token statistics and configured decay adaptation; original image architecture/protocol not reproduced')
        summary['projection_protocol']['activation_sampling'] = dict(ACTIVATION_SAMPLING_PROTOCOL)
        projectable = {id(parameter) for (_, module) in iter_full_linears(model, scope=args.projection_scope) for parameter in ((module.weight,) if nscl else (module.weight, module.bias)) if parameter is not None}
        summary['projection_coverage'] = {'trainable_parameters': sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad)), 'projectable_parameters': sum((parameter.numel() for parameter in model.parameters() if id(parameter) in projectable)), 'unprojected_parameter_names': [name for (name, parameter) in model.named_parameters() if parameter.requires_grad and id(parameter) not in projectable]}
    curves = {}
    write_summary(summary, args.output_dir)
    if resuming and completed and (overlap or args.method in {'gpm', 'nscl', 'osft', 'olora', 'ewc', 'lora', 'gorp', 'ella'}):
        from ouro_pipeline.recovery import restore_task_boundary
        restore_task_boundary(args, f'{completed:02d}_after_{args.tasks[completed - 1]}')
    try:
        for (stage, task) in enumerate(args.tasks, 1):
            if stage <= completed:
                continue
            started = time.perf_counter()
            if osft or adapters or ewc or nscl:
                torch.cuda.reset_peak_memory_stats()
            summary['current_training_stage'] = {'stage': stage, 'task': task, 'status': 'running'}
            write_summary(summary, args.output_dir)
            route_depth = args.route_depths[stage - 1] if projected and args.basis_depth_mode == 'task' else None
            if projected and args.basis_depth_mode == 'first':
                route_depth = 0
            if projected and args.basis_depth_mode == 'last':
                route_depth = args.loops - 1
            source_depths = (list(range(args.loops)) if route_depth is None else [route_depth]) if projected else []
            set_loop_count(model, args.loops)
            if adapters:
                olora_controller.begin_task(stage)
            records = read_split(args.data_root, task, 'train')
            active_bases = bases.bases if adaptive else None
            entry_report = None
            if overlap and stage > 1:
                from ouro_pipeline.overlap_subspace import load_selection, save_selection, select_store
                selection_path = args.output_dir / 'recovery' / f'{task}.overlap.pt'
                if selection_path.exists():
                    active_bases, entry_report = load_selection(selection_path, training_config(args), task, stage, bases)
                else:
                    selection_started = time.perf_counter()
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(args.seed + stage)
                        current_activations, current_samples = collect_history(model, tokenizer, records, args, task, None)
                        active_bases, selection_reports = select_store(
                            bases, current_activations, device=next(model.parameters()).device,
                            pair_mode=args.overlap_pair_mode, coverage_floor=args.overlap_coverage_floor,
                            swap_fraction=args.overlap_swap_fraction)
                        del current_activations
                    entry_report = dict(task=task, stage=stage, split='train', timing='before current-task training',
                                        samples=current_samples, source_seed=args.seed,
                                        selection_seconds=time.perf_counter() - selection_started,
                                        modules=selection_reports)
                    save_selection(selection_path, dict(format_version='overlap_entry_v1', config=training_config(args),
                                                        task=task, stage=stage, bases=active_bases, report=entry_report))
                diagnostics_path = args.output_dir / 'selection' / f'{stage:02d}_before_{task}.json'
                diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                diagnostics_path.write_text(json.dumps(entry_report, ensure_ascii=False, indent=2) + '\n')
            controller = HistoricalFullWeightProjection(
                model,
                {} if adaptive else bases.bases,
                scope=args.projection_scope,
                joint_bases=active_bases,
            ) if projected and (not (gpm or nscl)) else None
            if osft:
                controller = StageOSFT(model, stage, len(args.tasks), args.osft_tolerance)
            if gpm:
                controller = GPMGradientProjection(model, bases.bases, scope=args.projection_scope)
            if nscl:
                controller = NSCLUpdateProjection(
                    model,
                    bases,
                    scope=args.projection_scope,
                    decay_mode=args.nscl_decay_mode,
                )
                if stage > 1 and (not bases.bases):
                    raise RuntimeError(f'{task}: no historical NSCL subspaces were loaded')
            if gorp:
                controller = olora_controller
            if projected and (not (gpm or nscl)) and (stage > 1) and (not controller.constraints):
                raise RuntimeError(f'{task}: no historical full-weight constraints were built')
            try:
                report = train_task(
                    model,
                    tokenizer,
                    records,
                    args,
                    task,
                    run,
                    curves,
                    update_projection=controller,
                    autocast_dtype=torch.bfloat16,
                    optimizer_step_offset=sum((item['optimizer_steps'] for item in summary['training'])),
                    regularizer=ewc_controller if ewc else olora_controller if (olora or ella) else None,
                )
            finally:
                if controller is not None and hasattr(controller, 'close'):
                    controller.close()
            report.update({'stage': stage, 'loop_depth': args.loops, 'basis_source_depth': route_depth})
            if entry_report is not None:
                report['overlap_selection'] = entry_report
            if projected:
                report['basis_source_depths'] = source_depths
            if controller is not None:
                report['osft_diagnostics' if osft else 'projection_diagnostics'] = controller.diagnostics()
                if osft:
                    controller.materialize()
                del controller
            if adapters:
                report['gorp_diagnostics' if gorp else 'ella_diagnostics' if ella else 'lora_diagnostics' if lora else 'olora_diagnostics'] = olora_controller.diagnostics()
                olora_controller.consolidate()
                if gorp:
                    report['gorp_history_after_task'] = olora_controller.diagnostics()
            if ewc:
                report['ewc_fisher'] = ewc_controller.collect(tokenizer, records, args, task, autocast_dtype=torch.bfloat16)
            if osft or adapters or ewc or nscl:
                torch.cuda.synchronize()
                report.update(
                    status='complete',
                    stage_seconds=time.perf_counter() - started,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
            summary['training'].append(report)
            checkpoint = f'{stage:02d}_after_{task}'
            checkpoint_path = args.output_dir / 'checkpoints' / checkpoint
            checkpoint_path.mkdir(parents=True)
            with olora_controller.dense_export() if adapters else nullcontext():
                model.save_pretrained(checkpoint_path, safe_serialization=True, max_shard_size='2GB')
            tokenizer.save_pretrained(checkpoint_path)
            model_source = Path(args.model)
            if model_source.is_dir():
                for source_name in ('configuration_ouro.py', 'modeling_ouro.py'):
                    source = model_source / source_name
                    if source.is_file() and (not (checkpoint_path / source_name).is_file()):
                        shutil.copy2(source, checkpoint_path / source_name)
            stage_report = {
                'stage': stage,
                'task': task,
                'loop_depth': args.loops,
                'checkpoint': str(checkpoint_path),
            }
            if ewc:
                state_path = args.output_dir / 'ewc' / f'{checkpoint}.pt'
                ewc_controller.save(state_path)
                stage_report['ewc_state'] = str(state_path)
            if adapters:
                adapter_path = args.output_dir / 'adapters' / f'{checkpoint}.pt'
                adapter_path.parent.mkdir(exist_ok=True)
                torch.save(olora_controller.adapter_state(), adapter_path)
                stage_report['adapter_factors'] = str(adapter_path)
            if projected:
                basis_started = time.perf_counter()
                basis_device = next(model.parameters()).device
                track_basis_cost = gpm or nscl
                if track_basis_cost and basis_device.type == 'cuda':
                    torch.cuda.synchronize(basis_device)
                    torch.cuda.reset_peak_memory_stats(basis_device)
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(args.seed + stage)
                    collection_started = time.perf_counter()
                    (
                        activations,
                        sample_count,
                    ) = collect_history(model, tokenizer, records, args, task, route_depth)
                    if track_basis_cost and basis_device.type == 'cuda':
                        torch.cuda.synchronize(basis_device)
                    collection_seconds = time.perf_counter() - collection_started
                    sampled_vectors_by_depth = {key: value.shape[0] for (key, value) in activations.items()}
                    if gpm or nscl:
                        updates = bases.update(activations, device=basis_device)
                    elif adaptive:
                        updates = bases.update(activations, args.basis_max_rank, device=basis_device)
                    else:
                        updates = bases.update(
                            activations,
                            args.basis_max_rank,
                            args.basis_residual_tolerance,
                        )
                basis_path = args.output_dir / 'bases' / f'{checkpoint}.pt'
                bases.save(basis_path)
                stage_report.update({'basis_source_depth': route_depth, 'basis_source_depths': source_depths, 'basis': str(basis_path), 'statistics_samples': sample_count, 'basis_updates': updates, 'sampled_vectors_by_depth': sampled_vectors_by_depth, 'basis_storage_bytes': bases.storage_bytes()})
                if adaptive or nscl:
                    stage_report['basis_storage_breakdown'] = bases.storage_breakdown()
                if track_basis_cost:
                    if basis_device.type == 'cuda':
                        torch.cuda.synchronize(basis_device)
                    stage_report['basis_cost'] = {'collection_seconds': collection_seconds, 'total_seconds': time.perf_counter() - basis_started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(basis_device) if basis_device.type == 'cuda' else None, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(basis_device) if basis_device.type == 'cuda' else None}
                del activations
            stage_report['evaluation'] = 'pending'
            summary['stages'].append(stage_report)
            summary['current_training_stage']['status'] = 'complete'
            if overlap or args.method in {'gpm', 'nscl', 'osft', 'olora', 'ewc', 'lora', 'gorp', 'ella'}:
                from ouro_pipeline.recovery import save_task_boundary
                save_task_boundary(args, checkpoint)
            write_summary(summary, args.output_dir)
            from ouro_pipeline.recovery import checkpoint_path, enabled
            if enabled():
                checkpoint_path(args, task).unlink(missing_ok=True)
        summary['training_status'] = 'complete'
        write_summary(summary, args.output_dir)
    except Exception as error:
        from ouro_pipeline.recovery import TrainingPaused
        summary.update(
            training_status='paused' if isinstance(error, TrainingPaused) else 'failed',
            training_error=f'{type(error).__name__}: {error}',
        )
        write_summary(summary, args.output_dir)
        raise
    finally:
        if run is not None:
            run.finish()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
