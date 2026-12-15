"""Single parameter registry for every training and evaluation entry point."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]

def sample_limit(value):
    """Allow an explicit full training split without inheriting TRACE's cap."""
    return None if value == 'all' else int(value)
TASKS = ['FOMC', 'ScienceQA', 'NumGLUE-cm', 'NumGLUE-ds', 'C-STANCE', 'MeetingBank', 'Py150', '20Minuten']
CL15_TASKS = [
    'MNLI',
    'CB',
    'WiC',
    'COPA',
    'QQP',
    'BoolQA',
    'RTE',
    'IMDB',
    'yelp',
    'amazon',
    'SST-2',
    'dbpedia',
    'agnews',
    'MultiRC',
    'yahoo',
]
ALL_TASKS = TASKS + CL15_TASKS
TRACE_EPOCHS = {
    'FOMC': 3,
    'ScienceQA': 3,
    'NumGLUE-cm': 5,
    'NumGLUE-ds': 5,
    'C-STANCE': 5,
    'MeetingBank': 7,
    'Py150': 5,
    '20Minuten': 7,
}
ROUTE_DEPTHS = [0, 0, 1, 1, 2, 2, 3, 3]
MAX_NEW_TOKENS = {
    'FOMC': 8,
    'ScienceQA': 1024,
    'NumGLUE-cm': 32,
    'NumGLUE-ds': 32,
    'C-STANCE': 8,
    'MeetingBank': 1024,
    'Py150': 256,
    '20Minuten': 512,
}
PRIMARY_METRICS = {task: 'similarity' if task == 'Py150' else 'sari' if task == '20Minuten' else 'rouge-L' if task == 'MeetingBank' else 'accuracy' for task in TASKS}
MODEL = 'models/Ouro-1.4B'
DATA_ROOT = 'data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000'

def inference_options(parser):
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)

def generation_options(parser, *, inherit=False):
    parser.add_argument('--temperature', type=float, default=None if inherit else 0.0)
    parser.add_argument(
        '--max-new-tokens-by-task',
        nargs='+',
        metavar='TASK=TOKENS',
        help='Per-task generation caps; --max-new-tokens overrides these',
    )

def generation_limits(config):
    return {**MAX_NEW_TOKENS, **dict.fromkeys(CL15_TASKS, 32), **(config.get('max_new_tokens_by_task') or {})}

def primary_metrics(tasks):
    return {**PRIMARY_METRICS, **{task: 'accuracy' for task in tasks if task in CL15_TASKS}}

def task_epochs(args, task):
    overrides = getattr(args, 'epochs_by_task', None) or {}
    return overrides.get(task, args.epochs if args.epochs is not None else TRACE_EPOCHS.get(task, 1))

def training_config(args):
    config = {key: value for (key, value) in vars(args).items() if key not in {'command', 'dry_run', 'train_only', 'resume', 'benchmark', 'algorithm'}}
    config['output_dir'] = str(args.output_dir)
    config['primary_metrics'] = primary_metrics(args.tasks)
    for prefix, method in (('gorp_', 'gorp'), ('ella_', 'ella')):
        if args.method != method:
            for key in list(config):
                if key.startswith(prefix):
                    config.pop(key)
    if args.basis_strategy != 'joint_overlap':
        for key in ('overlap_pair_mode', 'overlap_coverage_floor', 'overlap_swap_fraction'):
            config.pop(key, None)
    if getattr(args, 'gpm_max_rank', None) is None:
        config.pop('gpm_max_rank', None)
    if args.method != 'gpm':
        config.pop('gpm_energy_threshold', None)
    else:
        for key in (
            'basis_max_rank',
            'basis_residual_tolerance',
            'basis_strategy',
            'history_rank',
            'basis_svd_method',
        ):
            config.pop(key, None)
    if args.method != 'nscl':
        config.pop('nscl_alpha', None)
        config.pop('nscl_protection_rank', None)
        config.pop('nscl_decay_mode', None)
    else:
        for key in (
            'basis_max_rank',
            'basis_residual_tolerance',
            'basis_strategy',
            'history_rank',
            'basis_svd_method',
        ):
            config.pop(key, None)
    if config.get('epochs_by_task') is None:
        config.pop('epochs_by_task', None)
    if args.method != 'ewc':
        config.pop('ewc_lambda', None)
        config.pop('ewc_fisher_samples', None)
    if args.basis_strategy == 'append':
        for key in ('basis_strategy', 'history_rank', 'basis_svd_method'):
            config.pop(key, None)
    if args.method == 'full':
        config.pop('basis_depth_mode', None)
    if args.method not in {'lora', 'gorp', 'ella'}:
        for key in ('lora_rank', 'lora_alpha', 'lora_dropout'):
            config.pop(key, None)
    if args.method in {'osft', 'olora', 'ewc', 'lora', 'gorp', 'ella', 'joint'}:
        for key in (
            'basis_depth_mode',
            'route_depths',
            'projection',
            'projection_scope',
            'stat_samples',
            'stat_vectors_per_call',
            'stat_vectors_per_layer',
            'basis_max_rank',
            'basis_residual_tolerance',
        ):
            config.pop(key, None)
        if args.method == 'osft':
            config['osft_retention_ratios'] = [i / len(args.tasks) for i in range(len(args.tasks))]
        elif args.method == 'olora':
            config['olora_target_modules'] = ['q_proj', 'v_proj']
        elif args.method in {'lora', 'gorp', 'ella'}:
            config['lora_target_modules'] = ['q_proj', 'v_proj']
    return config

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Unified Ouro continual-learning experiments (PBS + Python)')
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train', help='Train for fixed per-task epochs, then score on test')
    train.add_argument('--benchmark', choices=('trace', 'cl15'), help='Use the retained benchmark protocol')
    train.add_argument('--algorithm', choices=('joint', 'cdjsp-svd', 'local', 'overlap', 'full', 'lora', 'olora', 'ewc', 'osft', 'gpm', 'nscl', 'gorp', 'ella', 'mixed'),
                       help='Public algorithm name; cdjsp-svd uses exact cross-depth factor SVD')
    train.add_argument(
        '--method',
        choices=('full', 'projected', 'gpm', 'nscl', 'osft', 'olora', 'ewc', 'lora', 'gorp', 'ella', 'joint'),
        default='full',
    )
    train.add_argument(
        '--gpm-energy-threshold',
        type=float,
        default=0.95,
        help='GPM pooled activation energy threshold; no fixed protection-rank cap',
    )
    train.add_argument(
        '--gpm-max-rank',
        type=int,
        help='Optional append-only GPM rank cap per physical module; stop appending when full',
    )
    train.add_argument(
        '--nscl-alpha',
        type=float,
        default=10.0,
        help='Adam-NSCL approximate-null threshold multiplier of the smallest covariance singular value',
    )
    train.add_argument(
        '--nscl-protection-rank',
        type=int,
        help='Budget adaptation: fixed number of protected directions, not the allowed-update null rank',
    )
    train.add_argument(
        '--nscl-decay-mode',
        choices=('coupled', 'decoupled'),
        default='decoupled',
        help='Decoupled preserves the Ouro AdamW candidate; coupled reproduces released Adam L2 decay',
    )
    train.add_argument('--lora-rank', type=int, default=8)
    train.add_argument('--lora-alpha', type=float, default=32.0)
    train.add_argument('--lora-dropout', type=float, default=0.1)
    train.add_argument('--gorp-rank', type=int, default=8)
    train.add_argument('--gorp-projection-gap', type=int, default=20)
    train.add_argument('--gorp-scale', type=float, default=.25)
    train.add_argument('--gorp-energy-threshold', type=float, default=.9)
    train.add_argument('--ella-lambda', type=float, default=5e8,
                       help='Published LLaMA Order4 coefficient for the ELLA Hadamard alignment penalty')
    train.add_argument('--ewc-lambda', type=float, default=400.0)
    train.add_argument('--ewc-fisher-samples', type=int, default=64)
    train.add_argument('--olora-rank', type=int, default=8)
    train.add_argument('--olora-alpha', type=float, default=32.0)
    train.add_argument('--olora-dropout', type=float, default=0.1)
    train.add_argument('--olora-orthogonality-weight', type=float, default=0.5)
    train.add_argument('--olora-norm-weight', type=float, default=0.0)
    train.add_argument(
        '--osft-tolerance',
        type=float,
        default=0.0001,
        help='Maximum final relative SVD-factor orthogonality residual',
    )
    train.add_argument('--output-dir', type=Path, required=True)
    train.add_argument('--resume', action='store_true', help='Resume the same saved training configuration')
    train.add_argument('--model', default=MODEL)
    train.add_argument('--data-root')
    train.add_argument('--tasks', nargs='+', choices=ALL_TASKS)
    train.add_argument('--eval-tasks', nargs='+', choices=ALL_TASKS)
    train.add_argument('--loops', type=int, default=4)
    train.add_argument('--eval-loops', type=int)
    train.add_argument(
        '--train-limit',
        type=sample_limit,
        default=argparse.SUPPRESS,
        help="TRACE defaults to 5000; CL15 uses all records",
    )
    train.add_argument('--eval-limit', type=int)
    train.add_argument('--eval-split', choices=('eval', 'test'), default='test')
    train.add_argument(
        '--checkpoint-scope',
        choices=('final', 'all'),
        help='Defaults to all stages; mixed training has one final checkpoint',
    )
    train.add_argument('--learning-rate', type=float)
    train.add_argument('--weight-decay', type=float)
    train.add_argument('--micro-batch-size', type=int, default=8)
    train.add_argument('--gradient-accumulation', type=int, default=16)
    train.add_argument('--epochs', type=int, help="Uniform epoch override; TRACE uses 3/5/7, CL15 uses 2")
    train.add_argument(
        '--epochs-by-task',
        nargs='+',
        metavar='TASK=EPOCHS',
        help='Per-task positive integer overrides, taking precedence over --epochs',
    )
    train.add_argument('--max-length', type=int)
    train.add_argument('--max-new-tokens', type=int)
    train.add_argument('--truncate-long-prompts', action=argparse.BooleanOptionalAction, default=True)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--early-stopping', action=argparse.BooleanOptionalAction, default=False)
    train.add_argument('--early-stopping-steps', type=int, default=150)
    train.add_argument('--early-stopping-max-evals', type=int, default=6)
    train.add_argument('--early-stopping-samples', type=int, default=128)
    train.add_argument('--early-stopping-seed', type=int, default=42)
    train.add_argument('--early-stopping-patience', type=int, default=2)
    train.add_argument('--early-stopping-min-delta', type=float, default=0.001)
    train.add_argument('--projection-scope', choices=('all-linear', 'o-proj'), default='all-linear')
    train.add_argument(
        '--basis-depth-mode',
        choices=('all', 'task', 'first', 'last'),
        help='all: separate depth banks (default); first/last: fixed first/final loop only; task: legacy routed history. Explicit --route-depths without a mode selects task for compatibility',
    )
    train.add_argument(
        '--route-depths',
        type=int,
        nargs='+',
        help='One history sampling depth per task, only for basis-depth-mode=task',
    )
    train.add_argument('--stat-samples', type=int, default=64)
    train.add_argument('--stat-vectors-per-call', type=int, default=16)
    train.add_argument(
        '--stat-vectors-per-layer',
        type=int,
        default=1024,
        help='Maximum activation vectors per physical linear module per depth',
    )
    train.add_argument(
        '--basis-max-rank',
        type=int,
        default=128,
        help="append: cap per depth bank; joint strategies: cap per module's final joint basis",
    )
    train.add_argument('--basis-residual-tolerance', type=float, default=0.05)
    train.add_argument(
        '--basis-strategy',
        choices=('append', 'joint_greedy', 'joint_local', 'joint_svd', 'joint_overlap', 'random_orthogonal'),
        default='append',
        help='Joint/Local select historical directions; random_orthogonal replaces Joint directions with rank-matched random QR',
    )
    train.add_argument(
        '--history-rank',
        type=int,
        default=128,
        help='Per-depth historical spectrum rank for Joint/Local',
    )
    train.add_argument('--basis-svd-method', choices=('exact', 'randomized'), default='randomized',
                       help='Per-depth history compression. CDJSP-SVD always solves the joint factor exactly.')
    train.add_argument('--overlap-pair-mode', choices=('cross', 'same', 'all'), default='cross')
    train.add_argument('--overlap-coverage-floor', type=float, default=.95,
                       help='Minimum fraction of Joint coverage retained at EVERY old depth')
    train.add_argument('--overlap-swap-fraction', type=float, default=.25,
                       help='At most ceil(rank * fraction) column swaps per module at task entry')
    train.add_argument('--env-file', default='.env')
    train.add_argument('--wandb-project', default='ouro-continual-learning')
    train.add_argument('--wandb-entity')
    train.add_argument('--wandb-run-name')
    train.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'), default='disabled')
    train.add_argument('--train-only', action='store_true')
    inference_options(train)
    generation_options(train)
    evaluate = sub.add_parser('evaluate', help='Evaluate saved checkpoints; new split uses a separate output')
    evaluate.add_argument('--run-dir', type=Path, required=True)
    evaluate.add_argument('--output-dir', type=Path)
    evaluate.add_argument('--split', choices=('eval', 'test'))
    evaluate.add_argument('--checkpoint-scope', choices=('final', 'all'), default='all')
    evaluate.add_argument(
        '--model',
        help='Tokenizer/base model override; full checkpoint weights stay unchanged',
    )
    evaluate.add_argument('--data-root')
    evaluate.add_argument('--tasks', nargs='+', choices=ALL_TASKS)
    evaluate.add_argument('--eval-loops', type=int)
    evaluate.add_argument('--eval-limit', type=int)
    evaluate.add_argument('--max-length', type=int)
    evaluate.add_argument('--max-new-tokens', type=int)
    evaluate.add_argument('--seed', type=int)
    evaluate.add_argument('--truncate-long-prompts', action=argparse.BooleanOptionalAction, default=None)
    inference_options(evaluate)
    generation_options(evaluate, inherit=True)
    base = sub.add_parser('base', help='Evaluate an untouched model on all eight tasks')
    base.add_argument('--model', default=MODEL)
    base.add_argument('--data-root', default=DATA_ROOT)
    base.add_argument('--output-dir', type=Path, required=True)
    base.add_argument('--tasks', nargs='+', choices=ALL_TASKS, default=list(TASKS))
    base.add_argument('--split', choices=('eval', 'test'), default='test')
    base.add_argument('--limit', type=int)
    base.add_argument('--loop-depth', type=int, default=4)
    base.add_argument('--max-length', type=int, default=4096)
    base.add_argument('--max-new-tokens', type=int)
    base.add_argument('--seed', type=int, default=42)
    base.add_argument('--truncate-long-prompts', action=argparse.BooleanOptionalAction, default=True)
    inference_options(base)
    generation_options(base)
    prepare = sub.add_parser(
        'prepare-cl15',
        help='Convert released CL15 inputs without a study or smoke gate',
    )
    prepare.add_argument('--source', type=Path, default=Path('external/O-LoRA/CL_Benchmark'))
    prepare.add_argument('--output-dir', type=Path, default=Path('runs/cl15_data/data'))
    summarize = sub.add_parser('summarize', help='Summarize complete runs with provenance and sample SD')
    summarize.add_argument('--runs', type=Path, nargs='+', required=True)
    summarize.add_argument('--output-dir', type=Path, required=True)
    recompute = sub.add_parser('recompute', help='Rescore saved predictions without inference')
    recompute.add_argument('run_dirs', nargs='+', type=Path)
    validate = sub.add_parser('validate', help='Validate eight-task data or GPU/model execution')
    validate.add_argument('--kind', choices=('data', 'model', 'gpu'), default='data')
    validate.add_argument('--data-root', default=DATA_ROOT)
    validate.add_argument('--model', default=MODEL)
    validate.add_argument('--loops', type=int, nargs='+', default=[1, 2, 4])
    validate.add_argument('--prompt', default='The future of AI is')
    validate.add_argument('--atol', type=float, default=0.05)
    validate.add_argument('--rtol', type=float, default=0.05)
    setup = sub.add_parser('setup', help='Provision environments or fetch pinned inputs')
    setup.add_argument('action', choices=('cpu', 'gpu', 'assets', 'data'))
    worker = sub.add_parser('worker', help='Internal worker invoked by the unified entry point')
    worker.add_argument('--run-dir', type=Path, required=True)
    worker.add_argument('--checkpoint', required=True)
    worker.add_argument('--loop-depth', type=int, required=True)
    worker.add_argument('--tasks', nargs='+', choices=ALL_TASKS, required=True)
    inference_options(worker)
    report = sub.add_parser('report', help='Internal worker invoked by the unified entry point')
    report.add_argument('--run-dir', type=Path, required=True)
    report.add_argument('--checkpoint', required=True)
    for command in sub.choices.values():
        command.add_argument(
            '--dry-run',
            action='store_true',
            help='Print resolved settings; no execution or writes',
        )
    args = parser.parse_args(argv)
    if args.command == 'train':
        inferred = 'cl15' if args.tasks and set(args.tasks) <= set(CL15_TASKS) else 'trace'
        args.benchmark = args.benchmark or inferred
        cl15 = args.benchmark == 'cl15'
        args.tasks = args.tasks or list(CL15_TASKS if cl15 else TASKS)
        if not set(args.tasks) <= set(CL15_TASKS if cl15 else TASKS):
            parser.error('Tasks must belong to the selected benchmark')
        args.data_root = args.data_root or ('runs/cl15_data/data' if cl15 else DATA_ROOT)
        if not hasattr(args, 'train_limit'):
            args.train_limit = None if cl15 else 5000
        args.max_length = args.max_length if args.max_length is not None else (512 if cl15 else 4096)
        args.weight_decay = args.weight_decay if args.weight_decay is not None else (.01 if cl15 else 0.)
        if cl15 and args.epochs is None:
            args.epochs = 2
        if cl15 and args.max_new_tokens is None and not args.max_new_tokens_by_task:
            args.max_new_tokens = 16
        if args.algorithm:
            selectors = {'joint': 'joint_greedy', 'local': 'joint_local',
                         'overlap': 'joint_overlap', 'cdjsp-svd': 'joint_svd'}
            expected = 'projected' if args.algorithm in selectors else {'mixed': 'joint'}.get(args.algorithm, args.algorithm)
            if args.method not in {'full', expected}:
                parser.error('--algorithm conflicts with the backend --method')
            args.method = expected
            if args.algorithm in selectors:
                selector = selectors[args.algorithm]
                if args.basis_strategy not in {'append', selector}:
                    parser.error('--algorithm conflicts with --basis-strategy')
                args.basis_strategy = selector
    positive = [
        'loops',
        'eval_loops',
        'loop_depth',
        'train_limit',
        'eval_limit',
        'limit',
        'micro_batch_size',
        'gradient_accumulation',
        'epochs',
        'max_length',
        'max_new_tokens',
        'batch_size',
        'stat_samples',
        'stat_vectors_per_call',
        'stat_vectors_per_layer',
        'basis_max_rank',
        'early_stopping_steps',
        'early_stopping_max_evals',
        'early_stopping_samples',
        'early_stopping_patience',
        'olora_rank',
        'history_rank',
        'ewc_fisher_samples',
        'gpm_max_rank',
        'nscl_protection_rank',
    ]
    for name in positive:
        value = getattr(args, name, None)
        values = value if isinstance(value, list) else [value]
        if any((v is not None and v <= 0 for v in values)):
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if hasattr(args, 'gpu_memory_utilization') and (not 0 < args.gpu_memory_utilization <= 1):
        parser.error('--gpu-memory-utilization must be in (0,1]')
    if getattr(args, 'max_length', None) is not None and args.max_length < 2:
        parser.error('--max-length must be at least 2')
    if getattr(
        args,
        'temperature',
        None,
    ) is not None and (not math.isfinite(args.temperature) or args.temperature < 0):
        parser.error('--temperature must be finite and nonnegative')
    if getattr(args, 'max_new_tokens_by_task', None) is not None:
        caps = {}
        for item in args.max_new_tokens_by_task:
            try:
                (task, value) = item.split('=', 1)
                tokens = int(value)
            except ValueError:
                parser.error('--max-new-tokens-by-task requires TASK=positive_integer')
            if task not in ALL_TASKS or task in caps or tokens <= 0:
                parser.error(f'Invalid or duplicate generation cap: {item}')
            caps[task] = tokens
        args.max_new_tokens_by_task = {**MAX_NEW_TOKENS, **caps}
    if hasattr(args, 'tasks') and args.tasks is not None and (len(args.tasks) != len(set(args.tasks))):
        parser.error('Tasks must be distinct')
    if args.command == 'train':
        epoch_overrides = {}
        for item in args.epochs_by_task or []:
            try:
                (task, value) = item.split('=', 1)
                epochs = int(value)
            except ValueError:
                parser.error('--epochs-by-task requires TASK=positive_integer')
            if task not in args.tasks or task in epoch_overrides or epochs <= 0:
                parser.error(f'Invalid or duplicate task epoch override: {item}')
            epoch_overrides[task] = epochs
        args.epochs_by_task = {task: epoch_overrides.get(task, args.epochs if args.epochs is not None else TRACE_EPOCHS.get(task, 1)) for task in args.tasks} if args.epochs is None or epoch_overrides else None
        if args.gpm_max_rank is not None and args.method != 'gpm':
            parser.error('--gpm-max-rank requires --method gpm')
        if not math.isfinite(args.gpm_energy_threshold) or not 0 < args.gpm_energy_threshold < 1:
            parser.error('GPM energy threshold must be finite and in (0,1)')
        if not math.isfinite(args.nscl_alpha) or args.nscl_alpha < 1:
            parser.error('NSCL alpha must be finite and at least 1')
        if args.method != 'nscl' and (args.nscl_protection_rank is not None or args.nscl_alpha != 10.0 or args.nscl_decay_mode != 'decoupled'):
            parser.error('NSCL options require --method nscl')
        args.checkpoint_scope = args.checkpoint_scope or ('final' if args.method == 'joint' else 'all')
        if args.method == 'joint' and (args.early_stopping or args.checkpoint_scope != 'final'):
            parser.error('Joint upper bound requires fixed training exposure and final-only evaluation')
        if args.lora_rank <= 0 or not math.isfinite(args.lora_alpha) or args.lora_alpha <= 0 or (not 0 <= args.lora_dropout < 1):
            parser.error('Invalid sequential LoRA rank, alpha or dropout')
        if (args.gorp_rank <= 0 or args.gorp_projection_gap <= 0 or not math.isfinite(args.gorp_scale)
                or args.gorp_scale <= 0 or not math.isfinite(args.gorp_energy_threshold)
                or not 0 < args.gorp_energy_threshold < 1):
            parser.error('Invalid GORP rank, gap, scale or energy threshold')
        if not math.isfinite(args.ella_lambda) or args.ella_lambda < 0:
            parser.error('ELLA coefficient must be finite and nonnegative')
        if args.method in {'gorp', 'ella'} and args.early_stopping:
            parser.error('GORP/ELLA experiments require the fixed-epoch protocol')
        if not math.isfinite(args.ewc_lambda) or args.ewc_lambda < 0:
            parser.error('EWC lambda must be finite and nonnegative')
        args.eval_tasks = args.eval_tasks or list(args.tasks)
        args.eval_loops = args.eval_loops or args.loops
        args.learning_rate = args.learning_rate if args.learning_rate is not None else 1e-05
        args.basis_depth_mode = args.basis_depth_mode or ('task' if args.route_depths is not None else 'all')
        if (not math.isfinite(args.overlap_coverage_floor) or not 0 < args.overlap_coverage_floor <= 1
                or not math.isfinite(args.overlap_swap_fraction) or not 0 <= args.overlap_swap_fraction <= 1):
            parser.error('Overlap coverage floor must be in (0,1] and swap fraction in [0,1]')
        if args.basis_strategy == 'joint_overlap':
            if args.method != 'projected' or args.basis_depth_mode != 'all' or args.loops < 2:
                parser.error('Overlap selection requires projected, all depths, and at least two loops')
        elif (args.overlap_pair_mode != 'cross' or args.overlap_coverage_floor != .95
              or args.overlap_swap_fraction != .25):
            parser.error('Overlap options require --algorithm overlap or --basis-strategy joint_overlap')
        if args.method == 'gpm' and (args.basis_depth_mode != 'all' or args.route_depths is not None or args.basis_strategy != 'append'):
            parser.error('GPM requires pooled all-depth activations, append memory, and no additional update projection')
        if args.method == 'nscl' and (args.basis_depth_mode != 'all' or args.route_depths is not None or args.basis_strategy != 'append'):
            parser.error('NSCL requires pooled all-depth activations and its own optimizer update rule')
        if args.basis_strategy != 'append':
            if args.method != 'projected' or args.basis_depth_mode == 'task' or args.route_depths is not None:
                parser.error('Joint basis strategies require projected with all, first, or last depths and no task routes')
        if (args.basis_depth_mode == 'task' or args.method == 'full') and args.route_depths is None:
            args.route_depths = [ROUTE_DEPTHS[TASKS.index(t)] if t in TASKS else 0 for t in args.tasks]
        args.eval_seen_only = True
        if len(set(args.tasks)) != len(args.tasks) or not set(args.eval_tasks) <= set(args.tasks):
            parser.error('Tasks must be distinct; eval tasks must be a subset of training tasks')
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or (not math.isfinite(args.weight_decay)) or (args.weight_decay < 0):
            parser.error('Learning rate must be finite and positive; weight decay finite and nonnegative')
        if not math.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
            parser.error('Early stopping min delta must be finite and nonnegative')
        if not math.isfinite(args.osft_tolerance) or not 0 < args.osft_tolerance < 1:
            parser.error('OSFT tolerance must be finite and in (0,1)')
        if not math.isfinite(args.olora_alpha) or args.olora_alpha <= 0:
            parser.error('O-LoRA alpha must be finite and positive')
        if not math.isfinite(args.olora_dropout) or not 0 <= args.olora_dropout < 1:
            parser.error('O-LoRA dropout must be in [0,1)')
        if any((not math.isfinite(v) or v < 0 for v in (args.olora_orthogonality_weight, args.olora_norm_weight))):
            parser.error('O-LoRA regularization weights must be finite and nonnegative')
        if not 0 <= args.basis_residual_tolerance <= 1:
            parser.error('Invalid basis residual tolerance')
        if args.route_depths is not None and len(args.route_depths) != len(args.tasks):
            parser.error('Provide one route depth per task')
        if args.method == 'projected':
            if args.basis_depth_mode != 'task' and args.route_depths is not None:
                parser.error('--route-depths requires --basis-depth-mode task')
            if args.route_depths is not None and any((d < 0 or d >= args.loops for d in args.route_depths)):
                parser.error('Every route depth must satisfy 0 <= depth < K')
    return args
