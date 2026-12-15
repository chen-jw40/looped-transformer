"""Prepare the published SuperNI splits and run a single Dory or Huginn method."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.parameters import REPO_ROOT


TASKS = (
    'task1572_samsum_summary', 'task363_sst2_polarity_classification',
    'task1290_xsum_summarization', 'task181_outcome_extraction', 'task002_quoref_answer_generation',
    'task1510_evalution_relation_extraction', 'task639_multi_woz_user_utterance_generation',
    'task1729_personachat_generate_next', 'task073_commonsenseqa_answer_generation',
    'task1590_diplomacy_text_generation', 'task748_glucose_reverse_cause_event_detection',
    'task511_reddit_tifu_long_text_summarization', 'task591_sciq_answer_generation',
    'task1687_sentiment140_classification', 'task875_emotion_classification',
)
COMMON = ('seqft', 'joint', 'cdjsp-svd', 'first', 'last', 'local', 'random', 'gpm', 'nscl', 'lora')
METHODS = {'dory': (*COMMON, 'mtl'), 'huginn': (*COMMON, 'ewc', 'osft', 'olora', 'gorp', 'ella')}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def tokenizer_hashes(model):
    files = [model / 'tokenizer.json', model / 'tokenizer_config.json', *sorted(model.glob('*chat_template*.jinja'))]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def records(raw):
    definition = '\n'.join(raw['Definition']).strip()
    rows = []
    for i, item in enumerate(raw['Instances']):
        refs = item['output']
        refs = refs if isinstance(refs, list) else [refs]
        if not refs or not all(isinstance(reference, str) for reference in refs):
            raise ValueError(f'Invalid references at row {i}')
        rows.append(dict(id=item.get('id', str(i)), definition=definition, input=item['input'],
                         prompt=definition + '\n\nInput: ' + item['input'] + '\nOutput:',
                         answer=refs[0], references=refs))
    return rows


def tokenize(rows, tokenizer, family):
    marker = '\nOutput:'
    prompts = [row['prompt'] for row in rows]
    if family == 'dory':
        def wrap(content):
            return tokenizer.apply_chat_template([dict(role='user', content=content)],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        suffix = wrap('DORY_TEMPLATE_CONTENT_87421').split('DORY_TEMPLATE_CONTENT_87421')[1]
        tail = len(tokenizer.encode(marker + suffix, add_special_tokens=False)) + 2
        prompts = [wrap(prompt) for prompt in prompts]
    else:
        marker_ids = tokenizer.encode(marker, add_special_tokens=False)
        prompts = [prompt.removesuffix(marker) for prompt in prompts]
    sources = tokenizer(prompts, add_special_tokens=False)['input_ids']
    targets = tokenizer([r['answer'] for r in rows], add_special_tokens=False)['input_ids']
    result = []
    for row, ids, target in zip(rows, sources, targets, strict=True):
        if family == 'huginn':
            ids = [tokenizer.bos_token_id] + ids[:1024-len(marker_ids)] + marker_ids
        elif len(ids) > 1024:
            ids = ids[:1024-tail] + ids[-tail:]
        result.append(dict(id=row['id'], prompt=ids, answer=target[:50]))
    return result


def prepare(args):
    family = args.family
    if family == 'dory':
        from ouro_pipeline.dory_superni import load_tokenizer
    else:
        from ouro_pipeline.huginn import load_tokenizer
    tokenizer = load_tokenizer(args.model)
    tasks = TASKS[:5] if family == 'dory' else TASKS
    dest = args.output_dir.resolve()
    if dest.exists() or dest.is_relative_to(REPO_ROOT / 'result'):
        raise ValueError('Choose a new prepared-data directory outside result/')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        work = Path(staging) / 'prepared'
        tokens, counts, manifest = {}, {}, []
        for task in tasks:
            tokens[task], counts[task] = {}, {}
            for split in ('train', 'dev', 'test'):
                rel = Path(task) / f'{split}.json'
                raw = (args.source / rel).read_bytes()
                rows = records(json.loads(raw))
                write(work / 'data' / rel, rows)
                manifest.append(dict(task=task, split=split, path=str(Path('data') / rel),
                    samples=len(rows), source_sha256=hashlib.sha256(raw).hexdigest()))
                counts[task][split] = len(rows)
                if split != 'dev':
                    tokens[task][split] = tokenize(rows, tokenizer, family)
        write(work / 'tokens.json', tokens)
        write(work / 'data_manifest.json', manifest)
        write(work / 'settings.json', dict(family=family, tasks=tasks, counts=counts,
                                          tokenizer_sha256=tokenizer_hashes(args.model)))
        work.rename(dest)


def train(args):
    root = args.inputs.resolve()
    settings = json.loads((root / 'settings.json').read_text())
    family, tasks = settings['family'], settings['tasks']
    if tokenizer_hashes(args.model) != settings['tokenizer_sha256']:
        raise ValueError('Use the same tokenizer for data preparation and training')
    if args.method not in METHODS[family]:
        raise ValueError(f'Available {family} methods: {", ".join(METHODS[family])}')
    if min(args.history_rank, args.protection_rank) <= 0:
        raise ValueError('History rank and protection rank must be positive')
    dory = family == 'dory'
    loops = 4 if dory else 8
    method = args.method
    backend = {'seqft': 'full', 'mtl': 'joint'}.get(method, method)
    if method in ('first', 'last', 'local', 'random', 'joint', 'cdjsp-svd'):
        backend = 'projected'
    config = dict(model=str(args.model.resolve()), model_family=family, variant=method, method=backend,
        seed=args.seed, benchmark=f'SuperNI{len(tasks)}', output_dir=str(args.output_dir.resolve()),
        data_root=str(root / 'data'), data_manifest=str(root / 'data_manifest.json'), tokens=str(root / 'tokens.json'),
        tasks=tasks, eval_tasks=tasks, counts=settings['counts'], tokenizer_sha256=settings['tokenizer_sha256'],
        loops=loops, backprop_depth=loops, eval_loops=loops,
        epochs=5, learning_rate=1e-5, weight_decay=.01, micro_batch_size=2 if dory else 4,
        gradient_accumulation=64 if dory else 32, max_source_length=1024, max_target_length=50, max_new_tokens=50,
        eval_batch_size=4 if dory else 16, eval_split='test', checkpoint_scope='final' if method == 'mtl' else 'all',
        history_rank=args.history_rank, protection_rank=args.protection_rank, basis_residual_tolerance=.05, stat_samples=64,
        stat_vectors_per_layer=1024, stat_vectors_per_call=16, gpm_energy_threshold=.95,
        nscl_alpha=10., nscl_decay_mode='decoupled', osft_tolerance=1e-4, ewc_lambda=400., ewc_fisher_samples=64,
        lora_rank=8, lora_alpha=32., lora_dropout=.1, olora_orthogonality_weight=.5, olora_norm_weight=0.,
        ella_lambda=5e8, gorp_rank=8, gorp_projection_gap=20, gorp_scale=.25, gorp_energy_threshold=.9)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    if dory and method == 'mtl':
        from ouro_pipeline.dory_mtl import run
    elif dory:
        from ouro_pipeline.dory_superni import run
    elif method in ('seqft', 'first', 'last', 'joint', 'cdjsp-svd'):
        from ouro_pipeline.huginn_superni import run
    else:
        from ouro_pipeline.huginn_baselines import run
    from ouro_pipeline.huginn_superni import Paused
    try:
        run(config)
    except Paused as error:
        print(error)
        raise SystemExit(75)
    from ouro_pipeline.checkpoint_retention import after_evaluation
    after_evaluation(config['output_dir'], REPO_ROOT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--family', required=True, choices=METHODS)
    prep.add_argument('--source', required=True, type=Path, help='SAPT CL_Benchmark/SuperNI directory')
    runner = sub.add_parser('train')
    runner.add_argument('--inputs', required=True, type=Path)
    runner.add_argument('--method', required=True, choices=sorted(set().union(*METHODS.values())))
    runner.add_argument('--seed', type=int, default=42)
    runner.add_argument('--history-rank', type=int, default=128)
    runner.add_argument('--protection-rank', type=int, default=128)
    runner.add_argument('--dry-run', action='store_true')
    for command in (prep, runner):
        command.add_argument('--model', type=Path, required=True)
        command.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        train(args)
