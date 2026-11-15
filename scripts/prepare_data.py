"""Convert released CL15 data while preserving templates, counts and provenance."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
from scripts.parameters import CL15_TASKS, REPO_ROOT

DATASETS = {
    'MNLI': 'NLI/MNLI',
    'CB': 'NLI/CB',
    'WiC': 'WiC/WiC',
    'COPA': 'COPA/COPA',
    'QQP': 'QQP/QQP',
    'BoolQA': 'BoolQA/BoolQA',
    'RTE': 'NLI/RTE',
    'IMDB': 'SC/IMDB',
    'yelp': 'SC/yelp',
    'amazon': 'SC/amazon',
    'SST-2': 'SC/SST-2',
    'dbpedia': 'TC/dbpedia',
    'agnews': 'TC/agnews',
    'MultiRC': 'MultiRC/MultiRC',
    'yahoo': 'TC/yahoo',
}

def save(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def convert_records(records, labels, category, dataset, instruction):
    """Match the released instruction templates, including task/dataset prefixes."""
    prefix = f'Task:{category}\nDataset:{dataset}\n'
    if category != 'COPA':
        prefix += instruction + 'Option: ' + ', '.join(labels) + ' \n'
    converted = []
    for record in records:
        if not isinstance(
            record,
            dict,
        ) or not isinstance(record.get('sentence'), str) or record.get('label') not in labels:
            raise ValueError(f'Invalid released {dataset} record')
        converted.append({'prompt': prefix + record['sentence'] + '\nAnswer:', 'answer': record['label']})
    return converted

def prepare_data(output, source):
    (output, source) = (Path(output).resolve(), Path(source).resolve())
    if not output.is_relative_to((REPO_ROOT / 'runs').resolve()):
        raise ValueError('Prepared CL15 data must use a new runs/ directory')
    if output.exists():
        raise FileExistsError(output)
    instruction_path = source.parent / 'configs/instruction_config.json'
    instructions = json.loads(instruction_path.read_text())
    manifest = {
        'benchmark': 'Extended CL 15-task benchmark, O-LoRA released preprocessing',
        'task_order': CL15_TASKS,
        'order': 'OSFT / O-LoRA Order 4',
        'instruction_source': {'path': str(instruction_path), 'sha256': digest(instruction_path)},
        'validation_policy': 'Released dev and test are identical; validation is not used for selection',
        'unlabeled_policy': "Exclude MNLI dev/test label '-' records from scoring; preserve raw files and indices",
        'sources': [],
        'prepared': [],
        'tasks': {},
        'created_at_jst': datetime.now(timezone(timedelta(hours=9))).isoformat(),
    }
    output.mkdir(parents=True)
    for task in CL15_TASKS:
        (category, dataset) = DATASETS[task].split('/')
        directory = source / DATASETS[task]
        labels_path = directory / 'labels.json'
        labels = json.loads(labels_path.read_text())
        if not labels or len(labels) != len(set(labels)) or any((not isinstance(x, str) for x in labels)):
            raise ValueError(f'Invalid labels: {labels_path}')
        manifest['sources'].append({'path': str(labels_path), 'sha256': digest(labels_path)})
        instruction = '' if category == 'COPA' else instructions[category][0]['instruction']
        (output / task).mkdir()
        counts = {}
        for (source_split, target_split) in [('train', 'train'), ('dev', 'eval'), ('test', 'test')]:
            path = directory / f'{source_split}.json'
            records = json.loads(path.read_text())
            if not isinstance(records, list) or not records:
                raise ValueError(f'Expected nonempty record list: {path}')
            excluded = [i for (i, row) in enumerate(records) if task == 'MNLI' and source_split != 'train' and (row.get('label') == '-')]
            excluded_set = set(excluded)
            converted = convert_records(
                [row for (i, row) in enumerate(records) if i not in excluded_set],
                labels,
                category,
                dataset,
                instruction,
            )
            target = output / task / f'{target_split}.json'
            save(target, converted)
            counts[target_split] = len(converted)
            manifest['sources'].append({'path': str(path), 'sha256': digest(path), 'task': task, 'split': source_split, 'samples': len(records)})
            manifest['prepared'].append({'path': str(target), 'sha256': digest(target), 'task': task, 'split': target_split, 'samples': len(converted), 'source_path': str(path), 'excluded_unlabeled_indices': excluded})
        manifest['tasks'][task] = {'labels': labels, 'counts': counts, 'dev_test_identical': digest(directory / 'dev.json') == digest(directory / 'test.json')}
    save(output.parent / 'data_manifest.json', manifest)
    return manifest
