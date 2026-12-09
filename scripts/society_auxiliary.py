#!/usr/bin/env python3
"""Execute and durably archive declared capacity and recall diagnostics.

These are separate from autonomous society outcomes. No new model is admitted,
no training occurs, and no diagnostic calls advance an authoritative world.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.archive import archive_runs, audit_archive
from society.records import (file_digest, read_json, source_identity,
                             write_hash_inventory, write_json)

PLANS = [ROOT / 'experiments/society-001/resident-scheduling-plan.json',
         ROOT / 'experiments/society-001/recall-plan-v1.json']


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    declaration = {
        'schema': 'society-auxiliary-execution-v1', 'kind': args.kind,
        'model_id': args.model, 'source': source_identity(ROOT),
        'plan_files': {p.name: file_digest(p) for p in PLANS},
        'recall_operational_settings': {'threads': 4, 'context': 2048,
            'slots': 1, 'cache_prompt': False, 'batch_size': 128, 'ubatch_size': 128},
        'world_effect': None, 'training': False, 'paid_inference': False,
        'classification': 'task-directed recall or capacity diagnostic; not society success',
    }
    write_json(out / 'execution-declaration.json', declaration, exclusive=True)
    for source in sorted((ROOT / 'society').glob('*.py')):
        destination = out / 'source/society' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    if args.kind == 'scheduling':
        if args.model != 'lfm':
            raise ValueError('frozen scheduling plan declares only LFM')
        subprocess.run([sys.executable, str(ROOT / 'scripts/society_inference_benchmark.py'),
                        'run', str(PLANS[0]), '--out', str(out / 'study'),
                        '--cache-dir', args.cache_dir], check=True)
    elif args.kind == 'context':
        subprocess.run([sys.executable, str(ROOT / 'scripts/society_context_probe.py'),
                        '--native', '--model-id', args.model, '--out', str(out / 'study'),
                        '--cache-dir', args.cache_dir], check=True)
    else:
        from society.inference import ResidentLlamaAdapter
        from society.probes import execute_recall_plan, verify_probe_run
        plan = read_json(PLANS[1])
        with ResidentLlamaAdapter(args.model, cache_dir=args.cache_dir,
                log_dir=out / 'runtime-logs', threads=4, context=2048, slots=1,
                cache_prompt=False, json_schema=plan['runtime']['json_schema'],
                batch_size=128, ubatch_size=128) as adapter:
            execute_recall_plan(plan, adapter, out / 'study', model_id=args.model)
        write_json(out / 'verification.json', verify_probe_run(out / 'study'))


def archive(args):
    out, dataset = Path(args.out), Path(args.dataset)
    result = archive_runs([], dataset, extra_raw=[out], plan_files=PLANS)
    manifest = read_json(dataset / 'manifest.json')
    received = attempted = 0
    verifications = []
    for path in out.rglob('raw.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if 'inference' in row:
                attempted += 1
                received += bool(row['inference'].get('model_output_received'))
    for path in out.rglob('records-*.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('schema') == 'society-recall-record-v1':
                attempted += 1
                received += bool(row['generation'].get('model_output_received'))
    if args.kind == 'recall' and (out / 'study/summary.json').exists():
        from society.probes import verify_probe_run
        try:
            verifications.append(verify_probe_run(out / 'study'))
        except Exception as exc:
            verifications.append({'verified': False, 'error': f'{type(exc).__name__}: {exc}'})
    manifest.update({'auxiliary_kind': args.kind, 'model_id': args.model,
                     'model_responses': received, 'auxiliary_attempts': attempted,
                     'society_model_responses': 0, 'autonomous_world_actions': 0,
                     'verification': verifications})
    write_json(dataset / 'manifest.json', manifest)
    write_json(dataset / 'provenance/archival-source.json', source_identity(ROOT))
    with (dataset / 'README.md').open('a', encoding='utf-8') as handle:
        handle.write(f'\n## Auxiliary diagnostic\n\nKind: `{args.kind}`; model: `{args.model}`. '
                     f'{received} actual native responses from {attempted} recorded diagnostic attempts. '
                     'These are not society turns. Context probes use native tokenization with zero '
                     'completion requests; their histories are explicitly authored wait controls. '
                     'Recall measures use of supplied historical records, not autonomous memory learning. '
                     'Resident scheduling compares real process/slot arrangements on fixed views.\n')
    write_hash_inventory(dataset)
    print(json.dumps({'promotion': result, 'auxiliary_responses': received,
                      'audit': audit_archive(dataset)}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'archive'))
    parser.add_argument('--kind', choices=('scheduling', 'recall', 'context'), required=True)
    parser.add_argument('--model', choices=('lfm', 'sprocket'), required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--dataset')
    parser.add_argument('--cache-dir', default=str(ROOT / '.cache/neurounner'))
    args = parser.parse_args()
    if args.command == 'archive' and not args.dataset:
        parser.error('--dataset is required for archive')
    (run if args.command == 'run' else archive)(args)


if __name__ == '__main__':
    main()
