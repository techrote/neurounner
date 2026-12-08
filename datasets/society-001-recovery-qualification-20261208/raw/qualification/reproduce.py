"""Operational fault qualification using copied native evidence; zero new inference."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(root):
    return {p.relative_to(root).as_posix(): {'sha256': sha(p.read_bytes()), 'bytes': p.stat().st_size}
            for p in sorted(root.rglob('*')) if p.is_file()}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, source, out = args.plan.resolve().parent, args.source_run.resolve(), args.out.resolve()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    if out == source or source in out.parents:
        raise ValueError('qualification outputs must be outside the original history')
    if sha((root / 'reproduce.py').read_bytes()) != plan['qualification_script_sha256']:
        raise ValueError('qualification script differs from predeclared bytes')
    identity = json.loads((root / 'source-identity.json').read_bytes())
    for name, info in identity['files'].items():
        if sha((root / 'source' / name).read_bytes()) != info['sha256']:
            raise ValueError('frozen source bytes changed: ' + name)
    original_before = files(source)
    if original_before != plan['original_run_files']:
        raise ValueError('original history differs from predeclared source hashes')
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / 'source'))
    from society.recovery import recover_run_checkpoint
    from society.runner import run_experiment, verify_run
    from society.world import World

    event_bytes = (source / plan['event_source_file']).read_bytes().splitlines(keepends=True)
    n = plan['complete_event_prefix_count']
    prefix = event_bytes[:n]
    next_event = event_bytes[n]
    if not all(line.endswith(b'\n') for line in prefix + [next_event]):
        raise ValueError('selected original event frames are not complete')
    prefix_records = [json.loads(line) for line in prefix]
    candidate = json.loads(next_event)
    if (prefix_records[-1]['record_sha256'] != plan['expected_last_record_sha256']
            or candidate['request_id'] != plan['unapplied_request_id']):
        raise ValueError('selected native prefix or next response identity changed')
    journal = []
    for line in (source / plan['journal_source_file']).read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):
            raise ValueError('selected original journal frame is incomplete')
        journal.append(line)
        record = json.loads(line)
        if record['kind'] == 'response_received' and record['request_id'] == plan['unapplied_request_id']:
            pending_generation = record['generation']
            break
    else:
        raise ValueError('original native response not present in selected journal shard')
    if not pending_generation.get('model_output_received'):
        raise ValueError('selected pending response is not recorded native output')
    if pending_generation != candidate['generation']:
        raise ValueError('next original event disagrees with exact journal generation')
    expected_state = prefix_records[-1]['state_after']
    with tempfile.TemporaryDirectory(prefix='society-fault-copy-') as temporary:
        fault = Path(temporary) / 'interrupted-copy'
        fault.mkdir()
        for filename in ('run.json', 'initial_state.json', 'initial_memory.json'):
            (fault / filename).write_bytes((source / filename).read_bytes())
        partial = next_event[:plan['incomplete_next_event_bytes']]
        if b'\n' in partial:
            raise ValueError('planned fault tail contains a framing newline')
        (fault / 'events-00001.jsonl').write_bytes(b''.join(prefix) + partial)
        (fault / 'requests-00001.jsonl').write_bytes(b''.join(journal))
        fault_before = files(fault)
        recovered = recover_run_checkpoint(fault, out / 'recovery/checkpoint.json')
        restored = World.from_checkpoint(recovered['checkpoint'])
        if restored.snapshot() != expected_state or restored.state_hash() != plan['expected_world_sha256']:
            raise AssertionError('recovery did not reproduce the original complete prefix state')
        report = recovered['report']
        if ([r['request_id'] for r in report['unapplied_responses']] != [plan['unapplied_request_id']]
                or len(report['incomplete_tails']) != 1 or report['unapplied_responses_reused']):
            raise AssertionError('pending response/torn event was not retained without application')
        if report['model_inference_executed'] or report['semantic_repair']:
            raise AssertionError('qualification unexpectedly invoked inference or repair')
        if files(fault) != fault_before:
            raise AssertionError('recovery modified its interrupted-copy input')
        # Archive the deliberately incomplete copied history losslessly. Keeping
        # it packaged avoids discovery as a second independent native run.
        archive = out / 'interrupted-copy.tar.gz'
        with archive.open('xb') as raw:
            with gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w') as stream:
                    for name in sorted(fault_before):
                        data = (fault / name).read_bytes()
                        info = tarfile.TarInfo(name)
                        info.size, info.mtime, info.mode = len(data), 0, 0o644
                        stream.addfile(info, io.BytesIO(data))
        with tarfile.open(archive, 'r:gz') as stream:
            readback = {member.name: {'sha256': sha(stream.extractfile(member).read()), 'bytes': member.size}
                        for member in stream.getmembers()}
        if readback != fault_before:
            raise AssertionError('lossless interrupted-copy archive readback mismatch')
        save(out / 'interrupted-copy-members.json', {
            'schema': 'society-fault-copy-custody-v1', 'files': fault_before,
            'archive_sha256': sha(archive.read_bytes()), 'archive_bytes': archive.stat().st_size,
            'source_run_id': plan['source_run_id'], 'new_model_inference': False,
            'classification': 'Deliberately torn copy of existing evidence; never an independent model run.',
        })
    save(out / 'original-prefix-state.json', expected_state)
    header = json.loads((source / 'run.json').read_bytes())
    continuation = run_experiment(
        out / 'continuation', run_id=plan['continuation_run_id'], scenario=header['scenario'],
        seed=plan['seed'], population=plan['population'], rounds=plan['continuation_environment_transitions'],
        configuration=header['configuration'], control_policy='wait',
        initial_checkpoint=recovered['checkpoint'], action_interface='direct_v1',
        phase='operational_qualification', plan_id=plan['plan_id'], plan_sha256=sha(plan_bytes),
        prompt_style='compact_v2', memory_projection='compact_v1', max_prompt_chars=14000,
        parent_run={'run_id': plan['source_run_id'], 'prefix_last_record_sha256': plan['expected_last_record_sha256'],
                    'checkpoint_sha256': recovered['checkpoint']['sha256'], 'authored_fault_injection': True},
    )
    verification = verify_run(out / 'continuation')
    events = [json.loads(line) for path in sorted((out / 'continuation').glob('events-*.jsonl'))
              for line in path.read_bytes().splitlines()]
    acted = [e for e in events if e['source_kind'] != 'environment']
    if len(acted) != 1 or acted[0]['actor_id'] != plan['unapplied_actor_id']:
        raise AssertionError('partial-round continuation repeated an already applied actor')
    if acted[0]['source_kind'] != 'scripted_control' or acted[0]['generation']['model_output_received']:
        raise AssertionError('continuation is not explicitly authored control behavior')
    if acted[0]['proposed_action'] != {'action': 'wait'}:
        raise AssertionError('continuation did not execute the predeclared authored control')
    original_after = files(source)
    if original_after != original_before:
        raise AssertionError('original native source history changed during qualification')
    save(out / 'result.json', {
        'schema': 'society-real-prefix-recovery-qualification-v1', 'plan_id': plan['plan_id'],
        'plan_sha256': sha(plan_bytes), 'source_run_id': plan['source_run_id'],
        'source_model_responses_copied_not_new': sum(bool(e['generation'].get('model_output_received')) for e in prefix_records) + 1,
        'complete_prefix_events': n, 'complete_prefix_accepted_actions': sum(e['validation']['accepted'] for e in prefix_records),
        'complete_prefix_rejected_actions': sum(not e['validation']['accepted'] for e in prefix_records),
        'prefix_world_state_matches_original': True, 'prefix_world_sha256': restored.state_hash(),
        'prefix_last_record_sha256': prefix_records[-1]['record_sha256'],
        'recovered_checkpoint_sha256': recovered['checkpoint']['sha256'],
        'unapplied_native_response_id': plan['unapplied_request_id'],
        'unapplied_raw_text_sha256': sha(pending_generation['raw_text'].encode()),
        'unapplied_response_reused': False, 'original_run_files_unchanged': True,
        'original_run_files_after': original_after, 'new_model_inference_calls': 0,
        'continuation_control_actions': len(acted), 'continuation_actor_ids': [e['actor_id'] for e in acted],
        'continuation_environment_transitions': sum(e['source_kind'] == 'environment' for e in events),
        'continuation_source_kind': continuation['metadata']['source_kind'],
        'continuation_status': continuation['status'], 'continuation_verification': verification,
        'interpretation': 'Operational persistence qualification on a deliberately damaged copy. It does not establish model-discovered disruption recovery or new autonomous behavior.',
    })
    print(json.dumps({'out': str(out), 'verified': True, 'original_source_unchanged': True,
                      'prefix_events': n, 'new_model_inference_calls': 0, 'continuation_control_actions': len(acted)}, sort_keys=True))


if __name__ == '__main__':
    main()
