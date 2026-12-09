"""Recover authoritative state from an interrupted, append-only society run.

Only complete newline-framed events are applied. Raw responses without a verified
committed event stay evidence; recovery never generates, repairs or reuses them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .parsing import parse_action
from .records import digest, verify_chain, verify_journal_chain, write_json
from .runner import generation_error_text, verify_affordance_record, verify_resident_record
from .custody import verify_prompt_record, verify_native_record
from .world import World


class RecoveryError(ValueError):
    """A source prefix is corrupt, inconsistent, or not independently replayable."""


def _pairs(items: list[tuple[str, Any]]) -> dict:
    output = {}
    for key, value in items:
        if key in output:
            raise RecoveryError(f"duplicate JSON field: {key}")
        output[key] = value
    return output


def _constant(value: str) -> None:
    raise RecoveryError(f"non-finite JSON value: {value}")


def _decode(data: bytes, label: str) -> dict:
    try:
        value = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RecoveryError(f"malformed complete JSON record: {label}") from exc
    if not isinstance(value, dict):
        raise RecoveryError(f"record is not a JSON object: {label}")
    return value


def _read(path: Path, root: Path, sources: dict[str, dict]) -> bytes:
    if path.is_symlink():
        raise RecoveryError(f"refusing source symlink: {path.name}")
    data = path.read_bytes()
    relative = path.relative_to(root).as_posix()
    sources[relative] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    return data


def _stream_paths(root: Path, prefix: str) -> list[Path]:
    pattern = re.compile(rf'{re.escape(prefix)}-(\d{{5,}})\.jsonl\Z')
    matches = [(int(match.group(1)), path) for path in root.glob(f'{prefix}-*.jsonl')
               if (match := pattern.fullmatch(path.name))]
    matches.sort()
    legacy = root / f'{prefix}.jsonl'
    if legacy.exists():
        if matches:
            raise RecoveryError(f"ambiguous legacy and sharded {prefix} streams")
        return [legacy]
    if matches and [index for index, _ in matches] != list(range(1, len(matches) + 1)):
        raise RecoveryError(f"non-contiguous {prefix} shard sequence")
    return [path for _, path in matches]


def _prefix(root: Path, prefix: str, sources: dict[str, dict]) -> tuple[list[dict], list[dict], list[str]]:
    paths = _stream_paths(root, prefix)
    records, tails = [], []
    for path_index, path in enumerate(paths):
        data = _read(path, root, sources)
        offset = 0
        pieces = data.split(b'\n')
        for line_index, piece in enumerate(pieces):
            if line_index == len(pieces) - 1 and not piece:
                break
            line_number = line_index + 1
            line = piece + b'\n' if line_index < len(pieces) - 1 else piece
            if not line.endswith(b'\n'):
                if path_index != len(paths) - 1:
                    raise RecoveryError(f"incomplete non-final {prefix} shard: {path.name}")
                tails.append({'stream': prefix, 'path': path.name, 'line': line_number,
                              'byte_offset': offset, 'bytes': len(line),
                              'sha256': hashlib.sha256(line).hexdigest(),
                              'reason': 'unterminated_final_record', 'applied': False})
                break
            if not line.strip():
                raise RecoveryError(f"empty complete frame: {path.name}:{line_number}")
            record = _decode(line, f'{path.name}:{line_number}')
            records.append({'value': record, 'location': {'path': path.name, 'line': line_number,
                                                        'byte_offset': offset, 'bytes': len(line),
                                                        'sha256': hashlib.sha256(line).hexdigest()}})
            offset += len(line)
    return records, tails, [path.name for path in paths]


def _base_world(metadata: dict) -> World:
    try:
        if metadata.get('initial_checkpoint') is not None:
            world = World.from_checkpoint(metadata['initial_checkpoint'])
            if (digest(world.config) != digest(metadata['scenario']) or world.seed != metadata['seed']
                    or world.population != metadata['population']):
                raise RecoveryError('initial checkpoint differs from declared scenario/seed/population')
        else:
            world = World.from_scenario(metadata['scenario'], metadata['seed'], metadata['population'])
        if metadata.get('scenario_id', world.scenario_id) != world.scenario_id:
            raise RecoveryError('declared scenario identity does not match world')
        return world
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, RecoveryError):
            raise
        raise RecoveryError('cannot reconstruct the declared initial world') from exc


def _journal_report(journal: list[dict], applied: dict[str, dict], *, chained: bool = False) -> dict:
    started, responses = {}, {}
    for entry in journal:
        record, location = entry['value'], entry['location']
        request_id = record.get('request_id')
        if not isinstance(request_id, str) or not request_id:
            raise RecoveryError('journal request lacks an explicit request_id')
        kind = record.get('kind')
        if kind == 'request_started':
            target = started
            if not isinstance(record.get('request'), dict):
                raise RecoveryError('request journal lacks an exact request object')
        elif kind == 'response_received':
            target = responses
            if not isinstance(record.get('generation'), dict):
                raise RecoveryError('response journal lacks an exact generation object')
        else:
            raise RecoveryError(f'unknown journal record kind: {kind!r}')
        if request_id in target:
            raise RecoveryError(f'duplicate {kind} journal identity: {request_id}')
        target[request_id] = {'record': record, 'location': location}
    for request_id, event in applied.items():
        for mapping, field in ((started, 'request'), (responses, 'generation')):
            if request_id not in mapping:
                if chained:
                    raise RecoveryError(f'new applied event lacks its {field} journal: {request_id}')
                continue
            record = mapping[request_id]['record']
            if record[field] != event[field]:
                raise RecoveryError(f'applied event disagrees with its {field} journal: {request_id}')
            if (record.get('actor_id') != event.get('actor_id') or record.get('round') != event.get('tick')
                    or record.get('source_kind') != event.get('source_kind')):
                raise RecoveryError(f'applied event journal identity mismatch: {request_id}')
            ref = 'request_record_sha256' if field == 'request' else 'response_record_sha256'
            if chained and event.get(ref) != record.get('record_sha256'):
                raise RecoveryError(f'applied event journal hash binding mismatch: {request_id}')
    for request_id in started.keys() & responses.keys():
        request, response = started[request_id]['record'], responses[request_id]['record']
        if any(request.get(key) != response.get(key) for key in ('actor_id', 'round', 'source_kind')):
            raise RecoveryError(f'request/response journal identity mismatch: {request_id}')

    def reference(request_id: str, entry: dict, field: str) -> dict:
        record = entry['record']
        return {'request_id': request_id, 'actor_id': record.get('actor_id'), 'round': record.get('round'),
                'source_kind': record.get('source_kind'), 'source': entry['location'],
                f'{field}_sha256': digest(record[field])}

    return {
        'complete_request_records': len(started), 'complete_response_records': len(responses),
        'unapplied_responses': [reference(q, entry, 'generation') for q, entry in responses.items() if q not in applied],
        'pending_requests': [reference(q, entry, 'request') for q, entry in started.items() if q not in responses and q not in applied],
        'orphan_responses': [reference(q, entry, 'generation') for q, entry in responses.items() if q not in started],
        'applied_events_missing_request_journal': sorted(q for q in applied if q not in started),
        'applied_events_missing_response_journal': sorted(q for q in applied if q not in responses),
        'unapplied_response_policy': 'Preserved in the original journal; never replayed or converted into an action by recovery.',
    }


def recover_run_checkpoint(run_dir: str | Path, out_checkpoint: str | Path | None = None) -> dict:
    """Verify a complete event prefix and optionally write a new recovery fork.

    An unterminated final record in either stream is reported by exact byte hash
    and remains unapplied. A malformed newline-terminated frame, gap, changed
    hash or transition mismatch refuses recovery. Existing final-state/status/
    checkpoint derivatives are deliberately not authority for this operation.
    """
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'run directory does not exist: {root}')
    output = Path(out_checkpoint).resolve() if out_checkpoint is not None else None
    report_path = output.with_suffix(output.suffix + '.recovery.json') if output is not None else None
    if output is not None:
        if output == root or root in output.parents:
            raise RecoveryError('recovery output must be outside the original run directory')
        if output.exists() or report_path.exists():
            raise FileExistsError('refusing to overwrite an existing recovery checkpoint or report')
    sources: dict[str, dict] = {}
    metadata = _decode(_read(root / 'run.json', root, sources), 'run.json')
    if metadata.get('schema') != 'society-run-v1' or not isinstance(metadata.get('run_id'), str):
        raise RecoveryError('unsupported or missing run identity')
    envelopes, event_tails, event_paths = _prefix(root, 'events', sources)
    journal, journal_tails, journal_paths = _prefix(root, 'requests', sources)
    records = [entry['value'] for entry in envelopes]
    new_custody = metadata.get('custody', {}).get('schema') == 'society-custody-v2'
    try:
        chain = verify_chain(records, run_id=metadata['run_id'], header_sha256=digest(metadata))
        journal_chain = (verify_journal_chain([entry['value'] for entry in journal],
                          run_id=metadata['run_id'], header_sha256=digest(metadata)) if new_custody else None)
    except (KeyError, TypeError, ValueError) as exc:
        raise RecoveryError(f'event prefix hash verification failed: {exc}') from exc
    world = _base_world(metadata)
    initial_gaps = []
    for filename, expected in (
        ('initial_state.json', world.snapshot()),
        ('initial_memory.json', {a: world.memory_for(a) for a in world.agent_ids}),
    ):
        path = root / filename
        if path.exists():
            if _decode(_read(path, root, sources), filename) != expected:
                raise RecoveryError(f'{filename} disagrees with declared initial world')
        elif records:
            raise RecoveryError(f'missing initial authority record with a nonempty event stream: {filename}')
        else:
            initial_gaps.append(filename)
    applied = {}
    for event in records:
        index = event['event_index']
        try:
            if event['world_before_hash'] != world.state_hash():
                raise RecoveryError(f'world before mismatch at event {index}')
            if event['source_kind'] == 'environment':
                transitions = world.advance_round()
                if len(transitions) != 1:
                    raise RecoveryError('unsupported multiple-receipt environment transition')
                receipt = transitions[0]
            elif event['source_kind'] in ('model', 'scripted_control'):
                request_id = event.get('request_id')
                if not isinstance(request_id, str) or not request_id or request_id in applied:
                    raise RecoveryError(f'duplicate or missing applied request identity at event {index}')
                if world.observe(event['actor_id']) != event['observation']:
                    raise RecoveryError(f'observation mismatch at event {index}')
                verify_affordance_record(event, metadata)
                verify_resident_record(event, metadata)
                verify_prompt_record(event, metadata, world.memory_for(event['actor_id']))
                verify_native_record(event, metadata)
                raw = event['generation'].get('raw_text', '')
                parsed = parse_action(raw)
                if event['generation'].get('error'):
                    parsed = {**parsed, 'action': None, 'raw_valid': False,
                              'error': 'generation_error: ' + generation_error_text(
                                  event['generation']['error'], metadata.get('generation_error_encoding', 'python-dict-v0')),
                              'repaired': False}
                if parsed != event['parse'] or parsed.get('action') != event['proposed_action']:
                    raise RecoveryError(f'parse/proposal mismatch at event {index}')
                receipt = world.step(event['actor_id'], parsed.get('action'), raw_response=raw,
                                     parse_error=parsed.get('error') if parsed.get('action') is None else None)
                applied[request_id] = event
            else:
                raise RecoveryError(f'unknown event source kind at event {index}')
            if receipt != event['validation']:
                raise RecoveryError(f'transition receipt mismatch at event {index}')
            if event['world_after_hash'] != world.state_hash() or event['state_after'] != world.snapshot():
                raise RecoveryError(f'world after mismatch at event {index}')
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, RecoveryError):
                raise
            raise RecoveryError(f'invalid transition record at event {index}: {exc}') from exc
    journal_summary = _journal_report(journal, applied, chained=new_custody)
    journal_summary['hash_chained'] = new_custody
    journal_summary['chain'] = journal_chain
    # Refuse a mixed view if an active worker appended or replaced any source
    # while recovery was reading it. This function never writes to those paths.
    if event_paths != [p.name for p in _stream_paths(root, 'events')] or journal_paths != [p.name for p in _stream_paths(root, 'requests')]:
        raise RecoveryError('source shard set changed during recovery')
    for relative, identity in sources.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise RecoveryError('source file changed during recovery')
        data = path.read_bytes()
        if len(data) != identity['bytes'] or hashlib.sha256(data).hexdigest() != identity['sha256']:
            raise RecoveryError('source file changed during recovery')
    checkpoint = world.checkpoint()
    report = {
        'schema': 'society-recovery-report-v1', 'source_run_id': metadata['run_id'],
        'source_directory': str(root), 'run_header_sha256': digest(metadata),
        'source_files': sources, 'verified_event_prefix': chain,
        'applied_action_events': len(applied), 'applied_environment_events': len(records) - len(applied),
        'recovered_round': world.round, 'recovered_turn': world.turn,
        'acted_this_round': world.snapshot()['acted_this_round'],
        'checkpoint_sha256': checkpoint['sha256'], 'world_final_sha256': world.state_hash(),
        'incomplete_tails': event_tails + journal_tails, 'initial_record_gaps': initial_gaps,
        'journal_missing': not journal_paths, **journal_summary,
        'ignored_derivatives': [name for name in ('checkpoint.json', 'final_state.json', 'final_memory.json', 'run_status.json') if (root / name).exists()],
        'model_inference_executed': False, 'unapplied_responses_reused': False,
        'semantic_repair': False, 'original_source_modified': False,
        'boundary': 'Only the complete, verified event prefix is restored. Uncommitted responses and incomplete bytes remain original evidence.',
    }
    if output is not None:
        write_json(output, checkpoint, exclusive=True)
        write_json(report_path, report, exclusive=True)
    return {'checkpoint': checkpoint, 'report': report,
            'checkpoint_path': str(output) if output else None,
            'report_path': str(report_path) if report_path else None}
