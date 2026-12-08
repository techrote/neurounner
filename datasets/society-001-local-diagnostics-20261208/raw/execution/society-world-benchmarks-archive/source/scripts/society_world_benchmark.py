#!/usr/bin/env python3
"""No-inference world/checkpoint microbenchmark with durable per-round records.

Run each population/duration in a fresh Python process for independent RSS.
The authored policy is always wait; no result is a model-behaviour measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.memory import canonical_json, digest  # noqa: E402
from society.scenarios import get_scenario  # noqa: E402
from society.world import World  # noqa: E402


def rss() -> dict:
    current = None
    try:
        current = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError):
        pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'rss_bytes': current, 'peak_rss_bytes': int(peak if sys.platform == 'darwin' else peak * 1024)}


def atomic_bytes(path: Path, data: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix='.world-bench-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dump(path: Path, value: dict) -> None:
    atomic_bytes(path, (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--population', type=int, choices=[4, 8, 16, 32], required=True)
    parser.add_argument('--rounds', type=int, choices=[12, 24], required=True)
    parser.add_argument('--seed', type=int, default=104729)
    parser.add_argument('--checkpoint-cadence', choices=['turn', 'round'], default='turn')
    args = parser.parse_args()
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'refusing to overwrite benchmark: {output}')
    output.mkdir(parents=True, exist_ok=True)
    config = get_scenario('storm')
    files = ['society/world.py', 'society/memory.py', 'society/scenarios.py', 'scripts/society_world_benchmark.py']
    source_hashes = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in files}
    cpu_model = None
    try:
        cpu_model = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError, StopIteration):
        pass
    metadata = {'schema': 'society-world-benchmark-v1', 'created_at': datetime.now(timezone.utc).isoformat(),
                'kind': 'scripted_control_microbenchmark', 'policy': 'wait', 'model_inference': False,
                'scenario': config, 'seed': args.seed, 'population': args.population, 'rounds': args.rounds,
                'checkpoint_cadence': args.checkpoint_cadence, 'logical_agents': args.population,
                'resident_model_processes': 0, 'python_worker_processes': 1,
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'source_sha256': source_hashes, 'python': sys.version, 'platform': platform.platform(),
                'cpu_model': cpu_model, 'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                'load_average': list(os.getloadavg()) if hasattr(os, 'getloadavg') else None,
                'limitations': ['Shared host; concurrent model shape diagnostics may contend.',
                               'Single run per condition; no inference, confidence interval or behavioural inference.',
                               'Event serialization excludes model prompts and generation payloads.',
                               'Atomic checkpoint writes include file fsync but not directory fsync.']}
    dump(output / 'inputs.json', metadata)
    wall_started, cpu_started = time.perf_counter(), time.process_time()
    world = World.from_scenario(config, args.seed, args.population)
    construction_seconds = time.perf_counter() - wall_started
    totals = {name: 0.0 for name in ('step_seconds', 'environment_seconds', 'event_serialization_seconds',
                                    'checkpoint_build_seconds', 'checkpoint_serialization_seconds', 'checkpoint_write_seconds')}
    checkpoint_bytes = 0
    checkpoint_writes = 0
    bytes_written = 0

    def checkpoint(row: dict) -> None:
        nonlocal checkpoint_bytes, checkpoint_writes, bytes_written
        start = time.perf_counter()
        data = world.checkpoint()
        row['checkpoint_build_seconds'] += time.perf_counter() - start
        start = time.perf_counter()
        encoded = (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
        row['checkpoint_serialization_seconds'] += time.perf_counter() - start
        start = time.perf_counter()
        atomic_bytes(output / 'latest_checkpoint.json', encoded)
        row['checkpoint_write_seconds'] += time.perf_counter() - start
        checkpoint_bytes = len(encoded)
        checkpoint_writes += 1
        bytes_written += checkpoint_bytes

    with (output / 'rounds.jsonl').open('x', encoding='utf-8') as stream:
        for round_index in range(args.rounds):
            row = {name: 0.0 for name in totals}
            round_start = time.perf_counter()
            cpu_start = time.process_time()
            event_bytes = 0
            for actor_id in world.agent_ids:
                start = time.perf_counter()
                receipt = world.step(actor_id, {'action': 'wait'}, raw_response='{"action":"wait"}')
                row['step_seconds'] += time.perf_counter() - start
                start = time.perf_counter()
                event_bytes += len(canonical_json({'validation': receipt, 'state_after': world.snapshot()}).encode())
                row['event_serialization_seconds'] += time.perf_counter() - start
                if args.checkpoint_cadence == 'turn':
                    checkpoint(row)
            start = time.perf_counter()
            receipt = world.advance_round()[0]
            row['environment_seconds'] += time.perf_counter() - start
            start = time.perf_counter()
            event_bytes += len(canonical_json({'validation': receipt, 'state_after': world.snapshot()}).encode())
            row['event_serialization_seconds'] += time.perf_counter() - start
            checkpoint(row)
            for key in totals:
                totals[key] += row[key]
            row.update({'round': world.round, 'actions': args.population, 'events': args.population + 1,
                        'round_wall_seconds': time.perf_counter() - round_start,
                        'round_cpu_seconds': time.process_time() - cpu_start, 'event_json_bytes': event_bytes,
                        'checkpoint_bytes': checkpoint_bytes, 'cumulative_checkpoint_bytes_written': bytes_written,
                        'checkpoint_writes': checkpoint_writes, 'state_sha256': world.state_hash(),
                        'memory_records': sum(world.memories.summary(a)['memory_count'] for a in world.agent_ids),
                        'alive': world.outcomes()['alive'], **rss()})
            stream.write(canonical_json(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    summary = {'schema': 'society-world-benchmark-summary-v1', 'inputs_sha256': digest(metadata),
               'source_kind': 'scripted_control', 'model_inference': False,
               'population': args.population, 'rounds': args.rounds, 'actions': world.turn,
               'checkpoint_cadence': args.checkpoint_cadence, 'construction_seconds': construction_seconds,
               'total_wall_seconds': time.perf_counter() - wall_started,
               'total_cpu_seconds': time.process_time() - cpu_started,
               **totals, **rss(), 'checkpoint_writes': checkpoint_writes,
               'checkpoint_bytes_final': checkpoint_bytes, 'checkpoint_bytes_written_total': bytes_written,
               'final_state_sha256': world.state_hash(), 'outcomes': world.outcomes()}
    dump(output / 'summary.json', summary)
    inventory = []
    for path in sorted(output.iterdir()):
        if path.is_file():
            inventory.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}')
    (output / 'hashes.sha256').write_text('\n'.join(inventory) + '\n', encoding='utf-8')
    print(json.dumps({key: summary[key] for key in ('population', 'rounds', 'checkpoint_cadence', 'total_wall_seconds',
          'step_seconds', 'checkpoint_build_seconds', 'checkpoint_serialization_seconds', 'checkpoint_write_seconds',
          'peak_rss_bytes', 'checkpoint_bytes_final', 'checkpoint_bytes_written_total')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
