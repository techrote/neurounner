"""Real files/receipts, synthetic control actions: interrupted-prefix custody."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from society.parsing import parse_action
from society.records import EventWriter, ShardedWriter, canonical_bytes, digest, write_json
from society.recovery import RecoveryError, recover_run_checkpoint
from society.scenarios import get_scenario
from society.world import World


def source_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}


class InterruptedFixture:
    """Explicitly authored no-model fixture; it deliberately has no final status."""
    def __init__(self, root, *, initial_checkpoint=None, error_encoding=None):
        self.root = root
        root.mkdir()
        scenario = get_scenario('storm')
        self.metadata = {'schema': 'society-run-v1', 'run_id': 'recovery-fixture', 'scenario': scenario,
                         'scenario_id': 'storm', 'seed': 23, 'population': 4, 'rounds': 3,
                         'source_kind': 'scripted_control', 'model': None, 'initial_checkpoint': initial_checkpoint}
        if error_encoding is not None:
            self.metadata['generation_error_encoding'] = error_encoding
        self.world = (World.from_checkpoint(initial_checkpoint) if initial_checkpoint is not None
                      else World.from_scenario(scenario, seed=23, population=4))
        write_json(root / 'run.json', self.metadata)
        write_json(root / 'initial_state.json', self.world.snapshot())
        write_json(root / 'initial_memory.json', self.world.memories.export())
        self.events = EventWriter(root, self.metadata['run_id'], digest(self.metadata))
        self.requests = ShardedWriter(root, 'requests')
        self.query_number = 0

    def request(self, actor='a01', raw='{"action":"wait"}', *, response=True, error=None):
        self.query_number += 1
        request_id = f'recovery-fixture:q{self.query_number:06d}'
        observation = self.world.observe(actor)
        request = {'messages': [{'role': 'user', 'content': json.dumps(observation, sort_keys=True)}],
                   'seed': 23, 'max_tokens': 32, 'temperature': 0.0, 'top_p': 1.0}
        generation = {'raw_text': raw, 'error': error, 'finish_reason': 'scripted_control', 'model_generated': False}
        identity = {'request_id': request_id, 'actor_id': actor, 'round': self.world.round, 'source_kind': 'scripted_control'}
        self.requests.append({'kind': 'request_started', **identity, 'request': request})
        if response:
            self.requests.append({'kind': 'response_received', **identity, 'generation': generation})
        return request_id, request, generation, observation

    def action(self, actor='a01', raw='{"action":"wait"}', *, error=None, error_text=None):
        request_id, request, generation, observation = self.request(actor, raw, error=error)
        before = self.world.state_hash()
        parsed = parse_action(raw)
        if error is not None:
            parsed = {**parsed, 'action': None, 'raw_valid': False,
                      'error': 'generation_error: ' + error_text, 'repaired': False}
        receipt = self.world.step(actor, parsed['action'], raw_response=raw,
                                  parse_error=parsed['error'] if parsed['action'] is None else None)
        self.events.append({'tick': self.world.round, 'actor_id': actor, 'source_kind': 'scripted_control',
                            'request_id': request_id, 'request': request, 'generation': generation,
                            'parse': parsed, 'proposed_action': parsed['action'], 'observation': observation,
                            'validation': receipt, 'world_before_hash': before, 'world_after_hash': self.world.state_hash(),
                            'state_after': self.world.snapshot()})

    def advance(self):
        receipt = self.world.advance_round()[0]
        self.events.append({'tick': self.world.round - 1, 'actor_id': None, 'source_kind': 'environment',
                            'request_id': None, 'request': None, 'generation': None, 'parse': None,
                            'proposed_action': None, 'observation': None, 'validation': receipt,
                            'world_before_hash': receipt['world_before_hash'], 'world_after_hash': receipt['world_after_hash'],
                            'state_after': self.world.snapshot()})

    def close(self):
        self.events.close()
        self.requests.close()


class RecoveryTests(unittest.TestCase):
    def test_partial_round_unapplied_responses_and_tail_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action('a01', '{"action":"gather","resource":"food","amount":1}')
            expected = fixture.world.checkpoint()
            fixture.request('a02', '{"action":"gather","resource":"food","amount":3}')
            fixture.request('a03', response=False)
            fixture.close()
            with (root / 'events-00001.jsonl').open('ab') as stream:
                stream.write(b'{"partially_written_event":')
            with (root / 'requests-00001.jsonl').open('ab') as stream:
                stream.write(b'{"kind":"response_received","partial":')
            write_json(root / 'checkpoint.json', {'stale': True})
            write_json(root / 'run_status.json', {'status': 'running'})
            before = source_hashes(root)
            target = Path(temp) / 'derived' / 'checkpoint.json'
            result = recover_run_checkpoint(root, target)
            self.assertEqual(expected, result['checkpoint'])
            report = result['report']
            self.assertEqual(1, report['verified_event_prefix']['records'])
            self.assertEqual(['a01'], report['acted_this_round'])
            self.assertEqual(1, len(report['unapplied_responses']))
            self.assertEqual('a02', report['unapplied_responses'][0]['actor_id'])
            self.assertEqual('a03', report['pending_requests'][0]['actor_id'])
            self.assertEqual(2, len(report['incomplete_tails']))
            self.assertFalse(report['unapplied_responses_reused'])
            self.assertFalse(report['model_inference_executed'])
            self.assertEqual(before, source_hashes(root))
            self.assertEqual(expected, json.loads(target.read_text()))
            self.assertTrue(Path(result['report_path']).exists())
            self.assertEqual(1, World.from_checkpoint(result['checkpoint']).agents['a02']['inventory']['food'])

    def test_complete_json_without_frame_newline_is_not_applied(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action('a01')
            first = fixture.world.checkpoint()
            fixture.action('a02')
            fixture.close()
            path = root / 'events-00001.jsonl'
            path.write_bytes(path.read_bytes()[:-1])
            result = recover_run_checkpoint(root)
            self.assertEqual(first, result['checkpoint'])
            self.assertEqual(1, len(result['report']['incomplete_tails']))
            self.assertEqual(1, len(result['report']['unapplied_responses']))

    def test_complete_malformed_frame_refuses_and_does_not_write_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            with (root / 'events-00001.jsonl').open('ab') as stream:
                stream.write(b'{"broken":\n')
            before = source_hashes(root)
            target = Path(temp) / 'checkpoint.json'
            with self.assertRaisesRegex(RecoveryError, 'malformed complete'):
                recover_run_checkpoint(root, target)
            self.assertFalse(target.exists())
            self.assertEqual(before, source_hashes(root))

    def test_hash_tamper_and_rehashed_false_world_state_both_refuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            path = root / 'events-00001.jsonl'
            record = json.loads(path.read_text())
            record['state_after']['agents']['a01']['inventory']['food'] = 999
            path.write_bytes(canonical_bytes(record) + b'\n')
            with self.assertRaisesRegex(RecoveryError, 'hash verification'):
                recover_run_checkpoint(root)
            record['record_sha256'] = digest({k: v for k, v in record.items() if k != 'record_sha256'})
            path.write_bytes(canonical_bytes(record) + b'\n')
            with self.assertRaisesRegex(RecoveryError, 'world after mismatch'):
                recover_run_checkpoint(root)

    def test_observation_tamper_even_with_new_outer_hash_refuses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            path = root / 'events-00001.jsonl'
            record = json.loads(path.read_text())
            record['observation']['agent']['inventory']['food'] = 99
            record['record_sha256'] = digest({k: v for k, v in record.items() if k != 'record_sha256'})
            path.write_bytes(canonical_bytes(record) + b'\n')
            with self.assertRaisesRegex(RecoveryError, 'observation mismatch'):
                recover_run_checkpoint(root)

    def test_missing_or_empty_journal_is_explicit_and_does_not_invent_responses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.advance()
            expected = fixture.world.checkpoint()
            fixture.close()
            (root / 'requests-00001.jsonl').unlink()
            result = recover_run_checkpoint(root)
            self.assertEqual(expected, result['checkpoint'])
            self.assertTrue(result['report']['journal_missing'])
            self.assertEqual([], result['report']['unapplied_responses'])
            self.assertEqual(1, len(result['report']['applied_events_missing_request_journal']))
            (root / 'requests-00001.jsonl').write_bytes(b'')
            result = recover_run_checkpoint(root)
            self.assertFalse(result['report']['journal_missing'])
            self.assertEqual(0, result['report']['complete_response_records'])

    def test_journal_mismatch_and_malformed_complete_journal_refuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            path = root / 'requests-00001.jsonl'
            original = path.read_bytes()
            records = [json.loads(line) for line in original.splitlines()]
            records[-1]['generation']['raw_text'] = '{"action":"move","target":"farm"}'
            path.write_bytes(b''.join(canonical_bytes(r) + b'\n' for r in records))
            with self.assertRaisesRegex(RecoveryError, 'disagrees with its generation journal'):
                recover_run_checkpoint(root)
            path.write_bytes(original + b'{malformed}\n')
            with self.assertRaisesRegex(RecoveryError, 'malformed complete'):
                recover_run_checkpoint(root)

    def test_output_is_new_and_outside_original_and_shard_gaps_refuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            with self.assertRaisesRegex(RecoveryError, 'outside the original'):
                recover_run_checkpoint(root, root / 'new.json')
            output = Path(temp) / 'existing.json'
            output.write_text('keep me')
            with self.assertRaises(FileExistsError):
                recover_run_checkpoint(root, output)
            self.assertEqual('keep me', output.read_text())
            (root / 'events-00001.jsonl').rename(root / 'events-00002.jsonl')
            with self.assertRaisesRegex(RecoveryError, 'non-contiguous'):
                recover_run_checkpoint(root)

    def test_header_only_and_initial_checkpoint_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            expected = fixture.world.checkpoint()
            fixture.close()
            (root / 'initial_state.json').unlink()
            (root / 'initial_memory.json').unlink()
            result = recover_run_checkpoint(root)
            self.assertEqual(expected, result['checkpoint'])
            self.assertEqual(0, result['report']['verified_event_prefix']['records'])
            self.assertEqual(2, len(result['report']['initial_record_gaps']))
            imported = copy.deepcopy(fixture.metadata)
            imported['initial_checkpoint'] = expected
            imported['seed'] = 99
            write_json(root / 'run.json', imported)
            with self.assertRaisesRegex(RecoveryError, 'differs from declared'):
                recover_run_checkpoint(root)


    def test_error_dictionary_prefix_recovers_with_declared_and_legacy_encoding(self):
        # Deliberately authored adapter-error fixtures, with expected wire text
        # independent of the implementation's generation_error_text helper.
        cases = [
            ("canonical-json-v1", '{"message":"no response","type":"FixtureTimeout"}'),
            (None, "{'type': 'FixtureTimeout', 'message': 'no response'}"),
        ]
        for encoding, error_text in cases:
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / 'original'
                fixture = InterruptedFixture(root, error_encoding=encoding)
                fixture.action('a01', '', error={'type': 'FixtureTimeout', 'message': 'no response'},
                               error_text=error_text)
                expected = fixture.world.checkpoint()
                fixture.close()
                # Files are sorted JSON, so dictionary insertion order differs
                # from the original legacy native error before serialization.
                before = source_hashes(root)
                result = recover_run_checkpoint(root)
                self.assertEqual(expected, result['checkpoint'])
                self.assertEqual(['a01'], result['report']['acted_this_round'])
                self.assertEqual(1, result['report']['applied_action_events'])
                self.assertEqual([], result['report']['unapplied_responses'])
                self.assertFalse(result['report']['model_inference_executed'])
                self.assertEqual(before, source_hashes(root))

    def test_source_changes_during_recovery_refuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'original'
            fixture = InterruptedFixture(root)
            fixture.action()
            fixture.close()
            from society import recovery
            original = recovery._journal_report
            def change_source(journal, applied, **kwargs):
                with (root / 'events-00001.jsonl').open('ab') as stream:
                    stream.write(b'new bytes')
                return original(journal, applied, **kwargs)
            with patch.object(recovery, '_journal_report', side_effect=change_source):
                with self.assertRaisesRegex(RecoveryError, 'source file changed'):
                    recover_run_checkpoint(root)


if __name__ == '__main__':
    unittest.main()
