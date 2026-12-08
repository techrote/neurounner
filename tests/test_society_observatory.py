"""Offline replay loader/export custody and untrusted-generation containment."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from society.observatory import discover_runs, load_run, render_observatory


class ObservatoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "run-one"
        self.run.mkdir()
        self.write("run.json", {"run_id": "one", "scenario_id": "viewer-test", "configuration": "minimal"})
        self.write("initial_state.json", {"agents": {}, "round": 0})
        self.write("run_status.json", {"status": "interrupted"})

    def write(self, name, value):
        (self.run / name).write_text(json.dumps(value), encoding="utf-8")

    def event(self, index, text="hello"):
        return {"run_id": "one", "event_index": index, "tick": index, "actor_id": "a01", "source_kind": "model",
                "generation": {"raw_text": text, "finish_reason": "stop"},
                "parse": {"raw_valid": False}, "validation": {"accepted": False, "reason": "bad_json"},
                "state_after": {"agents": {}, "round": index + 1}}

    def shard(self, name, rows):
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\r\n" for r in rows).encode("utf-8")
        (self.run / name).write_bytes(raw)
        return raw

    def test_shards_in_order_and_exact_original_bytes(self):
        first = self.shard("events-00001.jsonl", [self.event(1, "goblin café")])
        self.shard("events-00002.jsonl", [self.event(2)])
        value = load_run(self.run)
        self.assertEqual([e["event_index"] for e in value["events"]], [1, 2])
        self.assertEqual(value["raw_files"]["events-00001.jsonl"].encode("utf-8"), first)
        self.assertEqual(value["file_sha256"]["events-00001.jsonl"], hashlib.sha256(first).hexdigest())
        self.assertEqual(value["final_state"]["round"], 3)
        self.assertEqual(value["status"]["status"], "interrupted")

    def test_single_and_shards_ambiguous_is_rejected(self):
        self.shard("events.jsonl", [self.event(1)])
        self.shard("events-00001.jsonl", [self.event(1)])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            load_run(self.run)

    def test_bad_json_duplicate_index_and_wrong_run_are_retained_errors(self):
        file = self.run / "events.jsonl"
        file.write_text('{"bad"\n')
        with self.assertRaisesRegex(ValueError, "malformed event"):
            load_run(self.run)
        self.shard("events.jsonl", [self.event(1), self.event(1)])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            load_run(self.run)
        row = self.event(1)
        row["run_id"] = "another"
        self.shard("events.jsonl", [row])
        with self.assertRaisesRegex(ValueError, "run_id"):
            load_run(self.run)

    def test_generation_cannot_escape_inert_data_block(self):
        malicious = '</script><script>globalThis.HACKED=true</script><img src=x onerror=alert(1)>'
        self.shard("events.jsonl", [self.event(1, malicious)])
        out = render_observatory([self.run], self.root / "viewer.html")
        html = out.read_text(encoding="utf-8")
        self.assertNotIn(malicious, html)
        self.assertIn(r"\u003c/script\u003e", html)
        self.assertNotIn("__SOCIETY_PAYLOAD__", html)
        data = html.split('<script id="society-data" type="application/json">', 1)[1].split('</script>', 1)[0]
        parsed = json.loads(data)
        self.assertEqual(parsed["runs"][0]["events"][0]["generation"]["raw_text"], malicious)

    def test_discovery_deduplicates_and_no_runs_is_error(self):
        self.assertEqual(len(discover_runs([self.root, self.run])), 1)
        with self.assertRaisesRegex(ValueError, "no run.json"):
            render_observatory([self.root / "absent"], self.root / "unused.html")

    def test_incomplete_empty_run_can_be_inspected(self):
        value = load_run(self.run)
        self.assertEqual(value["events"], [])
        self.assertEqual(value["final_state"], value["initial_state"])
        self.assertEqual(value["summary"]["event_count"], 0)


if __name__ == "__main__":
    unittest.main()
