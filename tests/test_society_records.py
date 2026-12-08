"""Scientific custody checks: tampering, interruption, lineage and append-only IO."""
import copy
import tempfile
import unittest
from pathlib import Path

from society.records import (EventWriter, ShardedWriter, digest, iter_records,
                             verify_chain, verify_hash_inventory, write_hash_inventory,
                             write_json)


class RecordsTests(unittest.TestCase):
    def test_full_record_chain_binds_raw_generation_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EventWriter(temp, "test-run", digest({"seed": 17}))
            writer.append({"generation": {"raw_text": "broken { JSON"}, "source_kind": "model"})
            writer.append({"generation": None, "source_kind": "environment"})
            writer.close()
            records = list(iter_records(temp))
            self.assertEqual(verify_chain(records, run_id="test-run", header_sha256=digest({"seed": 17}))["records"], 2)
            for field, value in (("run_id", "other"), ("event_index", 99),
                                 ("generation", {"raw_text": '{"action":"wait"}'})):
                altered = copy.deepcopy(records)
                altered[0][field] = value
                with self.assertRaises(ValueError):
                    verify_chain(altered, run_id="test-run", header_sha256=digest({"seed": 17}))
            with self.assertRaises(ValueError):
                verify_chain(records[::-1], run_id="test-run", header_sha256=digest({"seed": 17}))

    def test_resume_extends_hash_chain_without_replacing_old_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = EventWriter(temp, "test-run", "a" * 64)
            writer.append({"raw": "first"})
            writer.close()
            original = (Path(temp) / "events-00001.jsonl").read_bytes()
            resumed = EventWriter(temp, "test-run", "a" * 64, resume=True)
            resumed.append({"raw": "second"})
            resumed.close()
            self.assertEqual((Path(temp) / "events-00001.jsonl").read_bytes(), original)
            self.assertEqual(verify_chain(iter_records(temp), run_id="test-run", header_sha256="a" * 64)["records"], 2)
            with self.assertRaises(FileExistsError):
                EventWriter(temp, "test-run", "a" * 64)

    def test_partial_last_record_is_rejected_instead_of_silently_dropped(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "events-00001.jsonl").write_text('{"raw":"unfinished"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete record"):
                list(iter_records(temp))

    def test_shards_and_exclusive_headers_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            with ShardedWriter(temp, max_bytes=100) as writer:
                for n in range(5):
                    writer.append({"n": n, "raw": "x" * 65})
            self.assertEqual(len(list(Path(temp).glob("events-*.jsonl"))), 5)
            self.assertEqual([r["n"] for r in iter_records(temp)], list(range(5)))
            write_json(Path(temp) / "run.json", {"seed": 2}, exclusive=True)
            with self.assertRaises(FileExistsError):
                write_json(Path(temp) / "run.json", {"seed": 3}, exclusive=True)

    def test_inventory_detects_modified_extra_missing_and_escaping_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "raw.json").write_text('{"raw":"original"}\n')
            write_hash_inventory(root)
            self.assertTrue(verify_hash_inventory(root)["verified"])
            (root / "extra").write_text("unlisted")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify_hash_inventory(root)
            (root / "extra").unlink()
            (root / "raw.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_hash_inventory(root)
            (root / "provenance/hashes.sha256").write_text("0" * 64 + "  ../outside\n")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                verify_hash_inventory(root)


if __name__ == "__main__":
    unittest.main()
