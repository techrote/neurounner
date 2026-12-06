import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import village_001c_seen as seen
import village_001c_seen_scores as scores


class Village001CSeenTests(unittest.TestCase):
    def setUp(self):
        self.lock = seen.read(seen.LOCK)
        self.rows = seen.verify_selection(ROOT, self.lock)

    def test_historical_selection_is_exact(self):
        expected = [f"V-G{i:02}-A-E{n:03}" for i in range(1, 13) for n in (1, 101)]
        self.assertEqual([r["example_id"] for r in self.rows], expected)
        self.assertEqual(len({r["input"] for r in self.rows}), 24)

    def test_reject_cohort_substitution(self):
        self.lock["members"][0] = "V-G01-B"
        with self.assertRaisesRegex(ValueError, "Changed cohort"):
            seen.verify_selection(ROOT, self.lock)

    def test_reject_training_hash_substitution(self):
        self.lock["inputs"]["V-G01-A"]["training_dataset_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Corpus bytes"):
            seen.verify_selection(ROOT, self.lock)

    def test_reject_original_result_substitution(self):
        self.lock["inputs"]["V-G01-A"]["training_result_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "result bytes"):
            seen.verify_selection(ROOT, self.lock)

    def synthetic_cells(self):
        return [{"example_id": r["example_id"], "arm": arm,
                 "status": "ok", "response": f"{arm} text"}
                for r in self.rows for arm in seen.ARMS]

    def test_packet_preserves_every_arm_and_masks_labels(self):
        cells = self.synthetic_cells()
        cells[0].update(status="error", response=None)
        packet, key = seen.build_packet(self.rows, cells)
        self.assertEqual(len(packet), 72)
        self.assertEqual(len({r["id"] for r in packet}), 72)
        self.assertTrue(all(len(set(r) & {"member_id", "source", "source_kind", "arm", "status"}) == 0 for r in packet))
        self.assertEqual(sum(r["missing"] for r in packet), 1)
        self.assertEqual({r["source"] for r in key[:3]}, {"BASE", "C", "TARGET"})
        self.assertEqual(seen.build_packet(self.rows, list(reversed(cells))), (packet, key))

    def test_duplicate_attempt_fails(self):
        cells = self.synthetic_cells()
        cells[-1] = copy.deepcopy(cells[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            seen.build_packet(self.rows, cells)

    def test_refuse_tampered_archive(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            member = self.lock["inputs"]["V-G01-A"]
            (p / member["archive"]["file"]).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "archive mismatch"):
                seen.admit_adapter(p, p / "unpacked", member)
            self.assertFalse((p / "unpacked").exists())

    def test_score_pair_deltas_are_stratified(self):
        packet, key = seen.build_packet(self.rows, self.synthetic_cells())
        ratings = copy.deepcopy(packet)
        for r, k in zip(ratings, key):
            for metric in scores.METRICS:
                r[metric] = {"BASE": 1, "C": 2, "TARGET": 3}[k["source"]]
        result = scores.evaluate(packet, ratings, key)
        for stratum, n in (("all", 24), ("ancestral_copy", 12), ("cloud_expansion", 12)):
            effect = result[stratum]["paired_C_minus_BASE"]["task_fit_0_to_4"]
            self.assertEqual(effect["equal_member"]["exact_mean"], "1")
            self.assertEqual(effect["tasks"], n)
        ratings[0]["task_fit_0_to_4"] = True
        with self.assertRaisesRegex(ValueError, "invalid"):
            scores.evaluate(packet, ratings, key)

    def test_score_refuses_changed_contents(self):
        packet, key = seen.build_packet(self.rows, self.synthetic_cells())
        ratings = copy.deepcopy(packet)
        ratings[0]["response"] += " altered"
        with self.assertRaisesRegex(ValueError, "Review content changed"):
            scores.evaluate(packet, ratings, key)

    def test_trigrams_are_descriptive(self):
        self.assertEqual(seen.diagnostic("A B C a b c")["repeat_trigram_count"], 1)
        self.assertEqual(seen.diagnostic("")["trigram_count"], 0)


if __name__ == "__main__":
    unittest.main()
