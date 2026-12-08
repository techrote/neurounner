import copy
import unittest

from society.memory import MemoryStore, canonical_json


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = MemoryStore(["a01", "a02"])

    def add(self, actor, text, tick=1, kind="observation"):
        return self.memory.append(actor, tick=tick, kind=kind, source="environment" if kind == "observation" else "a02",
                                  content=text, provenance={"authority": "fixture"})

    def test_private_immutable_source_records(self):
        record = self.add("a01", "Orchard food is zero.")
        self.add("a02", "Secret route to a rich garden.")
        self.assertEqual([], self.memory.retrieve("a01", "garden", kinds=["testimony"]))
        self.assertEqual(None, self.memory.get("a01", "a02:m000001"))
        record["content"] = "changed"
        self.assertEqual("Orchard food is zero.", self.memory.records("a01")[0]["content"])
        self.assertEqual("a01", self.memory.retrieve("a01", "food")[0]["actor_id"])

    def test_retrieval_has_real_budget_and_relevance(self):
        self.add("a01", "The quarry has stone.", tick=1)
        self.add("a01", "The orchard has food.", tick=2)
        self.add("a01", "Someone sang a song.", tick=3)
        records = self.memory.retrieve("a01", "quarry stone", limit=2, max_chars=1200, current_tick=3)
        self.assertIn("quarry", records[0]["content"])
        self.assertLessEqual(sum(len(canonical_json(r)) for r in records), 1200)
        self.assertEqual([], self.memory.retrieve("a01", "quarry", max_chars=1))
        self.assertEqual([], self.memory.retrieve("a01", "quarry", limit=0))
        self.assertEqual(3, len(self.memory.records("a01")))

    def test_testimony_never_converts_to_observation(self):
        self.add("a01", "The store has 100 food.", kind="testimony")
        retrieved = self.memory.retrieve("a01", "store food")[0]
        self.assertEqual("testimony", retrieved["kind"])
        self.assertEqual("a02", retrieved["source"])
        self.assertEqual("fixture", retrieved["provenance"]["authority"])

    def test_export_restore_rejects_mutated_raw_and_cross_owner(self):
        self.add("a01", "Food is at the garden.")
        self.add("a01", "Water is at the well.", tick=2)
        records = self.memory.export()
        restored = MemoryStore.from_records(records)
        self.assertEqual(self.memory.export(), restored.export())
        self.assertEqual(self.memory.summary("a01"), restored.summary("a01"))
        records["a01"][0]["content"] = "rewritten"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            MemoryStore.from_records(records)
        wrong = copy.deepcopy(self.memory.export())
        wrong["a01"][0]["actor_id"] = "a02"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            MemoryStore.from_records(wrong)

    def test_future_and_invalid_memory_are_rejected(self):
        self.add("a01", "First fact.", tick=2)
        self.assertEqual([], self.memory.retrieve("a01", current_tick=1))
        with self.assertRaises(ValueError):
            self.add("a01", "Backwards fact.", tick=1)
        with self.assertRaises(ValueError):
            self.add("a01", "Unlabelled belief.", tick=3, kind="truth")
        with self.assertRaises(ValueError):
            self.memory.retrieve("a01", max_chars=-1)


if __name__ == "__main__":
    unittest.main()
