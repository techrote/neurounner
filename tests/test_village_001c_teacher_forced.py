import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from village_001c_teacher_forced import classify_suffix, prefix_match, summary


class TeacherForcedTest(unittest.TestCase):
    def test_role_boundary(self):
        self.assertEqual(classify_suffix([3, 4, 5, 8, 9], 2, 8), 3)

    def test_malformed_suffixes(self):
        for ids in ([1, 2, 3], [1, 2, 8, 8], [1, 2, 8, 9]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                classify_suffix(ids, 2, 8)

    def test_gold_prefix_length_without_ignoring_first_difference(self):
        self.assertEqual(prefix_match([1, 2, 3], [1, 4, 3]), 1)
        self.assertEqual(prefix_match([1, 2], [1, 2, 5]), 2)
        self.assertEqual(prefix_match([1, 2], []), 0)

    def test_fail_incomplete_panel(self):
        with self.assertRaisesRegex(ValueError, "Incomplete fixed panel"):
            summary([])


if __name__ == "__main__":
    unittest.main()
