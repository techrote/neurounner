"""Tiny Git repositories reproduce omitted logs and committed-byte tampering."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/society_verify_committed_dataset.py"
DATASET = "datasets/society-custody-fixture"
RAW = "raw/execution/resident/logs/server.jsonl"


@unittest.skipUnless(shutil.which("git"), "Git is required for committed-byte verification")
class CommittedDatasetTests(unittest.TestCase):
    def git(self, root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE).decode().strip()

    def fixture(self, root):
        self.git(root, "init", "--quiet")
        self.git(root, "config", "user.name", "Authored custody fixture")
        self.git(root, "config", "user.email", "fixture@example.invalid")
        self.git(root, "config", "commit.gpgsign", "false")
        self.git(root, "config", "core.hooksPath", "/dev/null")
        self.git(root, "config", "core.autocrlf", "false")
        (root / ".gitignore").write_text("logs/\n")
        dataset = root / DATASET
        files = {
            "README.md": b"# Explicitly authored tiny custody fixture\n",
            "manifest.json": json.dumps({"schema": "society-dataset-v1", "dataset_id": dataset.name,
                                          "runs": [], "model_responses": 0}).encode(),
            "provenance/source-artifacts.json": json.dumps({"schema": "society-source-artifacts-v1",
                                                             "source_commits": [], "runs": []}).encode(),
            RAW: b'{"source_kind":"scripted_control","native_inference":false}\n',
        }
        for relative, data in files.items():
            path = dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        inventory = "".join(hashlib.sha256(data).hexdigest() + "  " + relative + "\n"
                            for relative, data in sorted(files.items()))
        (dataset / "provenance/hashes.sha256").write_text(inventory)
        return dataset, files

    def verify(self, root, ref="HEAD"):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--ref", ref, "--dataset", DATASET],
                                cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual("", result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_ignored_nested_logs_fail_until_force_added_then_checkout_is_unnecessary(self):
        with tempfile.TemporaryDirectory(prefix="society-committed-fixture-") as temp:
            root = Path(temp)
            dataset, files = self.fixture(root)
            self.git(root, "add", ".")
            self.git(root, "commit", "--quiet", "-m", "Fixture with accidentally ignored raw log")
            incomplete_commit = self.git(root, "rev-parse", "HEAD")
            # Every byte exists locally and matches its worktree inventory.
            for relative, data in files.items():
                self.assertEqual(data, (dataset / relative).read_bytes())
            status, report = self.verify(root)
            self.assertEqual(1, status)
            self.assertFalse(report["verified"])
            self.assertEqual([RAW], report["missing_files"])
            self.assertEqual(incomplete_commit, report["commit"])
            self.git(root, "add", "-f", "--", DATASET + "/" + RAW)
            self.git(root, "commit", "--quiet", "-m", "Preserve ignored raw fixture explicitly")
            complete_commit = self.git(root, "rev-parse", "HEAD")
            # Delete the entire local dataset: verification must read Git only.
            shutil.rmtree(dataset)
            status, report = self.verify(root)
            self.assertEqual(0, status)
            self.assertTrue(report["verified"])
            self.assertEqual(complete_commit, report["commit"])
            self.assertEqual(len(files), report["hashed_files"])
            self.assertFalse(report["worktree_dataset_files_read"])
            self.assertEqual(1, self.verify(root, incomplete_commit)[0])

    def test_changed_committed_raw_bytes_fail_even_when_worktree_bytes_are_repaired(self):
        with tempfile.TemporaryDirectory(prefix="society-committed-fixture-") as temp:
            root = Path(temp)
            dataset, files = self.fixture(root)
            self.git(root, "add", "-f", "--", ".gitignore", DATASET)
            self.git(root, "commit", "--quiet", "-m", "Complete authored fixture")
            original_commit = self.git(root, "rev-parse", "HEAD")
            (dataset / RAW).write_bytes(b"different committed bytes\n")
            self.git(root, "add", "-f", "--", DATASET + "/" + RAW)
            self.git(root, "commit", "--quiet", "-m", "Tamper fixture without changing inventory")
            # Repairing only the checkout cannot repair the committed evidence.
            (dataset / RAW).write_bytes(files[RAW])
            status, report = self.verify(root)
            self.assertEqual(1, status)
            self.assertFalse(report["verified"])
            self.assertEqual([RAW], [row["path"] for row in report["hash_mismatches"]])
            self.assertEqual([], report["missing_files"])
            self.assertNotEqual(original_commit, report["commit"])
            self.assertEqual(0, self.verify(root, original_commit)[0])


if __name__ == "__main__":
    unittest.main()
