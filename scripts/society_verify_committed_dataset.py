#!/usr/bin/env python3
"""Verify society archive bytes in a Git commit, independently of the worktree.

A worktree inventory audit can pass while gitignore excludes raw logs from the
commit. This gate reads the inventory and every listed blob from one immutable
commit; it never opens dataset paths on disk or follows checkout filters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any


INVENTORY = "provenance/hashes.sha256"
REQUIRED = ("README.md", "manifest.json", "provenance/source-artifacts.json")
REGULAR_MODES = {"100644", "100755"}


class CommittedDatasetError(ValueError):
    """The committed dataset cannot be interpreted or addressed safely."""


def _path(value: str, label: str) -> str:
    if (not isinstance(value, str) or not value or value.startswith("/")
            or "\\" in value or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise CommittedDatasetError(f"{label} must be a canonical relative POSIX path")
    return value


def _git(repo: str | Path, *arguments: str) -> bytes:
    result = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *arguments],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise CommittedDatasetError("Git object read failed: " + detail)
    return result.stdout


class _Blobs:
    """One bounded-memory cat-file process; payload bytes never touch a checkout."""
    def __init__(self, repo: str | Path):
        self.process = subprocess.Popen(
            ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()
        self.process.wait()

    def read(self, oid: str, *, capture: bool = False) -> tuple[str, int, bytes | None]:
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
            raise CommittedDatasetError("invalid Git blob identity")
        self.process.stdin.write(oid.encode("ascii") + b"\n")
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) != 3 or header[0].decode("ascii") != oid or header[1] != b"blob":
            raise CommittedDatasetError(f"Git object is not a readable blob: {oid}")
        try:
            size = int(header[2])
        except ValueError as exc:
            raise CommittedDatasetError("invalid Git blob byte count") from exc
        remaining, sha, pieces = size, hashlib.sha256(), []
        while remaining:
            chunk = self.process.stdout.read(min(1024 * 1024, remaining))
            if not chunk:
                raise CommittedDatasetError("truncated Git blob stream")
            sha.update(chunk)
            if capture:
                pieces.append(chunk)
            remaining -= len(chunk)
        if self.process.stdout.read(1) != b"\n":
            raise CommittedDatasetError("invalid Git batch record boundary")
        return sha.hexdigest(), size, b"".join(pieces) if capture else None


def _json(data: bytes, label: str) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise CommittedDatasetError(f"duplicate JSON key in {label}: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise CommittedDatasetError(f"non-finite JSON constant in {label}: {value}")

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                           parse_constant=invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CommittedDatasetError(f"invalid committed JSON: {label}") from exc
    if not isinstance(value, dict):
        raise CommittedDatasetError(f"committed {label} must be an object")
    return value


def audit_committed_dataset(dataset: str, *, ref: str = "HEAD", repo: str | Path = ".") -> dict[str, Any]:
    """Return a Git-only custody report plus per-file immutable blob identities.

    Ordinary custody failures return ``verified=False`` with diagnostic lists.
    Malformed inventories, unsafe paths and unresolvable refs raise
    CommittedDatasetError. No local dataset materialization is required.
    """
    dataset = _path(dataset, "dataset")
    if len(PurePosixPath(dataset).parts) != 2 or not dataset.startswith("datasets/"):
        raise CommittedDatasetError("dataset must be datasets/ID")
    if not isinstance(ref, str) or not ref or "\x00" in ref:
        raise CommittedDatasetError("ref must be nonempty")
    commit = _git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
        raise CommittedDatasetError("ref did not resolve to one immutable commit")
    tree_bytes = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", dataset)
    tree = {}
    for row in tree_bytes.split(b"\0"):
        if not row:
            continue
        try:
            info, encoded_path = row.split(b"\t", 1)
            mode, kind, oid = info.decode("ascii").split()
            path = encoded_path.decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise CommittedDatasetError("unreadable committed tree entry") from exc
        if not path.startswith(dataset + "/"):
            raise CommittedDatasetError("Git path result escaped the requested dataset")
        relative = _path(path[len(dataset) + 1:], "committed file")
        tree[relative] = {"mode": mode, "kind": kind, "git_blob": oid}
    if INVENTORY not in tree:
        raise CommittedDatasetError(f"committed inventory missing at {commit}:{dataset}/{INVENTORY}")
    if tree[INVENTORY]["mode"] not in REGULAR_MODES or tree[INVENTORY]["kind"] != "blob":
        raise CommittedDatasetError("committed inventory is not a regular file")
    missing, mismatches, modes, metadata_errors = [], [], [], []
    files, metadata, expected = {}, {}, {}
    with _Blobs(repo) as blobs:
        inventory_hash, inventory_size, inventory_bytes = blobs.read(tree[INVENTORY]["git_blob"], capture=True)
        try:
            inventory_text = inventory_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CommittedDatasetError("committed inventory is not UTF-8") from exc
        for line_number, line in enumerate(inventory_text.splitlines(), 1):
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            if not match:
                raise CommittedDatasetError(f"malformed committed inventory line {line_number}")
            sha, relative = match.groups()
            relative = _path(relative, "inventory entry")
            if relative == INVENTORY or relative in expected:
                raise CommittedDatasetError(f"self-reference or duplicate inventory entry: {relative}")
            expected[relative] = sha
        for relative, expected_sha in expected.items():
            entry = tree.get(relative)
            if entry is None:
                missing.append(relative)
                continue
            if entry["mode"] not in REGULAR_MODES or entry["kind"] != "blob":
                modes.append({"path": relative, **entry})
                continue
            sha, size, data = blobs.read(entry["git_blob"], capture=relative in REQUIRED)
            files[relative] = {"sha256": sha, "expected_sha256": expected_sha,
                               "git_blob": entry["git_blob"], "bytes": size, "mode": entry["mode"]}
            if sha != expected_sha:
                mismatches.append({"path": relative, "expected_sha256": expected_sha,
                                   "actual_sha256": sha, "git_blob": entry["git_blob"]})
            if data is not None:
                metadata[relative] = data
    unlisted = sorted(set(tree) - set(expected) - {INVENTORY})
    for relative in REQUIRED:
        if relative not in expected:
            metadata_errors.append(f"required file is absent from the committed inventory: {relative}")
        if relative not in metadata:
            metadata_errors.append(f"required regular committed file is unavailable: {relative}")
    if "README.md" in metadata and not metadata["README.md"].strip():
        metadata_errors.append("committed README.md is empty")
    for relative, schema_name in (("manifest.json", "society-dataset-v1"),
                                  ("provenance/source-artifacts.json", "society-source-artifacts-v1")):
        if relative not in metadata:
            continue
        try:
            value = _json(metadata[relative], relative)
            if value.get("schema") != schema_name:
                metadata_errors.append(f"unsupported schema in committed {relative}")
            if relative == "manifest.json" and value.get("dataset_id") != dataset.split("/")[1]:
                metadata_errors.append("committed manifest dataset_id disagrees with requested directory")
        except CommittedDatasetError as exc:
            metadata_errors.append(str(exc))
    return {
        "schema": "society-committed-dataset-verification-v1",
        "verified": not (missing or mismatches or unlisted or modes or metadata_errors),
        "requested_ref": ref, "commit": commit, "dataset": dataset,
        "inventory_path": INVENTORY, "inventory_sha256": inventory_hash,
        "inventory_git_blob": tree[INVENTORY]["git_blob"], "inventory_bytes": inventory_size,
        "inventory_entries": len(expected), "committed_files": len(tree),
        "hashed_files": len(files), "hashed_bytes": sum(row["bytes"] for row in files.values()),
        "files": files, "missing_files": sorted(missing), "hash_mismatches": mismatches,
        "unlisted_files": unlisted, "unsupported_file_modes": modes, "metadata_errors": metadata_errors,
        "worktree_dataset_files_read": False,
        "boundary": "Git custody verification only; scientific interpretation and world replay are separate checks.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Commit/ref to verify; resolved once before reading")
    parser.add_argument("--dataset", required=True, help="Repository-relative datasets/ID")
    args = parser.parse_args(argv)
    try:
        report = audit_committed_dataset(args.dataset, ref=args.ref)
    except (CommittedDatasetError, OSError) as exc:
        print(json.dumps({"verified": False, "dataset": args.dataset, "requested_ref": args.ref,
                          "error": str(exc), "worktree_dataset_files_read": False}, sort_keys=True))
        return 1
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, sort_keys=True))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
