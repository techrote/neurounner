"""Append-only, hash-bound records and dataset custody (standard library only)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ZERO_HASH = "0" * 64


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_digest(path: str | Path) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: str | Path, value: Any, *, exclusive: bool = False) -> None:
    """Atomic derived/checkpoint write; immutable headers can require exclusivity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                      allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return
    fd, name = tempfile.mkstemp(prefix=".society-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path: str | Path) -> Any:
    return strict_json_loads(Path(path).read_text(encoding="utf-8"))


def _unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON field: {key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value: {value}")


def strict_json_loads(text: str) -> Any:
    """Reject ambiguous encodings before hashes or scientific custody checks."""
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


class ShardedWriter:
    """Bounded JSONL shards; old bytes are never reopened for replacement."""

    def __init__(self, directory: str | Path, prefix: str = "events",
                 max_bytes: int = 1024 * 1024, *, resume: bool = False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_bytes = max_bytes
        existing = sorted(self.directory.glob(f"{prefix}-*.jsonl"))
        if existing and not resume:
            raise FileExistsError(f"refusing to replace existing {prefix} records")
        self.index = len(existing)
        self.stream = None
        self.size = 0

    def append(self, record: dict) -> None:
        data = canonical_bytes(record) + b"\n"
        if self.stream is None or (self.size and self.size + len(data) > self.max_bytes):
            if self.stream is not None:
                self.stream.close()
            self.index += 1
            path = self.directory / f"{self.prefix}-{self.index:05d}.jsonl"
            self.stream = path.open("xb")
            self.size = 0
        self.stream.write(data)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.size += len(data)

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class EventWriter(ShardedWriter):
    def __init__(self, directory: str | Path, run_id: str, header_sha256: str,
                 *, resume: bool = False):
        super().__init__(directory, "events", resume=resume)
        self.run_id = run_id
        self.header_sha256 = header_sha256
        self.last_hash = ZERO_HASH
        self.count = 0
        if resume:
            prior = list(iter_records(directory))
            verify_chain(prior, run_id=run_id, header_sha256=header_sha256)
            if prior:
                self.count = len(prior)
                self.last_hash = prior[-1]["record_sha256"]

    def append(self, record: dict) -> dict:
        record = dict(record)
        for reserved in ("record_sha256", "previous_record_sha256", "run_id",
                         "event_index", "run_header_sha256"):
            if reserved in record:
                raise ValueError(f"event caller supplied reserved field {reserved}")
        record.update(run_id=self.run_id, event_index=self.count + 1,
                      run_header_sha256=self.header_sha256,
                      previous_record_sha256=self.last_hash)
        record["record_sha256"] = digest(record)
        super().append(record)
        self.last_hash = record["record_sha256"]
        self.count += 1
        return record


class JournalWriter(ShardedWriter):
    """Hash-bind requests before inference and responses before world execution.

    This is a separately versioned chain: legacy request shards remain unchanged.
    Applied event records additionally bind the two corresponding journal hashes.
    """

    def __init__(self, directory: str | Path, run_id: str, header_sha256: str):
        super().__init__(directory, "requests")
        self.run_id = run_id
        self.header_sha256 = header_sha256
        self.count = 0
        self.last_hash = ZERO_HASH

    def append(self, record: dict) -> dict:
        record = dict(record)
        for key in ("record_sha256", "previous_record_sha256", "run_id",
                    "journal_index", "run_header_sha256"):
            if key in record:
                raise ValueError(f"journal caller supplied reserved field {key}")
        record.update(run_id=self.run_id, journal_index=self.count + 1,
                      run_header_sha256=self.header_sha256,
                      previous_record_sha256=self.last_hash)
        record["record_sha256"] = digest(record)
        super().append(record)
        self.count += 1
        self.last_hash = record["record_sha256"]
        return record


def verify_journal_chain(records: Iterable[dict], *, run_id: str,
                         header_sha256: str) -> dict:
    previous = ZERO_HASH
    count = 0
    for count, record in enumerate(records, 1):
        if record.get("run_id") != run_id or record.get("journal_index") != count:
            raise ValueError(f"journal identity mismatch at record {count}")
        if record.get("run_header_sha256") != header_sha256:
            raise ValueError(f"journal header binding mismatch at record {count}")
        if record.get("previous_record_sha256") != previous:
            raise ValueError(f"broken journal chain at record {count}")
        payload = dict(record)
        claimed = payload.pop("record_sha256", None)
        if digest(payload) != claimed:
            raise ValueError(f"journal hash mismatch at record {count}")
        previous = claimed
    return {"records": count, "last_record_sha256": previous, "verified": True}


def iter_records(directory: str | Path, prefix: str = "events") -> Iterable[dict]:
    directory = Path(directory)
    paths = sorted(directory.glob(f"{prefix}-*.jsonl"))
    pattern = re.compile(rf"{re.escape(prefix)}-([0-9]{{5,}})\.jsonl\Z")
    if any(not pattern.fullmatch(path.name) for path in paths):
        raise ValueError(f"invalid {prefix} shard filename")
    if paths and [int(pattern.fullmatch(path.name).group(1)) for path in paths] != list(range(1, len(paths) + 1)):
        raise ValueError(f"non-contiguous {prefix} shard sequence")
    legacy = directory / f"{prefix}.jsonl"
    if legacy.exists():
        if paths:
            raise ValueError(f"ambiguous legacy and sharded {prefix} records")
        paths = [legacy]
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"incomplete record at {path.name}:{line_number}")
                if not line.strip():
                    raise ValueError(f"empty record at {path.name}:{line_number}")
                record = strict_json_loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be a JSON object")
                yield record


def verify_chain(records: Iterable[dict], *, run_id: str,
                 header_sha256: str) -> dict:
    previous = ZERO_HASH
    count = 0
    for count, record in enumerate(records, 1):
        if record.get("run_id") != run_id or record.get("event_index") != count:
            raise ValueError(f"run/event identity mismatch at record {count}")
        if record.get("run_header_sha256") != header_sha256:
            raise ValueError(f"header binding mismatch at record {count}")
        if record.get("previous_record_sha256") != previous:
            raise ValueError(f"broken record chain at record {count}")
        payload = dict(record)
        claimed = payload.pop("record_sha256", None)
        actual = digest(payload)
        if actual != claimed:
            raise ValueError(f"record hash mismatch at record {count}")
        previous = actual
    return {"records": count, "last_record_sha256": previous, "verified": True}


def source_identity(root: str | Path) -> dict:
    """Bind executed Python/scenarios/settings, including uncommitted pilot code."""
    root = Path(root).resolve()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain", "--",
                                          "society", "experiments/society-001", "experiments/society-002", "config"],
                                         cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit, status = None, "git metadata unavailable"
    paths = sorted((root / "society").rglob("*.py"))
    paths += [root / "config/pins.env", root / "config/candidates.json"]
    paths += sorted((root / "experiments/society-001").glob("*.json"))
    paths += sorted((root / "experiments/society-002").glob("*.json"))
    hashes = {p.relative_to(root).as_posix(): file_digest(p) for p in paths if p.is_file()}
    return {"git_commit": commit, "working_tree_status": status,
            "files": hashes, "source_sha256": digest(hashes)}


def host_identity() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "python": sys.version, "logical_cpus": os.cpu_count()}
    try:
        info["cpu_affinity_count"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    try:
        cpu = Path("/proc/cpuinfo").read_text()
        info["cpu_model"] = next(line.split(":", 1)[1].strip() for line in cpu.splitlines()
                                 if line.startswith("model name"))
        info["memory_total_kib"] = int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1])
    except (OSError, StopIteration, ValueError):
        pass
    for name in ("cpu.max", "memory.max"):
        path = Path("/sys/fs/cgroup") / name
        if path.exists():
            info[f"cgroup_{name.replace('.', '_')}"] = path.read_text().strip()
    for name in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA", "GITHUB_JOB", "RUNNER_OS", "RUNNER_ARCH"):
        if name in os.environ:
            info[name.lower()] = os.environ[name]
    return info


def write_hash_inventory(root: str | Path) -> dict:
    root = Path(root)
    inventory = root / "provenance/hashes.sha256"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p != inventory)
    lines = [f"{file_digest(p)}  {p.relative_to(root).as_posix()}\n" for p in files]
    inventory.write_text("".join(lines), encoding="utf-8", newline="\n")
    return {"files": len(files), "inventory_sha256": file_digest(inventory)}


def verify_hash_inventory(root: str | Path) -> dict:
    root = Path(root).resolve()
    inventory = root / "provenance/hashes.sha256"
    seen = set()
    for line in inventory.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or relative in seen or path == inventory:
            raise ValueError("unsafe or duplicate hash inventory path")
        if file_digest(path) != expected:
            raise ValueError(f"archive checksum mismatch: {relative}")
        seen.add(relative)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p != inventory}
    if actual != seen:
        raise ValueError(f"archive inventory incomplete: {sorted(actual ^ seen)}")
    return {"files": len(seen), "verified": True,
            "inventory_sha256": file_digest(inventory)}
