#!/usr/bin/env python3
"""Verify a lossless SOCIETY-002 transfer and publish only new evidence files.

No inference, training, network operation, credential handling or historical
dataset replacement occurs here. Every destination file is hash-checked before
the complete new dataset inventory and deterministic world replay are audited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.archive import audit_archive
from society.records import file_digest, read_json, write_json

MAX_COMPRESSED_BYTES = 512 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_MEMBERS = 65536
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_EXTENDED_HEADER_BYTES = 64 * 1024


def bounded_integer(value, name, maximum, *, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid bounded {name}")
    return value


def no_redirected_path(path: Path):
    """Check the supplied spelling before resolve can erase a link component."""
    supplied = path if path.is_absolute() else Path.cwd() / path
    for item in (supplied, *supplied.parents):
        if item.is_symlink():
            raise ValueError("destination is redirected through a symbolic link")
    return supplied.resolve()


def copy_exact(source, output, size):
    remaining = size
    hasher = hashlib.sha256()
    while remaining:
        block = source.read(min(1024 * 1024, remaining))
        if not block:
            raise ValueError("truncated transfer member")
        output.write(block)
        hasher.update(block)
        remaining -= len(block)
    if source.read(1):
        raise ValueError("transfer member grew beyond its declared bound")
    return hasher.hexdigest()


class BoundedTarInfo(tarfile.TarInfo):
    """Bound extended headers before tarfile reads their body into memory."""

    def _proc_member(self, archive):
        archive._society_headers = getattr(archive, "_society_headers", 0) + 1
        if archive._society_headers > 3 * MAX_MEMBERS + 16:
            raise ValueError("archive header count exceeds transfer ceiling")
        bounded_integer(self.size, "tar member size", MAX_UNCOMPRESSED_BYTES)
        extended = self.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                                 tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK)
        if extended and self.size > MAX_EXTENDED_HEADER_BYTES:
            raise ValueError("extended tar header exceeds transfer ceiling")
        if not extended and self.type not in (tarfile.REGTYPE, tarfile.AREGTYPE):
            raise ValueError("only regular evidence files are accepted")
        header_bytes = 512 + (((self.size + 511) // 512) * 512 if extended else 0)
        archive._society_header_bytes = getattr(archive, "_society_header_bytes", 0) + header_bytes
        if archive._society_header_bytes > MAX_HEADER_BYTES:
            raise ValueError("archive header bytes exceed transfer ceiling")
        if extended:
            archive._society_extended_depth = getattr(archive, "_society_extended_depth", 0) + 1
            if archive._society_extended_depth > 8:
                raise ValueError("too many nested extended tar headers")
        try:
            return super()._proc_member(archive)
        finally:
            if extended:
                archive._society_extended_depth -= 1


def tracked_head_preflight(destination: Path, stage: Path, seen: set[str], datasets: list[str]):
    """Compare Git blob identities without fetching sparse, absent file bytes.

    hash-object is read-only without -w and --no-filters hashes exact bytes.
    This also refuses an incomplete replacement of an existing dataset.
    """
    empty = {"head": None, "files": {}}
    if not destination.is_dir():
        return empty
    probe = subprocess.run(["git", "-C", str(destination), "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True)
    if probe.returncode:
        return empty
    repository = Path(probe.stdout.strip()).resolve()
    prefix = destination.relative_to(repository).as_posix()
    prefix = "" if prefix == "." else prefix + "/"
    revision = subprocess.run(["git", "-C", str(repository), "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True)
    if revision.returncode:
        return empty
    head = revision.stdout.strip()
    paths = [prefix + "datasets/" + name for name in datasets]
    tree = subprocess.run(["git", "-C", str(repository), "ls-tree", "-r", "-z", head, "--", *paths],
                          check=True, capture_output=True).stdout
    tracked = {}
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        description, raw_path = entry.split(b"\t", 1)
        mode, kind, blob = description.decode("ascii").split()
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("tracked dataset contains a non-regular path")
        path = raw_path.decode("utf-8")
        if not path.startswith(prefix):
            raise ValueError("tracked path escaped the selected destination")
        relative = path[len(prefix):]
        if relative not in seen:
            raise FileExistsError("incoming dataset omits previously archived evidence: " + relative)
        incoming_blob = subprocess.run(["git", "-C", str(repository), "hash-object", "--no-filters", "--", str(stage / relative)],
                                       check=True, capture_output=True, text=True).stdout.strip()
        if incoming_blob != blob:
            raise FileExistsError("incoming bytes differ from tracked archived evidence: " + relative)
        tracked[relative] = mode
    return {"head": head, "files": tracked}


def import_bundle(manifest_path: Path, destination: Path):
    manifest = read_json(manifest_path)
    if manifest.get("schema") != "society-002-lossless-transfer-v1":
        raise ValueError("unsupported transfer schema")
    datasets = manifest.get("dataset_ids")
    if (not isinstance(datasets, list) or not datasets
            or any(not isinstance(name, str) or not re.fullmatch(r"society-002-[a-z0-9-]+", name) for name in datasets)
            or len(datasets) != len(set(datasets))):
        raise ValueError("transfer must name only new SOCIETY-002 dataset identities")
    parts = manifest.get("parts")
    if not isinstance(parts, list) or not parts or len(parts) > 2048:
        raise ValueError("invalid bounded transfer part list")
    destination = no_redirected_path(destination)
    member_count = bounded_integer(manifest.get("members"), "member count", MAX_MEMBERS, minimum=1)
    declared_uncompressed = bounded_integer(manifest.get("uncompressed_bytes"), "uncompressed size", MAX_UNCOMPRESSED_BYTES)
    declared_compressed = bounded_integer(manifest.get("archive_bytes"), "compressed size", MAX_COMPRESSED_BYTES, minimum=1)
    if not isinstance(manifest.get("archive_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", manifest["archive_sha256"]):
        raise ValueError("invalid archive digest")
    part_total = 0
    for number, part in enumerate(parts):
        if not isinstance(part, dict) or part.get("name") != f"part-{number:05d}.bin":
            raise ValueError("non-contiguous or unsafe transfer part name")
        part_total += bounded_integer(part.get("bytes"), "part size", MAX_COMPRESSED_BYTES)
        if part_total > MAX_COMPRESSED_BYTES:
            raise ValueError("compressed evidence exceeds the transfer ceiling")
        if not isinstance(part.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"]):
            raise ValueError("invalid transfer part digest")
    if part_total != declared_compressed:
        raise ValueError("part sizes differ from the declared archive size")
    manifest_root = manifest_path.resolve().parent
    with tempfile.TemporaryDirectory(prefix="society-transfer-") as temporary:
        package = Path(temporary) / "evidence.tar.gz"
        total = 0
        with package.open("xb") as output:
            for number, part in enumerate(parts):
                name = part.get("name")
                if name != f"part-{number:05d}.bin":
                    raise ValueError("non-contiguous or unsafe transfer part name")
                source = manifest_root / name
                if source.is_symlink() or not source.is_file() or source.stat().st_size != part["bytes"]:
                    raise ValueError("transfer part bytes differ")
                with source.open("rb") as stream:
                    actual_hash = copy_exact(stream, output, part["bytes"])
                if actual_hash != part["sha256"]:
                    raise ValueError("transfer part bytes differ")
                total += part["bytes"]
        if total != declared_compressed or file_digest(package) != manifest["archive_sha256"]:
            raise ValueError("assembled package differs from declared exact bytes")
        stage = Path(temporary) / "verified"
        stage.mkdir()
        seen = set()
        uncompressed = 0
        with tarfile.open(package, "r|gz", tarinfo=BoundedTarInfo) as archive:
            count = 0
            for member in archive:
                count += 1
                if count > member_count or count > MAX_MEMBERS:
                    raise ValueError("transfer member count exceeds declaration")
                name = PurePosixPath(member.name)
                if (not member.isfile() or member.sparse is not None or member.name in seen or name.is_absolute()
                        or ".." in name.parts or len(name.parts) < 3 or name.parts[0] != "datasets"
                        or name.parts[1] not in datasets or "\\" in member.name or ":" in member.name
                        or member.name != name.as_posix() or any(c in member.name for c in "\x00\r\n")
                        or len(member.name.encode("utf-8")) > 4096):
                    raise ValueError("unsafe or duplicate evidence archive member")
                seen.add(member.name)
                uncompressed += member.size
                if uncompressed > declared_uncompressed or uncompressed > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("uncompressed transfer exceeds declaration")
                target = stage.joinpath(*name.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as output:
                    copy_exact(source, output, member.size)
                if target.stat().st_size != member.size:
                    raise ValueError("truncated evidence archive member")
        if count != member_count:
            raise ValueError("transfer member count differs")
        if uncompressed != declared_uncompressed:
            raise ValueError("uncompressed transfer size differs")
        audits = {name: audit_archive(stage / "datasets" / name) for name in datasets}
        tracked = tracked_head_preflight(destination, stage, seen, datasets)
        # Preflight every conflict before copying any byte into the repository.
        for relative in sorted(seen):
            target = destination / relative
            no_redirected_path(target)
            if any(parent.exists() and not parent.is_dir() for parent in target.parents):
                raise FileExistsError("destination parent is not a directory: " + relative)
            if target.exists() and not target.is_file():
                raise FileExistsError("destination file conflicts with a directory: " + relative)
            if target.exists() and file_digest(target) != file_digest(stage / relative):
                raise FileExistsError("refusing to replace previously archived evidence: " + relative)
        copied_count = 0
        for relative in sorted(seen):
            target = destination / relative
            no_redirected_path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with (stage / relative).open("rb") as source, target.open("xb") as output:
                    copy_exact(source, output, (stage / relative).stat().st_size)
                if tracked["files"].get(relative) == "100755":
                    target.chmod(0o755)
                copied_count += 1
        installed = {name: audit_archive(destination / "datasets" / name) for name in datasets}
        return {"schema": "society-002-import-receipt-v1", "manifest_sha256": file_digest(manifest_path),
                "package_sha256": manifest["archive_sha256"], "dataset_ids": datasets,
                "copied_files": copied_count, "verified_files": len(seen),
                "retained_existing_files": len(seen) - copied_count, "uncompressed_bytes": uncompressed,
                "tracked_head": tracked["head"], "tracked_files_verified": len(tracked["files"]),
                "staged_audits": audits, "installed_audits": installed,
                "model_calls": 0, "historical_files_replaced": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=ROOT)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = import_bundle(args.manifest, args.destination)
    write_json(args.receipt, result, exclusive=True)
    print(json.dumps({key: result[key] for key in ("dataset_ids", "copied_files", "package_sha256", "model_calls")}, sort_keys=True))
