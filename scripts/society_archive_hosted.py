#!/usr/bin/env python3
"""Promote complete or interrupted hosted society work before runner teardown."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from society.archive import archive_runs, audit_archive
from society.records import write_hash_inventory, write_json, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    source = Path(args.results)
    dataset = Path(args.dataset)
    runs = sorted(p for p in source.glob("*") if p.is_dir() and (p / "run.json").exists())
    extra = [p for p in (source / "runtime-logs", source / "execution") if p.exists()]
    result = archive_runs(runs, dataset, extra_raw=extra, plan_files=[args.plan])
    write_json(dataset / "provenance/archival-source.json", source_identity(Path(__file__).resolve().parents[1]))
    # Derived replay remains optional if a lane failed before a first run; raw
    # startup logs and the empty-run manifest still survive with exact hashes.
    if runs:
        try:
            from society.observatory import render_observatory
            render_observatory([dataset / "raw/runs" / p.name for p in runs], dataset / "compiled/observatory.html")
        except Exception as exc:
            write_json(dataset / "compiled/observatory-error.json", {"error": f"{type(exc).__name__}: {exc}"})
    write_hash_inventory(dataset)
    print(result)
    print(audit_archive(dataset))


if __name__ == "__main__":
    main()
