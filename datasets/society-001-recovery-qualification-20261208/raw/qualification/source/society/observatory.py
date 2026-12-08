"""Build a self-contained, offline society replay and comparison observatory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from .metrics import compute_metrics


def _load_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_run(directory: str | Path) -> dict:
    """Read one original run directory; preserve raw file text for exact export.

    JSONL shards are read in lexical filename order. Malformed archive lines are
    errors rather than silently omitted records. Mixed sharded/unsharded logs
    are refused to prevent accidentally counting duplicated generations.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"run directory does not exist: {root}")
    single = root / "events.jsonl"
    shards = sorted(root.glob("events-*.jsonl"))
    if single.exists() and shards:
        raise ValueError(f"ambiguous event logs (single plus shards): {root}")
    event_paths = [single] if single.exists() else shards
    metadata = _load_json(root / "run.json")
    initial = _load_json(root / "initial_state.json")
    if not isinstance(metadata, dict) or not isinstance(initial, dict):
        raise ValueError(f"run.json and initial_state.json are required objects: {root}")
    events = []
    originals = {}
    digests = {}
    for path in event_paths:
        raw = path.read_bytes()
        originals[path.name] = raw.decode("utf-8")
        digests[path.name] = hashlib.sha256(raw).hexdigest()
        for number, line in enumerate(originals[path.name].splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"malformed event at {path.name}:{number}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"event is not an object at {path.name}:{number}")
            events.append(event)
    previous_index = -1
    for event in events:
        index = event.get("event_index")
        if not isinstance(index, int) or isinstance(index, bool) or index <= previous_index:
            raise ValueError("event_index must be strictly increasing across all shards")
        if metadata.get("run_id") and event.get("run_id") != metadata["run_id"]:
            raise ValueError("event run_id does not match run.json")
        previous_index = index
    final = _load_json(root / "final_state.json")
    if not isinstance(final, dict):
        final = next((e["state_after"] for e in reversed(events) if isinstance(e.get("state_after"), dict)), initial)
    status = _load_json(root / "run_status.json", {"status": "unrecorded"})
    summary = _load_json(root / "summary.json")
    if not isinstance(summary, dict):
        summary = compute_metrics(events, initial, final, metadata)
    for name in ("run.json", "initial_state.json", "initial_memory.json", "final_state.json", "final_memory.json", "summary.json", "run_status.json"):
        path = root / name
        if path.exists():
            raw = path.read_bytes()
            originals[name] = raw.decode("utf-8")
            digests[name] = hashlib.sha256(raw).hexdigest()
    return {"metadata": metadata, "initial_state": initial, "final_state": final,
            "final_memory": _load_json(root / "final_memory.json", {}), "status": status,
            "events": events, "summary": summary, "source_directory": root.name,
            "file_sha256": digests, "raw_files": originals}


def discover_runs(paths: Iterable[str | Path]) -> list[Path]:
    """Accept individual run directories or an archive containing run.json files."""
    found = []
    seen = set()
    for value in paths:
        path = Path(value)
        candidates = [path] if (path / "run.json").is_file() else sorted(p.parent for p in path.rglob("run.json"))
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                found.append(candidate)
                seen.add(resolved)
    return found


def render_observatory(run_dirs: Iterable[str | Path] | str | Path, output_path: str | Path,
                       title: str = "NEUROUNNER · Society observatory") -> Path:
    """Render all runs as one standalone HTML file with no network dependency."""
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    paths = discover_runs(run_dirs)
    if not paths:
        raise ValueError("no run.json files found")
    payload = {"schema": "society-observatory-v1", "title": title,
               "runs": [load_run(path) for path in paths]}
    # Untrusted model text must never close the inert script data block. Every
    # displayed archive string is assigned using textContent in the viewer.
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    encoded = encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    template = Path(__file__).with_name("observatory.html").read_text(encoding="utf-8")
    if template.count("__SOCIETY_PAYLOAD__") != 1:
        raise RuntimeError("invalid observatory template")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__SOCIETY_PAYLOAD__", encoded), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run directories or dataset/archive roots")
    parser.add_argument("--out", required=True, help="Standalone HTML destination")
    args = parser.parse_args(argv)
    out = render_observatory(args.runs, args.out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
