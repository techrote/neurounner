"""Promote exact raw run bytes; derived summaries never replace failed sources."""
from __future__ import annotations
import os
import shutil
from pathlib import Path
from .records import (digest,file_digest,iter_records,read_json,utc_now,verify_hash_inventory,
                      write_hash_inventory,write_json)
from .runner import verify_run

def _copy_exact(source,dest):
    source,dest=Path(source),Path(dest)
    for item in sorted(source.rglob("*")):
        if not item.is_file():
            continue
        if item.is_symlink():
            raise ValueError("raw archive refuses symbolic links")
        target=dest/item.relative_to(source)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if file_digest(target)!=file_digest(item):
                raise ValueError("append-only archive collision: "+str(target))
        else:
            shutil.copyfile(item,target)

def archive_runs(runs,dataset_root, *, extra_raw=None, plan_files=None):
    root=Path(dataset_root)
    root.mkdir(parents=True,exist_ok=True)
    for source in runs:
        source=Path(source)
        if not (source/"run.json").exists():
            raise ValueError("run lacks immutable header: "+str(source))
        header=read_json(source/"run.json")
        run_id=header["run_id"]
        if not isinstance(run_id,str) or Path(run_id).name!=run_id or run_id in (".",".."):
            raise ValueError("unsafe run identity")
        _copy_exact(source,root/"raw/runs"/run_id)
    if extra_raw:
        for source in extra_raw:
            source=Path(source)
            if source.exists():
                _copy_exact(source,root/"raw/execution"/source.name)
    if plan_files:
        for source in plan_files:
            source=Path(source)
            target=root/"guides"/source.name
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and file_digest(target)!=file_digest(source):
                raise ValueError("immutable plan filename collision")
            if not target.exists():
                shutil.copyfile(source,target)
    rows=[]
    summaries={}
    for path in sorted((root/"raw/runs").glob("*")):
        if not path.is_dir() or not (path/"run.json").exists():
            continue
        header=read_json(path/"run.json")
        status=read_json(path/"run_status.json") if (path/"run_status.json").exists() else {"status":"interrupted_unfinalized"}
        try:
            integrity=verify_run(path)
        except Exception as exc:
            integrity={"verified":False,"error":f"{type(exc).__name__}: {exc}"}
        try:
            events=list(iter_records(path))
            count=len(events)
            model_turns=sum(e.get("source_kind")=="model" for e in events)
            actual_responses=sum(e.get("source_kind")=="model" and bool((e.get("generation") or {}).get("model_output_received")) for e in events)
        except Exception as exc:
            count=model_turns=actual_responses=None
            integrity["raw_read_error"]=f"{type(exc).__name__}: {exc}"
        row={"run_id":header["run_id"],"path":path.relative_to(root).as_posix(),
             "phase":header.get("phase"),"source_kind":header.get("source_kind"),
             "scenario_id":header.get("scenario_id"),"configuration":header.get("configuration"),
             "population":header.get("population"),"planned_rounds":header.get("rounds"),
             "status":status,"integrity":integrity,"events":count,"model_turns":model_turns,
             "actual_model_responses":actual_responses,
             "source":header.get("source"),"model":header.get("model"),"seed":header.get("seed"),
             "run_header_sha256":file_digest(path/"run.json")}
        rows.append(row)
        if (path/"summary.json").exists():
            summaries[header["run_id"]]=read_json(path/"summary.json")
    manifest={"schema":"society-dataset-v1","dataset_id":root.name,"updated_at":utc_now(),
        "disposition":"Experimental research / Draft / HOLD","raw_immutable":True,
        "actions_artifacts_are_staging_only":True,"runs":rows,
        "model_responses":sum(r["actual_model_responses"] or 0 for r in rows),
        "verified_runs":sum(bool(r["integrity"].get("verified")) for r in rows),
        "training":False,"paid_inference":False,"protected_holdouts":False}
    write_json(root/"manifest.json",manifest)
    write_json(root/"compiled/summaries.json",summaries)
    sources={"schema":"society-source-artifacts-v1","archive_created_at":utc_now(),
        "source_commits":sorted({r["source"]["git_commit"] for r in rows if r.get("source") and r["source"].get("git_commit")}),
        "runs":[{"run_id":r["run_id"],"header_sha256":r["run_header_sha256"],
                 "source_sha256":(r.get("source") or {}).get("source_sha256")} for r in rows],
        "actions":{k:os.environ[k] for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_SHA","GITHUB_JOB","GITHUB_REPOSITORY") if k in os.environ},
        "artifact_policy":"Exact source records are committed in this dataset. Any Actions artifact is additional staging.",
        "original_execution_boundary":"The initial cloud workspace went offline before a society rollout; newly hosted runs have independent source and run identities."}
    write_json(root/"provenance/source-artifacts.json",sources)
    lines=["# "+root.name,"","Experimental research / Draft / HOLD.","",
        "This archive retains exact society prompts, raw responses (including failures), native request/response bodies,",
        "model/runtime identities, seeds, contextual memory selections, validated actions and deterministic world transitions.",
        "Scripted controls are explicitly human-authored and are never included in model-response counts.","",
        "Raw files are append-only. Summaries and metrics are derived. Missing or failed integrity checks remain recorded;",
        "a file inventory verifies bytes, while run replay separately verifies transitions.","",
        "| Run | Source | Scenario | Profile | Residents | Status | Model responses |",
        "|---|---|---|---|---:|---|---:|"]
    for r in rows:
        lines.append(f"| {r['run_id']} | {r['source_kind']} | {r['scenario_id']} | {r['configuration']} | {r['population']} | {r['status']['status']} | {r['actual_model_responses']} |")
    lines += ["","## Reproduction","",
        "Use the exact source commit and hashes in each run header. Bootstrap the existing pinned CPU models with",
        "scripts/bootstrap.sh, then use python -m society run/campaign. To verify without inference:",
        "python -m society audit-archive DATASET. To view: python -m society observatory RUN_DIR... --out society.html.","",
        "Three main cognitive profiles are composite scaffolding comparisons. Memory-disabled and identity-neutral",
        "cohorts are separately identified. Mechanical validity, natural stopping and goal progress are different outcomes.",
        "Resource telemetry describes the recorded host; logical residents do not imply simultaneous model execution.",
        "No population admission, training effectiveness or consciousness inference follows from these records.",""]
    (root/"README.md").write_text("\n".join(lines),encoding="utf-8")
    inventory=write_hash_inventory(root)
    return {"dataset":str(root),"runs":len(rows),"model_responses":manifest["model_responses"],
            "verified_runs":manifest["verified_runs"],**inventory}

def audit_archive(dataset_root):
    root=Path(dataset_root)
    inventory=verify_hash_inventory(root)
    manifest=read_json(root/"manifest.json")
    checked=[]
    for row in manifest["runs"]:
        if row["integrity"].get("verified"):
            checked.append({"run_id":row["run_id"],**verify_run(root/row["path"])})
    return {"inventory":inventory,"verified_runs":checked,
            "retained_unverified_runs":[r["run_id"] for r in manifest["runs"] if not r["integrity"].get("verified")]}
