"""Explicit logical-resident routing across the two already pinned families.

The alias ``mixed`` names a route configuration, not a newly admitted model.
Each family has one resident process. A single pool lock serializes native
tokenization and generation across families; no concurrent inference is implied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

from .inference import InferenceError, ResidentLlamaAdapter, ROOT, process_usage


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _copy(value: Any) -> Any:
    return json.loads(_canonical(value))


class ResidentRouteError(InferenceError):
    """An explicit actor route could not be established; no worker was used."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ResidentRouteError("duplicate JSON key in routing observation")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ResidentRouteError("nonfinite routing JSON: " + token)


class ResidentPoolAdapter:
    """One pinned worker per explicitly mapped family, with global serialization.

    ``resident_count`` is the declared worker count. Metadata reports actual
    started and currently live process counts separately. Complete child
    generation records retain their original meaning; only ``resident_route``
    is added to them. Aggregate RSS is sampled, not an instantaneous high-water
    mark, and summed RSS can double-count shared mapped pages.
    """

    def __init__(
        self, routes: dict[str, str], *, cache_dir: str | Path | None = None,
        log_dir: str | Path | None = None, threads: int = 4, context: int = 2048,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 120.0, startup_timeout_seconds: float = 120.0,
        batch_size: int = 128, ubatch_size: int = 128,
    ) -> None:
        if not isinstance(routes, dict) or not 1 <= len(routes) <= 32:
            raise ValueError("an explicit route map for 1..32 logical residents is required")
        for actor, family in routes.items():
            if not isinstance(actor, str) or not 1 <= len(actor) <= 96 or not actor.isascii() or not all(c.isalnum() or c in "_-" for c in actor):
                raise ValueError("route actor IDs must be bounded ASCII identifiers")
            if family not in ("lfm", "sprocket"):
                raise ValueError("routes admit only the existing pinned lfm and sprocket families")
        if type(context) is not int or context != 2048:
            raise ValueError("this mixed-resident configuration requires a common 2048-token context")
        self.model_id = "mixed"
        self.context, self.threads, self.slots = context, threads, 1
        self.cache_prompt = False
        self._json_schema = _copy(json_schema) if json_schema is not None else None
        self._routes = dict(sorted(routes.items()))
        self._route_sha256 = hashlib.sha256(_canonical(self._routes).encode()).hexdigest()
        self._families = tuple(sorted(set(self._routes.values())))
        self.cache_dir = cache_dir
        self.log_dir = Path(log_dir or ROOT / "results/society-resident-pool")
        self._worker_options = dict(cache_dir=cache_dir, threads=threads, context=context,
                                    slots=1, cache_prompt=False, json_schema=self.json_schema,
                                    timeout_seconds=timeout_seconds,
                                    startup_timeout_seconds=startup_timeout_seconds,
                                    batch_size=batch_size, ubatch_size=ubatch_size)
        # Constructors validate settings without reading model bytes or spawning
        # processes. Exactly these workers are used for the first start.
        self._workers: dict[str, ResidentLlamaAdapter] = {
            family: ResidentLlamaAdapter(family, log_dir=self.log_dir / family,
                                         **self._worker_options) for family in self._families}
        self._started_families: set[str] = set()
        self._started = False
        self._has_started = False
        self._lock = threading.RLock()
        self._calls = 0
        self._raised_calls = 0
        self._lifecycle_events = 0
        self._last_aggregate_usage: dict[str, Any] | None = None

    @property
    def resident_count(self) -> int:
        return len(self._families)

    @property
    def routes(self) -> dict[str, str]:
        return dict(self._routes)

    @property
    def json_schema(self) -> dict[str, Any] | None:
        return _copy(self._json_schema) if self._json_schema is not None else None

    def _usage(self) -> dict[str, Any]:
        workers = {}
        for family, worker in self._workers.items():
            process = worker.process
            pid = process.pid if process is not None else None
            returncode = process.poll() if process is not None else None
            usage = process_usage(pid) if pid is not None else {
                "pid": None, "rss_bytes": None, "pss_bytes": None,
                "peak_rss_bytes": None, "cpu_seconds": None,
            }
            workers[family] = {"usage": usage, "returncode": returncode,
                               "alive": process is not None and returncode is None}
        rss = [w["usage"].get("rss_bytes") for w in workers.values()]
        pss = [w["usage"].get("pss_bytes") for w in workers.values()]
        complete = len(workers) == self.resident_count
        rss_complete = complete and all(type(v) is int for v in rss)
        pss_complete = complete and all(type(v) is int for v in pss)
        return {
            "schema": "society-resident-pool-usage-v1", "workers": workers,
            "declared_resident_count": self.resident_count,
            "started_process_count": sum(w.process is not None for w in self._workers.values()),
            "qualified_worker_count": len(self._started_families),
            "live_process_count": sum(w["alive"] for w in workers.values()),
            "aggregate_rss_bytes": sum(rss) if rss_complete else None,
            "aggregate_pss_bytes": sum(pss) if pss_complete else None,
            "rss_measurement_complete": rss_complete, "pss_measurement_complete": pss_complete,
            "rss_note": "Summed sampled resident RSS, not per-agent memory or a simultaneous peak; shared pages may be counted twice.",
        }

    @property
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            workers = {family: worker.metadata for family, worker in self._workers.items()}
            usage = self._usage()
            return _copy({
                "backend": "local_pinned_llama_cpp_pool", "model_id": self.model_id,
                "model": {"id": "mixed", "kind": "explicit_routing_configuration",
                          "families": {k: v.get("model") for k, v in workers.items()}},
                "family_workers": workers, "routes": self._routes,
                "routes_sha256": self._route_sha256, "declared_families": list(self._families),
                "resident_count": self.resident_count,
                "resident_processes": usage["live_process_count"],
                "started_process_count": usage["started_process_count"],
                "qualified_worker_count": len(self._started_families),
                "logical_resident_count": len(self._routes),
                "context_tokens_per_slot": self.context, "threads": self.threads,
                "threads_per_worker": self.threads,
                "maximum_simultaneous_generation_requests": 1,
                "slots": 1, "cache_prompt": False, "json_schema": self.json_schema,
                "grammar_constrained": self.json_schema is not None,
                "scheduling": "one_global_serial_lock_across_pinned_family_workers",
                "generation_state_policy": "complete_explicit_prompt_per_request",
                "routing_source": "exact final user JSON current_observation.agent.id",
                "unknown_actor_policy": "reject_without_fallback",
                "logical_agents_independent_of_process_count": True,
                "aggregate_worker_usage": usage, "completed_pool_calls": self._calls,
                "raised_pool_calls": self._raised_calls,
            })

    def _record_lifecycle(self, kind: str, **fields: Any) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lifecycle_events += 1
        row = {"schema": "society-resident-pool-lifecycle-v1", "event": kind,
               "event_index": self._lifecycle_events,
               "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "routes_sha256": self._route_sha256, **fields}
        with (self.log_dir / "resident-pool-lifecycle.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(_canonical(row) + "\n")

    def __enter__(self) -> "ResidentPoolAdapter":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise

    def start(self) -> "ResidentPoolAdapter":
        with self._lock:
            if self._started:
                return self
            if self._has_started:
                if any(w.process is not None and w.process.poll() is None for w in self._workers.values()):
                    raise InferenceError("cannot restart while a previous resident remains alive")
                self._workers = {
                    family: ResidentLlamaAdapter(family, log_dir=self.log_dir / family,
                                                 **self._worker_options) for family in self._families}
            self._has_started = True
            self._started_families = set()
            self._record_lifecycle("start_requested", routes=self._routes,
                                   declared_families=list(self._families))
            try:
                for family in self._families:
                    worker = self._workers[family]
                    worker.start()
                    self._started_families.add(family)
                self._started = True
                self._last_aggregate_usage = self._usage()
                self._record_lifecycle("started", metadata=self.metadata)
            except Exception as error:
                usage_before = self._usage()
                cleanup_errors = self._close_workers()
                self._record_lifecycle("startup_failed", error={"type": type(error).__name__, "message": str(error)},
                                       usage_before_cleanup=usage_before,
                                       cleanup_errors=cleanup_errors, metadata=self.metadata)
                raise
            return self

    def _close_workers(self) -> list[dict[str, str]]:
        failures = []
        for family, worker in reversed(list(self._workers.items())):
            try:
                worker.close()
            except Exception as error:
                failures.append({"family": family, "type": type(error).__name__, "message": str(error)})
        self._started = False
        return failures

    def close(self) -> None:
        with self._lock:
            if not self._started and not any(w.process is not None and w.process.poll() is None for w in self._workers.values()):
                return
            before = self._usage()
            failures = self._close_workers()
            self._record_lifecycle("closed", usage_before_cleanup=before,
                                   usage_after_cleanup=self._usage(), cleanup_errors=failures,
                                   child_metadata={k: w.metadata for k, w in self._workers.items()})
            if failures:
                raise InferenceError("resident pool cleanup failed: " + _canonical(failures))

    stop = close

    def _route(self, messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], str, str]:
        # Freeze the caller's exact message values before queuing, so a mutable
        # caller cannot select one worker then send another actor's prompt.
        if not isinstance(messages, list):
            raise ResidentRouteError("routing requires a list of messages")
        snapshot = _copy(messages)
        if not snapshot or not isinstance(snapshot[-1], dict):
            raise ResidentRouteError("routing requires a final user JSON message")
        final = snapshot[-1]
        if final.get("role") != "user" or not isinstance(final.get("content"), str):
            raise ResidentRouteError("routing requires a final user JSON message")
        try:
            view = json.loads(final["content"], object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
            actor = view["current_observation"]["agent"]["id"]
        except (ValueError, TypeError, KeyError) as error:
            raise ResidentRouteError("missing or malformed current_observation.agent.id") from error
        if not isinstance(actor, str) or actor not in self._routes:
            raise ResidentRouteError("no explicit pinned-family route for actor " + repr(actor))
        return snapshot, actor, self._routes[actor]

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        snapshot, _actor, family = self._route(messages)
        with self._lock:
            if not self._started:
                raise InferenceError("resident pool not started")
            return self._workers[family].count_tokens(snapshot)

    def generate(
        self, messages: list[dict[str, str]], *, seed: int, max_tokens: int = 96,
        temperature: float = 0.7, top_p: float = 0.95,
        json_schema_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        snapshot, actor, family = self._route(messages)
        override = _copy(json_schema_override) if json_schema_override is not None else None
        queued_at = time.perf_counter()
        with self._lock:
            if not self._started:
                raise InferenceError("resident pool not started")
            queued = time.perf_counter() - queued_at
            before = self._usage()
            try:
                result = self._workers[family].generate(
                    snapshot, seed=seed, max_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, json_schema_override=override)
            except Exception as error:
                self._raised_calls += 1
                self._record_lifecycle("generate_raised", actor_id=actor, family=family,
                                       messages_sha256=hashlib.sha256(_canonical(snapshot).encode()).hexdigest(),
                                       error={"type": type(error).__name__, "message": str(error)},
                                       aggregate_usage_before=before, aggregate_usage_after=self._usage())
                raise
            after = self._usage()
            self._last_aggregate_usage = after
            self._calls += 1
            # A shallow record copy leaves every original child field intact.
            # The child itself already freezes native request and response data.
            routed = dict(result)
            routed["resident_route"] = {
                "schema": "society-resident-route-v1", "actor_id": actor,
                "family": family, "routes_sha256": self._route_sha256,
                "messages_sha256": hashlib.sha256(_canonical(snapshot).encode()).hexdigest(),
                "declared_resident_count": self.resident_count,
                "started_process_count": after["started_process_count"],
                "logical_resident_count": len(self._routes),
                "routing_preparation_seconds": queued_at - started,
                "pool_queue_seconds": queued,
                "pool_wall_seconds": time.perf_counter() - started,
                "aggregate_usage_before": before, "aggregate_usage_after": after,
                "scheduling": "globally_serial", "fallback_used": False,
            }
            return routed
