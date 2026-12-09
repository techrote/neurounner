"""Pinned CPU llama.cpp residents for multiple logical society inhabitants.

One adapter owns one model process. Logical identities never own hidden model
state: every request provides the complete bounded prompt. The default shared
worker serialises requests, disables prompt caching, and does not constrain
generation grammar. Optional cache/grammar interventions are explicit metadata.
"""
from __future__ import annotations

import concurrent.futures
import collections
import base64
import hashlib
import http.client
import json
import math
import os
import platform
import socket
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = {"lfm": "LFM", "sprocket": "SPROCKET"}
# Declared limits read directly from the already admitted GGUF bytes. They
# bound positions per logical server slot, not total KV allocation across slots.
MODEL_CONTEXT_LIMITS = {"lfm": 128000, "sprocket": 2048}
CONTEXT_LIMIT_BY_MODEL_SHA = {
    "bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1": 128000,
    "edc2ac323a2513fa6f8e3e54adf120243de0f7a6b8cc11b349b3e6ad61494a09": 2048,
}


class InferenceError(RuntimeError):
    pass


class ProtocolError(InferenceError):
    def __init__(self, message: str, exchange: dict[str, Any], *, timed_out: bool = False,
                 preflight_context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.exchange = exchange
        self.timed_out = timed_out
        self.preflight_context = preflight_context or {}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _protocol_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate native JSON field: " + key)
        result[key] = value
    return result


def _protocol_constant(value: str) -> None:
    raise ValueError("non-finite native JSON value: " + value)


def _load_env(path: Path) -> dict[str, str]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            rows[key] = value
    return rows


def host_info() -> dict[str, Any]:
    result: dict[str, Any] = {
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "cpu_model": None, "memory_total_bytes": None,
        "memory_available_bytes": None, "memory_free_bytes": None, "memory_shared_bytes": None,
    }
    try:
        result["cpu_affinity_count"] = len(os.sched_getaffinity(0))
    except AttributeError:
        result["cpu_affinity_count"] = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                result["cpu_model"] = line.split(":", 1)[1].strip()
                break
        memory_keys = {"MemTotal:": "memory_total_bytes", "MemAvailable:": "memory_available_bytes",
                       "MemFree:": "memory_free_bytes", "Shmem:": "memory_shared_bytes"}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key = line.split()[0]
            if key in memory_keys:
                result[memory_keys[key]] = int(line.split()[1]) * 1024
    except OSError:
        pass
    return result


def process_usage(pid: int) -> dict[str, Any]:
    result: dict[str, Any] = {"pid": pid, "rss_bytes": None, "peak_rss_bytes": None,
                             "pss_bytes": None, "cpu_seconds": None}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["rss_bytes"] = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                result["peak_rss_bytes"] = int(line.split()[1]) * 1024
        # comm may contain spaces; fields after the closing parenthesis begin
        # with state (field 3). utime/stime are fields 14 and 15.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        result["cpu_seconds"] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                result["pss_bytes"] = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError):
        pass
    return result


def _verify_runtime(archive: Path, executable: Path, expected_archive_sha: str) -> dict[str, Any]:
    """Verify actual executable and every adjacent runtime library, not a marker."""
    got = sha256_file(archive)
    if got != expected_archive_sha:
        raise InferenceError("pinned runtime archive checksum mismatch")
    rows = []
    with tarfile.open(archive, "r:gz") as bundle:
        by_name = {member.name: member for member in bundle.getmembers()}
        parent = executable.parent.name
        paths = [executable] + sorted(executable.parent.glob("*.so*"))
        seen = set()
        for path in paths:
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            member_name = parent + "/" + real.name
            member = by_name.get(member_name)
            if member is None or not member.isfile():
                raise InferenceError("runtime file absent from pinned archive: " + real.name)
            stream = bundle.extractfile(member)
            if stream is None:
                raise InferenceError("runtime member cannot be read")
            digest = hashlib.sha256()
            with stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            expected = digest.hexdigest()
            actual = sha256_file(real)
            if actual != expected:
                raise InferenceError("extracted runtime bytes mismatch: " + real.name)
            rows.append({"file": real.name, "sha256": actual, "bytes": real.stat().st_size})
    return {"archive_sha256": got, "executable_sha256": sha256_file(executable),
            "verified_files": rows, "actual_runtime_files_verified": True}


class ResidentLlamaAdapter:
    """Own a hash-verified pinned model and local-only CPU server lifecycle."""

    def __init__(
        self, model_id: str = "lfm", *, cache_dir: str | Path | None = None,
        log_dir: str | Path | None = None, threads: int = 4,
        context: int | None = None, slots: int = 1, cache_prompt: bool = False,
        timeout_seconds: float = 120.0, startup_timeout_seconds: float = 120.0,
        json_schema: dict[str, Any] | None = None,
        batch_size: int = 128, ubatch_size: int = 128,
        checkpoint_min_step: int | None = None, context_checkpoints: int | None = None,
    ) -> None:
        if model_id not in MODEL_KEYS:
            raise ValueError("only existing pinned lfm and sprocket candidates are supported")
        if context is None:
            context = min(4096, MODEL_CONTEXT_LIMITS[model_id])
        for name, value, maximum in (("threads", threads, 64), ("slots", slots, 32)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(name + " outside declared bounds")
        if type(context) is not int or not 256 <= context <= 32768:
            raise ValueError("context must be in 256..32768 tokens per slot")
        if context > MODEL_CONTEXT_LIMITS[model_id]:
            raise ValueError("context exceeds the pinned model's declared position limit")
        if not math.isfinite(timeout_seconds) or not 1 <= timeout_seconds <= 600:
            raise ValueError("request timeout outside 1..600 seconds")
        if not math.isfinite(startup_timeout_seconds) or not 1 <= startup_timeout_seconds <= 600:
            raise ValueError("startup timeout outside 1..600 seconds")
        if any(type(value) is not int or not 1 <= value <= 4096 for value in (batch_size, ubatch_size)) or ubatch_size > batch_size:
            raise ValueError("batch sizes must be integers in 1..4096 with ubatch <= batch")
        if checkpoint_min_step is not None and (type(checkpoint_min_step) is not int or not 0 <= checkpoint_min_step <= 32768):
            raise ValueError("checkpoint_min_step outside 0..32768")
        if context_checkpoints is not None and (type(context_checkpoints) is not int or not 0 <= context_checkpoints <= 32):
            raise ValueError("context_checkpoints outside 0..32")
        self.model_id = model_id
        self.cache_dir = Path(cache_dir or os.environ.get("NEURO_CACHE", ROOT / ".cache/neurounner"))
        self.log_dir = Path(log_dir or ROOT / "results/society-runtime")
        self.threads, self.context, self.slots = threads, context, slots
        self.batch_size, self.ubatch_size = batch_size, ubatch_size
        self.checkpoint_min_step, self.context_checkpoints = checkpoint_min_step, context_checkpoints
        self.cache_prompt = bool(cache_prompt)
        self.json_schema = json.loads(_canonical(json_schema)) if json_schema is not None else None
        self.timeout_seconds, self.startup_timeout_seconds = timeout_seconds, startup_timeout_seconds
        self.process: subprocess.Popen | None = None
        self.port: int | None = None
        self._log_handle = None
        self._lock = threading.BoundedSemaphore(slots)
        self._started = False
        self._metadata: dict[str, Any] = {}
        self._calls = 0
        self._failures = 0
        self._snapshot_lock = threading.Lock()
        self._active_calls = 0
        self._max_active_calls = 0
        self._prepared_cache: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(_canonical(self._metadata))

    @property
    def pid(self) -> int:
        if self.process is None:
            raise InferenceError("resident has not started")
        return self.process.pid

    def __enter__(self) -> "ResidentLlamaAdapter":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def start(self) -> "ResidentLlamaAdapter":
        if self._started:
            return self
        pins = _load_env(ROOT / "config/pins.env")
        paths = _load_env(self.cache_dir / "paths.env")
        prefix = MODEL_KEYS[self.model_id]
        model = Path(paths[prefix + "_MODEL"])
        executable = Path(paths["LLAMA_SERVER"])
        archive = self.cache_dir / "downloads" / pins["LLAMA_ARCHIVE"]
        started = time.perf_counter()
        actual_model_sha = sha256_file(model)
        if actual_model_sha != pins[prefix + "_SHA256"]:
            raise InferenceError("pinned model checksum mismatch")
        declared_context = CONTEXT_LIMIT_BY_MODEL_SHA.get(actual_model_sha)
        if declared_context != MODEL_CONTEXT_LIMITS[self.model_id]:
            raise InferenceError("model context limit has not been admitted for these exact bytes")
        runtime = _verify_runtime(archive, executable, pins["LLAMA_SHA256"])
        version = subprocess.run([str(executable), "--version"], capture_output=True,
                                 text=True, check=True, timeout=15)
        version_text = (version.stdout + version.stderr).strip()
        if pins["LLAMA_COMMIT"][:9] not in version_text:
            raise InferenceError("runtime version does not match pinned commit")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Port allocation is loopback-only. Binding is released immediately;
        # startup health and PID checks detect the uncommon bind race.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.log_path = self.log_dir / f"{self.model_id}-{self.port}-server.log"
        self._log_handle = self.log_path.open("x", encoding="utf-8")
        command = [
            str(executable), "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port),
            "--threads", str(self.threads), "--threads-batch", str(self.threads),
            "--ctx-size", str(self.context * self.slots), "--parallel", str(self.slots),
            "--batch-size", str(self.batch_size), "--ubatch-size", str(self.ubatch_size),
            "--gpu-layers", "0", "--offline", "--no-context-shift", "--cache-ram", "0",
            "--no-cache-idle-slots", "--cache-prompt" if self.cache_prompt else "--no-cache-prompt",
        ]
        if self.checkpoint_min_step is not None:
            command += ["--checkpoint-min-step", str(self.checkpoint_min_step)]
        if self.context_checkpoints is not None:
            command += ["--ctx-checkpoints", str(self.context_checkpoints)]
        startup_input = {"schema": "society-resident-startup-v1", "model_id": self.model_id,
                         "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "model_sha256": actual_model_sha, "runtime": runtime,
                         "model_declared_context_limit": declared_context,
                         "server_command": command, "host_before_start": host_info(),
                         "inference_source_sha256": sha256_file(Path(__file__)),
                         "pins_source_sha256": sha256_file(ROOT / "config/pins.env")}
        (self.log_dir / f"{self.model_id}-{self.port}-startup-input.json").write_text(
            json.dumps(startup_input, indent=2, sort_keys=True) + "\n")
        self.process = subprocess.Popen(command, stdout=self._log_handle,
                                        stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        deadline = time.monotonic() + self.startup_timeout_seconds
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise InferenceError("resident exited during startup with return code " +
                                         str(self.process.returncode) + "; see " + str(self.log_path))
                try:
                    exchange = self._http("/health", method="GET", timeout=1)
                    if exchange["status"] == 200:
                        break
                except (OSError, ValueError, InferenceError):
                    pass
                time.sleep(0.05)
            else:
                raise InferenceError("resident startup deadline exceeded")
            self._started = True
            self._prepared_cache.clear()
            props = self._http("/props", method="GET")
            self._metadata = {
                "backend": "local_pinned_llama_cpp", "model_id": self.model_id,
                "model": {"id": pins[prefix + "_REPO"], "revision": pins[prefix + "_REV"],
                          "artifact": pins[prefix + "_FILE"], "sha256": actual_model_sha,
                          "bytes": model.stat().st_size,
                          "declared_context_limit": declared_context,
                          "context_limit_source": "GGUF metadata tied to exact artifact SHA256"},
                "runtime": {"tag": pins["LLAMA_TAG"], "commit": pins["LLAMA_COMMIT"],
                            "version": version_text, **runtime},
                "resident_processes": 1, "logical_agents_independent_of_process_count": True,
                "scheduling": "shared_sequential" if self.slots == 1 else "shared_parallel_slots",
                "threads": self.threads, "slots": self.slots,
                "timeout_seconds": self.timeout_seconds,
                "startup_timeout_seconds": self.startup_timeout_seconds,
                "batch_size": self.batch_size, "ubatch_size": self.ubatch_size,
                "checkpoint_min_step": self.checkpoint_min_step,
                "context_checkpoints": self.context_checkpoints,
                "context_tokens_per_slot": self.context,
                "cache_prompt": self.cache_prompt,
                "grammar_constrained": self.json_schema is not None,
                "json_schema": self.json_schema,
                "generation_state_policy": "complete_explicit_prompt_per_request",
                "context_shift": False, "server_command": command,
                "startup_seconds_including_verification": time.perf_counter() - started,
                "usage_after_load": process_usage(self.pid), "host": host_info(),
                "server_props": props, "server_log": str(self.log_path),
            }
            (self.log_dir / f"{self.model_id}-{self.port}-startup-result.json").write_text(
                json.dumps({"complete": True, "metadata": self._metadata}, indent=2, sort_keys=True) + "\n")
            return self
        except BaseException as exc:
            failure = {"complete": False, "error": {"type": type(exc).__name__, "message": str(exc)},
                       "child_returncode_before_cleanup": self.process.poll(), "host_at_failure": host_info(),
                       "usage_at_failure": process_usage(self.pid),
                       "elapsed_seconds": time.perf_counter() - started}
            (self.log_dir / f"{self.model_id}-{self.port}-startup-result.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n")
            self._metadata["startup_failure"] = failure
            self.close()
            raise

    def close(self) -> None:
        returncode_before = self.process.poll() if self.process is not None else None
        termination_requested = False
        if self.process is not None and self.process.poll() is None:
            self._metadata["usage_before_shutdown"] = process_usage(self.process.pid)
            termination_requested = True
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        shutdown = {
            "schema": "society-resident-shutdown-v1",
            "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "child_returncode_before_cleanup": returncode_before,
            "termination_requested_by_adapter": termination_requested,
            "child_returncode_after_cleanup": self.process.poll() if self.process is not None else None,
            "last_observed_usage": self._metadata.get("last_observed_usage") or self._metadata.get("usage_before_shutdown"),
            "host_at_shutdown": host_info(),
            "completed_adapter_calls": self._calls, "failed_adapter_calls": self._failures,
        }
        self._metadata["shutdown"] = shutdown
        if hasattr(self, "log_path"):
            path = self.log_path.with_name(self.log_path.name.replace("-server.log", "-shutdown.json"))
            if not path.exists():
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(shutdown, handle, indent=2, sort_keys=True)
                    handle.write("\n")
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        self._started = False

    stop = close

    def _http(self, path: str, payload: dict[str, Any] | None = None, *,
              method: str = "POST", timeout: float | None = None) -> dict[str, Any]:
        body = _canonical(payload) if payload is not None else None
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}" + path,
            data=body.encode() if body is not None else None,
            headers={"Content-Type": "application/json"}, method=method,
        )
        started = time.perf_counter()
        status = None
        transport_error = None
        try:
            try:
                with urllib.request.urlopen(request, timeout=timeout or self.timeout_seconds) as response:
                    status = response.status
                    wire = response.read()
            except urllib.error.HTTPError as exc:
                status = exc.code
                wire = exc.read()
        except (OSError, http.client.HTTPException) as error:
            transport_error = error
            wire = error.partial if isinstance(error, http.client.IncompleteRead) else b""
        # Keep every byte before decoding. Replacement characters alone cannot
        # preserve an invalid UTF-8 server error or prove exactly what arrived.
        decoding_error = None
        try:
            raw = wire.decode("utf-8")
        except UnicodeDecodeError as error:
            raw = wire.decode("utf-8", errors="replace")
            decoding_error = str(error)
        result: dict[str, Any] = {
            "schema": "society-native-http-exchange-v2",
            "path": path, "method": method, "request_body": body,
            "status": status, "raw_response_body": raw,
            "request_body_sha256": hashlib.sha256(body.encode()).hexdigest() if body is not None else None,
            "request_body_bytes": len(body.encode()) if body is not None else 0,
            "raw_response_body_base64": base64.b64encode(wire).decode("ascii"),
            "raw_response_body_sha256": hashlib.sha256(wire).hexdigest(),
            "raw_response_body_bytes": len(wire), "utf8_decoding_error": decoding_error,
            "response_body_complete": transport_error is None,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if transport_error is not None:
            result["response"] = None
            result["transport_error"] = {"type": type(transport_error).__name__, "message": str(transport_error)}
            timed_out = isinstance(transport_error, (TimeoutError, socket.timeout)) or isinstance(
                getattr(transport_error, "reason", None), (TimeoutError, socket.timeout))
            raise ProtocolError("native HTTP transport failed: " + str(transport_error), result, timed_out=timed_out) from transport_error
        try:
            if decoding_error is not None:
                raise ValueError("native response is not valid UTF-8")
            result["response"] = json.loads(raw, object_pairs_hook=_protocol_object,
                                          parse_constant=_protocol_constant)
            # JSON's numeric exponent syntax can overflow a Python float; a
            # Unicode escape can likewise decode to an unpaired surrogate.
            _canonical(result["response"]).encode("utf-8")
        except (ValueError, RecursionError, UnicodeEncodeError) as error:
            result["response"] = None
            result["json_decoding_error"] = str(error)
        return result

    @staticmethod
    def _check_messages(messages: list[dict[str, str]]) -> None:
        if not isinstance(messages, list) or not 1 <= len(messages) <= 16:
            raise ValueError("bounded message list required")
        for row in messages:
            if not isinstance(row, dict) or set(row) != {"role", "content"}:
                raise ValueError("message requires role and content only")
            if row["role"] not in ("system", "user", "assistant") or not isinstance(row["content"], str):
                raise ValueError("invalid message role or text")
            if "\x00" in row["content"]:
                raise ValueError("NUL in prompt content")
        if sum(len(row["content"].encode()) for row in messages) > 131_072:
            raise ValueError("prompt exceeds request byte budget")

    def _prepare_uncached(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self._check_messages(messages)
        context = {"attempted_messages": json.loads(_canonical(messages))}
        try:
            template = self._http("/apply-template", {"messages": messages, "add_generation_prompt": True})
        except ProtocolError as error:
            error.preflight_context = context
            raise
        if template["status"] != 200 or not isinstance(template.get("response"), dict):
            raise ProtocolError("native template request failed", template, preflight_context=context)
        prompt = template["response"].get("prompt")
        if not isinstance(prompt, str):
            raise ProtocolError("native template returned no prompt", template, preflight_context=context)
        context.update({"rendered_prompt": prompt, "template_exchange": template})
        try:
            tokenize = self._http("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})
        except ProtocolError as error:
            error.preflight_context = context
            raise
        data = tokenize.get("response")
        if tokenize["status"] != 200 or not isinstance(data, dict) or not isinstance(data.get("tokens"), list):
            raise ProtocolError("native tokenizer request failed", tokenize, preflight_context=context)
        ids = data["tokens"]
        if any(type(token) is not int for token in ids):
            raise ProtocolError("native tokenizer returned non-integer token IDs", tokenize, preflight_context=context)
        return {"rendered_prompt": prompt, "prompt_token_ids": ids,
                "prompt_tokens": len(ids), "template_exchange": template, "tokenize_exchange": tokenize}

    def _prepare(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self._check_messages(messages)
        key = hashlib.sha256(_canonical(messages).encode()).hexdigest()
        with self._snapshot_lock:
            cached = self._prepared_cache.get(key)
            if cached is not None:
                self._prepared_cache.move_to_end(key)
                result = json.loads(_canonical(cached))
                result["preflight_cache_hit"] = True
                return result
        result = self._prepare_uncached(messages)
        result["preflight_cache_hit"] = False
        result["preflight_messages_sha256"] = key
        with self._snapshot_lock:
            self._prepared_cache[key] = json.loads(_canonical(result))
            self._prepared_cache.move_to_end(key)
            while len(self._prepared_cache) > 64:
                self._prepared_cache.popitem(last=False)
        return result

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        self._check_messages(messages)
        messages = json.loads(_canonical(messages))
        if not self._started:
            raise InferenceError("resident not started")
        with self._lock:
            return self._prepare(messages)["prompt_tokens"]

    def generate(
        self, messages: list[dict[str, str]], *, seed: int, max_tokens: int = 96,
        temperature: float = 0.7, top_p: float = 0.95,
        json_schema_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate one raw response; never synthesize a wait/action on failure."""
        self._check_messages(messages)
        # Freeze caller-owned message containers before queueing, just as the
        # per-call schema is frozen below. A queued actor cannot inherit a later
        # mutation of another actor's prompt or change its archival request.
        messages = json.loads(_canonical(messages))
        if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("seed must be an explicit unsigned 32-bit integer")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512:
            raise ValueError("max_tokens outside 1..512")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("temperature outside 0..2")
        if not math.isfinite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p outside (0,1]")
        if json_schema_override is not None and not isinstance(json_schema_override, dict):
            raise ValueError("json_schema_override must be an object or None")
        # Freeze this call's decoder input before queueing. Never mutate the
        # resident default or share a caller-owned mutable schema across slots.
        schema_override_applied = json_schema_override is not None
        supplied_schema = json_schema_override if schema_override_applied else self.json_schema
        effective_schema = json.loads(_canonical(supplied_schema)) if supplied_schema is not None else None
        schema_sha = hashlib.sha256(_canonical(effective_schema).encode()).hexdigest() if effective_schema is not None else None
        entered = time.perf_counter()
        with self._lock:
            acquired = time.perf_counter()
            with self._snapshot_lock:
                self._calls += 1
                call_index = self._calls
                self._active_calls += 1
                self._max_active_calls = max(self._max_active_calls, self._active_calls)
            record: dict[str, Any] = {
                "schema": "society-inference-v1", "backend": "local_pinned_llama_cpp",
                "origin": "model_generated", "model": self._metadata.get("model"),
                "runtime": {key: self._metadata.get("runtime", {}).get(key) for key in
                            ("tag", "commit", "archive_sha256", "executable_sha256", "version")},
                "request": {"messages": messages, "seed": seed, "max_tokens": max_tokens,
                            "messages_sha256": hashlib.sha256(_canonical(messages).encode()).hexdigest(),
                            "temperature": temperature, "top_p": top_p,
                            "cache_prompt": self.cache_prompt, "grammar_constrained": effective_schema is not None,
                            "grammar_override_applied": schema_override_applied,
                            "effective_json_schema": effective_schema,
                            "effective_json_schema_sha256": schema_sha},
                "messages_sha256": hashlib.sha256(_canonical(messages).encode()).hexdigest(),
                "raw_text": "", "finish_reason": "error", "error": None,
                "generation_requested": False, "model_output_received": False, "model_generated": False,
                "prompt_tokens": None, "completion_tokens": 0,
                "queue_seconds": acquired - entered,
                "call_index": call_index,
            }
            before = process_usage(self.pid) if self.process else None
            try:
                if not self._started or self.process is None or self.process.poll() is not None:
                    raise InferenceError("resident is not running")
                prepared = self._prepare(messages)
                record.update(prepared)
                if prepared["prompt_tokens"] + max_tokens > self.context:
                    record["finish_reason"] = "context_budget_exceeded"
                    raise InferenceError("prompt plus completion reservation exceeds resident context")
                # Native token-array input uses the exact measured template
                # tokens, avoiding a hidden second tokenization/BOS mismatch.
                payload: dict[str, Any] = {
                    "prompt": prepared["prompt_token_ids"], "n_predict": max_tokens,
                    "seed": seed, "temperature": temperature, "top_p": top_p,
                    "top_k": 40, "min_p": 0.0, "repeat_penalty": 1.0,
                    "cache_prompt": self.cache_prompt, "stream": False,
                    "n_keep": 0,
                }
                if self.slots == 1:
                    payload["id_slot"] = 0
                if effective_schema is not None:
                    payload["json_schema"] = effective_schema
                record["native_request"] = payload
                record["generation_requested"] = True
                exchange = self._http("/completion", payload)
                record["http_exchange"] = exchange
                record["raw_response_body"] = exchange["raw_response_body"]
                response = exchange.get("response")
                record["raw_response"] = response
                record["generation_seconds"] = exchange["elapsed_seconds"]
                if exchange["status"] != 200:
                    raise InferenceError("native generation HTTP " + str(exchange["status"]))
                if not isinstance(response, dict):
                    raise ProtocolError("native generation response is not a decoded JSON object", exchange)
                content = response.get("content")
                if not isinstance(content, str):
                    raise InferenceError("native response lacks text content")
                record["raw_text"] = content
                record["model_output_received"] = True
                record["model_generated"] = True
                predicted = response.get("tokens_predicted")
                if type(predicted) is not int or predicted < 0:
                    record["finish_reason"] = "protocol_error"
                    raise ProtocolError("native tokens_predicted must be a nonnegative integer", exchange)
                record["completion_tokens"] = predicted
                record["tokens_evaluated"] = response.get("tokens_evaluated")
                record["tokens_cached"] = response.get("tokens_cached")
                record["timings"] = response.get("timings")
                record["reused_prompt_tokens"] = (response.get("timings") or {}).get("cache_n")
                record["stop_type"] = response.get("stop_type")
                record["stopping_word"] = response.get("stopping_word")
                record["truncated"] = response.get("truncated", False)
                stop = response.get("stop_type")
                if stop in ("eos", "word") or response.get("stopped_eos") or response.get("stopped_word"):
                    record["finish_reason"] = "stop"
                elif stop == "limit" or response.get("stopped_limit"):
                    record["finish_reason"] = "length"
                else:
                    record["finish_reason"] = str(stop or "unknown")
                if record["truncated"]:
                    record["error"] = "runtime reported prompt truncation despite preflight"
                if record["completion_tokens"] > max_tokens:
                    record["error"] = "runtime exceeded declared completion budget"
                record["tokens_per_second"] = (record["completion_tokens"] / exchange["elapsed_seconds"]
                                                if exchange["elapsed_seconds"] > 0 else None)
            except (OSError, ValueError, InferenceError, TimeoutError) as exc:
                record["error"] = {"type": type(exc).__name__, "message": str(exc)[:4000]}
                if isinstance(exc, ProtocolError):
                    record.update(exc.preflight_context)
                    record["failed_exchange"] = exc.exchange
                self._failures += 1
                # A timed-out CPU computation must not continue unseen while
                # later records pretend this resident is free for more work.
                if isinstance(exc, (TimeoutError, socket.timeout)) or getattr(exc, "timed_out", False):
                    record["finish_reason"] = "timeout"
                    self.close()
            finally:
                after = process_usage(self.pid) if self.process else None
                record["resident_returncode"] = self.process.poll() if self.process is not None else None
                record["resident_alive_after_request"] = self.process is not None and record["resident_returncode"] is None
                record["usage_before"] = before
                record["usage_after"] = after
                if after and after.get("rss_bytes") is not None:
                    self._metadata["last_observed_usage"] = after
                elif before and before.get("rss_bytes") is not None:
                    self._metadata["last_observed_usage"] = before
                record["rss_bytes"] = after.get("rss_bytes") if after else None
                record["peak_rss_bytes"] = after.get("peak_rss_bytes") if after else None
                record["latency_seconds"] = time.perf_counter() - entered
                record["worker_seconds"] = time.perf_counter() - acquired
                if before and after and before["cpu_seconds"] is not None and after["cpu_seconds"] is not None:
                    record["cpu_seconds"] = after["cpu_seconds"] - before["cpu_seconds"]
                record["raw_text_sha256"] = hashlib.sha256(record["raw_text"].encode()).hexdigest()
                with self._snapshot_lock:
                    self._active_calls -= 1
            return record

    def generate_many(self, requests: list[dict[str, Any]], *, max_workers: int = 1) -> dict[str, Any]:
        """Measure shared scheduling with results kept in input order.

        With one slot concurrent callers are intentionally serialised. More
        slots permit server scheduling in a shared model process. Caller and
        request concurrency are recorded separately from logical agent count.
        """
        if type(max_workers) is not int or not 1 <= max_workers <= 32:
            raise ValueError("max_workers outside 1..32")
        start = time.perf_counter()
        if max_workers == 1:
            results = [self.generate(**request) for request in requests]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(lambda request: self.generate(**request), requests))
        wall = time.perf_counter() - start
        count = sum(row.get("completion_tokens", 0) for row in results)
        return {"results": results, "wall_seconds": wall, "completion_tokens": count,
                "aggregate_tokens_per_second": count / wall if wall else None,
                "logical_requests": len(requests), "caller_threads": max_workers,
                "resident_processes": 1, "server_slots": self.slots,
                "maximum_inflight_requests_observed": self._max_active_calls,
                "scheduling": "shared_serialized" if self.slots == 1 else "shared_parallel_slots",
                "worker_metadata": self.metadata}


# A concise alias for callers that do not depend on the llama.cpp name.
ResidentAdapter = ResidentLlamaAdapter
