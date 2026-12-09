"""Independent request, prompt and native transport attribution for SOCIETY-002.

These checks never run a model. Hashes show byte consistency, not authenticity
against an adversary able to rewrite the complete archive. Legacy histories keep
their original custody scope and are never silently upgraded to a new protocol.
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

from .records import (canonical_bytes, digest, iter_records, strict_json_loads,
                      verify_journal_chain)


def _new(metadata):
    return metadata.get("custody", {}).get("schema") == "society-custody-v2"


def verify_request_journal(path: str | Path, metadata: dict, events: list[dict],
                           status: dict | None = None) -> dict:
    """Cross-check all applied events against raw journal records, including gaps."""
    journal = list(iter_records(path, "requests"))
    chained = _new(metadata)
    chain = (verify_journal_chain(journal, run_id=metadata["run_id"], header_sha256=digest(metadata))
             if chained else None)
    if chained and status is not None:
        if (status.get("journal_records") != len(journal)
                or status.get("last_journal_record_sha256") != chain["last_record_sha256"]):
            raise ValueError("run status does not bind the complete request journal")
    started, responses = {}, {}
    for item in journal:
        request_id = item.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("journal request lacks explicit identity")
        kind = item.get("kind")
        if kind not in ("request_started", "response_received"):
            raise ValueError("unknown request journal record kind")
        target = started if kind == "request_started" else responses
        field = "request" if kind == "request_started" else "generation"
        if request_id in target or not isinstance(item.get(field), dict):
            raise ValueError("duplicate or malformed request journal record")
        if chained and kind == "response_received" and request_id not in started:
            raise ValueError("response journal precedes its request")
        target[request_id] = item
    for request_id in started.keys() & responses.keys():
        if any(started[request_id].get(key) != responses[request_id].get(key)
               for key in ("actor_id", "round", "source_kind")):
            raise ValueError("request and response journal identities differ")
    applied = {}
    missing_requests, missing_responses = [], []
    for event in events:
        if event.get("source_kind") == "environment":
            continue
        request_id = event.get("request_id")
        if not isinstance(request_id, str) or request_id in applied:
            raise ValueError("duplicate or absent applied request identity")
        applied[request_id] = event
        for mapping, field, ref, missing in (
            (started, "request", "request_record_sha256", missing_requests),
            (responses, "generation", "response_record_sha256", missing_responses),
        ):
            item = mapping.get(request_id)
            if item is None:
                missing.append(request_id)
                continue
            if (item[field] != event[field] or item.get("actor_id") != event.get("actor_id")
                    or item.get("round") != event.get("tick")
                    or item.get("source_kind") != event.get("source_kind")):
                raise ValueError("applied event differs from its exact request/response journal")
            if chained and event.get(ref) != item.get("record_sha256"):
                raise ValueError("applied event journal hash binding differs")
    pending = sorted(started.keys() - responses.keys())
    unapplied = sorted(responses.keys() - applied.keys())
    orphan = sorted(responses.keys() - started.keys())
    if chained and (missing_requests or missing_responses or orphan):
        raise ValueError("new run lacks complete journal custody for applied events")
    if chained and status and status.get("status") == "complete" and (pending or unapplied):
        raise ValueError("complete run retains an unaccounted pending request or unapplied response")
    return {
        "verified": not (missing_requests or missing_responses or orphan),
        "schema": "society-journal-audit-v2" if chained else "society-legacy-journal-audit-v1",
        "hash_chained": chained, "chain": chain,
        "request_records": len(started), "response_records": len(responses),
        "applied_request_count": len(applied), "pending_requests": pending,
        "unapplied_responses": unapplied, "orphan_responses": orphan,
        "applied_events_missing_request_journal": missing_requests,
        "applied_events_missing_response_journal": missing_responses,
        "pending_responses_applied_by_verification": 0,
    }


def verify_prompt_record(record: dict, metadata: dict, owned_memories: list[dict]) -> None:
    """Reconstruct the exact model-visible input using only the actor's evidence.

    Recorded token counts drive the same deterministic whole-record trimming.
    Candidate prompt hashes and the final native tokenizer receipt are checked;
    this is not a new independent tokenizer measurement of discarded candidates.
    """
    if not _new(metadata):
        return
    from .cognition import build_prompt, seed_for_turn
    request = record["request"]
    generation = record["generation"]
    controls = metadata["generation"]
    for field in ("max_tokens", "temperature", "top_p"):
        if request.get(field) != controls.get(field):
            raise ValueError("request sampling differs from registered run controls")
    expected_seed = seed_for_turn(metadata["seed"], record["actor_id"], record["observation"]["turn"])
    if request.get("seed") != expected_seed:
        raise ValueError("request seed differs from its authoritative turn")
    retrieval = record.get("retrieval")
    if retrieval is None:
        if (request.get("messages") != [] or generation.get("finish_reason") != "prompt_error"
                or generation.get("generation_requested") or generation.get("model_output_received")):
            raise ValueError("missing prompt provenance on an executed inference")
        return  # An exposed scaffolding failure, never a successful model action.
    trials = retrieval.get("token_budget_trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("new prompt lacks its exact context-budget trials")
    trial_index = 0
    cognition = metadata["cognition"]
    is_model = metadata["source_kind"] == "model"

    def recorded_count(messages):
        nonlocal trial_index
        if trial_index >= len(trials):
            raise ValueError("prompt reconstruction exceeded archived token trials")
        trial = trials[trial_index]
        trial_index += 1
        if (trial.get("messages_sha256") != digest(messages)
                or trial.get("chars") != sum(len(row["content"]) for row in messages)
                or type(trial.get("tokens")) is not int or trial["tokens"] < 0):
            raise ValueError("prompt token trial differs from owned evidence reconstruction")
        return trial["tokens"]

    rebuilt = build_prompt(
        record["observation"], owned_memories, metadata["configuration"],
        identity_neutral=metadata["identity_neutral"], memory_disabled=metadata["memory_disabled"],
        max_memories=cognition["max_memories"], max_prompt_chars=cognition["max_prompt_chars"],
        max_memory_chars=cognition["max_memory_chars"],
        max_prompt_tokens=cognition["max_prompt_tokens"] if is_model else None,
        count_tokens=recorded_count if is_model else None,
        prompt_style=cognition["prompt_style"], memory_projection=cognition["memory_projection"],
        offered_physical_actions=(record["affordances"]["menu"] if record.get("affordances") else None),
    )
    if is_model and trial_index != len(trials):
        raise ValueError("prompt reconstruction omitted archived token trials")
    for actual, expected, label in (
        (request["messages"], rebuilt["messages"], "messages"),
        (record.get("projected_observation"), rebuilt["projected_observation"], "projected observation"),
        (retrieval, rebuilt["retrieval"], "retrieval"),
        (record.get("retrieved_memories"), rebuilt["selected_memories"], "owned memories"),
        (record.get("retrieved_memory_ids"), rebuilt["retrieval"]["selected_ids"], "memory IDs"),
    ):
        if actual != expected:
            raise ValueError(f"prompt {label} differs from owned evidence reconstruction")


def verify_http_exchange(exchange: dict) -> dict | None:
    """Check exact byte custody before trusting decoded native protocol fields."""
    if exchange.get("schema") != "society-native-http-exchange-v2":
        raise ValueError("new native exchange lacks exact byte custody")
    try:
        wire = base64.b64decode(exchange["raw_response_body_base64"], validate=True)
    except (KeyError, ValueError) as exc:
        raise ValueError("invalid native response byte encoding") from exc
    if (len(wire) != exchange.get("raw_response_body_bytes")
            or hashlib.sha256(wire).hexdigest() != exchange.get("raw_response_body_sha256")):
        raise ValueError("native response byte hash/count differs")
    body = exchange.get("request_body")
    request_bytes = body.encode("utf-8") if body is not None else b""
    if (len(request_bytes) != exchange.get("request_body_bytes")
            or (hashlib.sha256(request_bytes).hexdigest() if body is not None else None)
            != exchange.get("request_body_sha256")):
        raise ValueError("native request byte hash/count differs")
    if wire.decode("utf-8", errors="replace") != exchange.get("raw_response_body"):
        raise ValueError("native response display text differs from exact bytes")
    if exchange.get("response_body_complete") is False:
        if exchange.get("response") is not None or not exchange.get("transport_error"):
            raise ValueError("incomplete native response was interpreted or lacks its transport failure")
        return None
    try:
        decoded = strict_json_loads(wire.decode("utf-8"))
        canonical_bytes(decoded)
    except (ValueError, UnicodeError, RecursionError):
        if exchange.get("response") is not None:
            raise ValueError("invalid native JSON was treated as a decoded response")
        return None
    if decoded != exchange.get("response"):
        raise ValueError("native decoded response differs from raw bytes")
    return decoded


def verify_native_record(record: dict, metadata: dict) -> None:
    """Bind the direct and menu paths to pinned workers and exact native outputs."""
    if not _new(metadata):
        return
    generation = record["generation"]
    failure = generation.get("prompt_failure") or {}
    if failure.get("failed_exchange") is not None:
        verify_http_exchange(failure["failed_exchange"])
    for key in ("template_exchange", "tokenize_exchange"):
        if (failure.get("preflight_context") or {}).get(key) is not None:
            verify_http_exchange(failure["preflight_context"][key])
    if record["source_kind"] == "scripted_control":
        if generation.get("model_generated") or generation.get("model_output_received"):
            raise ValueError("scripted control claims a native model output")
        return
    declared = metadata.get("model") or {}
    if declared.get("backend") == "local_pinned_llama_cpp_pool":
        family = declared["routes"][record["actor_id"]]
        declared = declared["family_workers"][family]
    if declared.get("backend") != "local_pinned_llama_cpp":
        return  # Explicit synthetic adapters are confined to authored software tests.
    if generation.get("backend") != "local_pinned_llama_cpp":
        if generation.get("model_output_received"):
            raise ValueError("native run received a response from an undeclared backend")
        return
    if generation.get("model") != declared.get("model"):
        raise ValueError("native response differs from declared pinned model")
    runtime = {key: declared.get("runtime", {}).get(key) for key in
               ("tag", "commit", "archive_sha256", "executable_sha256", "version")}
    if generation.get("runtime") != runtime:
        raise ValueError("native response differs from declared pinned runtime")
    request = record["request"]
    receipt = generation.get("request") or {}
    for field in ("messages", "seed", "max_tokens", "temperature", "top_p"):
        if receipt.get(field) != request.get(field):
            raise ValueError("native receipt differs from exact requested cognition or sampling")
    if receipt.get("messages_sha256") != digest(request["messages"]):
        raise ValueError("native message snapshot hash differs")
    schema = request.get("json_schema_override", declared.get("json_schema"))
    if (receipt.get("effective_json_schema") != schema
            or receipt.get("effective_json_schema_sha256") != (digest(schema) if schema is not None else None)
            or receipt.get("grammar_override_applied") is not ("json_schema_override" in request)):
        raise ValueError("native grammar differs from declared experimental interface")
    for key in ("template_exchange", "tokenize_exchange", "http_exchange", "failed_exchange"):
        if generation.get(key) is not None:
            verify_http_exchange(generation[key])
    if generation.get("template_exchange") is not None:
        exchange = generation["template_exchange"]
        expected = {"messages": request["messages"], "add_generation_prompt": True}
        if (strict_json_loads(exchange["request_body"]) != expected
                or exchange["response"].get("prompt") != generation.get("rendered_prompt")):
            raise ValueError("native template is not bound to exact messages")
    if generation.get("tokenize_exchange") is not None:
        exchange = generation["tokenize_exchange"]
        expected = {"content": generation.get("rendered_prompt"), "add_special": True, "parse_special": True}
        ids = generation.get("prompt_token_ids")
        if (strict_json_loads(exchange["request_body"]) != expected
                or exchange["response"].get("tokens") != ids
                or not isinstance(ids, list) or len(ids) != generation.get("prompt_tokens")):
            raise ValueError("native tokenization is not bound to exact template")
        retrieval = record.get("retrieval") or {}
        if generation["prompt_tokens"] != retrieval.get("prompt_tokens"):
            raise ValueError("native tokens differ from bounded prompt receipt")
    native = generation.get("native_request")
    if native is not None:
        if (native.get("prompt") != generation.get("prompt_token_ids")
                or native.get("n_predict") != request["max_tokens"]
                or native.get("json_schema") != schema
                or any(native.get(key) != request[key] for key in ("seed", "temperature", "top_p"))):
            raise ValueError("native transport differs from registered request")
        fixed = {"top_k": 40, "min_p": 0.0, "repeat_penalty": 1.0, "n_keep": 0,
                 "stream": False, "cache_prompt": declared.get("cache_prompt")}
        if any(native.get(key) != value for key, value in fixed.items()):
            raise ValueError("native fixed decoding or cache settings differ")
        if declared.get("slots") == 1 and native.get("id_slot") != 0:
            raise ValueError("native single resident slot differs")
    failed = generation.get("failed_exchange")
    if failed is not None:
        expected_by_path = {
            "/completion": native,
            "/apply-template": {"messages": request["messages"], "add_generation_prompt": True},
            "/tokenize": {"content": generation.get("rendered_prompt"), "add_special": True, "parse_special": True},
        }
        expected = expected_by_path.get(failed.get("path"))
        if expected is None or strict_json_loads(failed["request_body"]) != expected:
            raise ValueError("failed native exchange differs from its declared request phase")
    if generation.get("http_exchange") is not None:
        exchange = generation["http_exchange"]
        if strict_json_loads(exchange["request_body"]) != native:
            raise ValueError("actual native HTTP request differs from archived native request")
        if (generation.get("raw_response") != exchange.get("response")
                or generation.get("raw_response_body") != exchange.get("raw_response_body")):
            raise ValueError("native response extraction differs from original HTTP exchange")
    raw = generation.get("raw_text", "")
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != generation.get("raw_text_sha256"):
        raise ValueError("native raw text checksum differs")
    if generation.get("model_output_received"):
        response = generation.get("raw_response")
        if (not generation.get("model_generated") or not isinstance(response, dict)
                or generation.get("http_exchange", {}).get("status") != 200
                or raw != response.get("content")):
            raise ValueError("claimed model output differs from original native response")
        predicted = response.get("tokens_predicted")
        if type(predicted) is int and predicted >= 0:
            if generation.get("completion_tokens") != predicted:
                raise ValueError("native completion token count differs from original response")
        elif (generation.get("finish_reason") != "protocol_error" or not generation.get("error")
              or generation.get("completion_tokens") != 0):
            raise ValueError("invalid native token count was treated as a valid measurement")
        for required in ("template_exchange", "tokenize_exchange", "http_exchange", "native_request"):
            if generation.get(required) is None:
                raise ValueError("model output lacks complete native transport custody")
