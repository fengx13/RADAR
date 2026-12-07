"""Explicit provider configuration; native Claude schema support, unchanged validators.

The legacy prompt-only compatibility helper is retained for older callers. New
Claude clients use Messages, preserving Patient JSON schemas without fallback.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit


def load_environment(root=None):
    """Only read a settings file explicitly selected by the caller."""
    filename = os.environ.get("RADAR_ENV_FILE")
    if not filename or os.environ.get("RADAR_DISABLE_DOTENV") == "1":
        return
    from dotenv import load_dotenv
    path = Path(filename).expanduser()
    if not path.is_file():
        raise ValueError("RADAR_ENV_FILE does not point to a file")
    load_dotenv(path, override=False, interpolate=False)


def _credential(name):
    value = os.environ.get(name)
    if not value and os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value, _ = winreg.QueryValueEx(key, name)
        except OSError:
            pass
    return value or None


def provider_settings(model, *, provider="auto", base_url=None,
                      max_output_tokens=None, reasoning_effort=None):
    if not model:
        raise ValueError("model_required")
    inferred = "anthropic" if model.startswith("claude-") else "openai"
    provider = inferred if provider == "auto" else provider
    if provider not in {"openai", "anthropic"}:
        raise ValueError("unsupported_provider")
    if (provider == "anthropic") != model.startswith("claude-"):
        raise ValueError("provider_model_mismatch")
    endpoint = base_url or os.environ.get(
        "ANTHROPIC_BASE_URL" if provider == "anthropic" else "OPENAI_BASE_URL")
    endpoint = endpoint or ("https://api.anthropic.com" if provider == "anthropic"
                            else "https://api.openai.com/v1")
    parsed = urlsplit(endpoint)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("endpoint_must_not_contain_credentials_or_query")
    if provider == "anthropic":
        if (parsed.scheme != "https" or parsed.hostname != "api.anthropic.com"
                or parsed.port not in {None, 443} or parsed.path not in {"", "/", "/v1", "/v1/"}):
            raise ValueError("anthropic_requires_official_endpoint")
        endpoint = "https://api.anthropic.com"
    elif parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("invalid_openai_compatible_endpoint")
    if provider == "openai" and parsed.hostname == "api.anthropic.com":
        raise ValueError("provider_endpoint_mismatch")
    limit = (int(os.environ.get("RADAR_MAX_OUTPUT_TOKENS", "8192"))
             if max_output_tokens is None else max_output_tokens)
    if type(limit) is not int or limit < 1:
        raise ValueError("output_limit_must_be_positive")
    effort = (os.environ.get("RADAR_ANTHROPIC_EFFORT", os.environ.get("RADAR_REASONING_EFFORT"))
              if provider == "anthropic" else os.environ.get("RADAR_REASONING_EFFORT"))
    if reasoning_effort is not None:
        effort = reasoning_effort
    if provider == "anthropic" and effort not in {None, "low", "medium", "high", "max"}:
        raise ValueError("unsupported_anthropic_effort")
    return {"provider": provider, "model": model, "base_url": endpoint,
            "credential_variable": "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY",
            "max_output_tokens": limit, "reasoning_effort": effort,
            "sdk_max_retries": 0, "model_fallback": False,
            "temperature_policy": "not_sent" if provider == "anthropic" else "runner_setting",
            "seed_policy": "not_supported" if provider == "anthropic" else "runner_setting",
            "structured_output": "native_schema_when_supplied; otherwise_prompt_and_local_validators"
                if provider == "anthropic" else "runner_response_format",
            "protocol": "messages" if provider == "anthropic" else "chat.completions"}


# PY-165: prompt caching for the k-1 consistency repeats. A repeat sends exactly the prompt of the
# primary call, so the first repeat writes the cache and later repeats read it (Anthropic prompt
# caching; the text the model sees is unchanged). Off for every other call, because writing a cache
# that is never read costs more than an uncached call.
CACHE_PROMPT = contextvars.ContextVar("radar_cache_prompt", default=False)


@contextlib.contextmanager
def cached_prompts():
    token = CACHE_PROMPT.set(True)
    try:
        yield
    finally:
        CACHE_PROMPT.reset(token)


# PY-180: resumable runs, a spending guard and transient retries. All opt-in through the
# environment (scripts/run_resumable.py sets them), so other callers behave exactly as before.
#   RADAR_CALL_CACHE=<dir>        every successful Claude reply is saved; an identical request
#                                 (same body, same occurrence number in this process) is answered
#                                 from disk, so a resumed run re-pays nothing it already received.
#   RADAR_BUDGET_USD=<x>          stop sending requests once this process has spent about x USD.
#   RADAR_TRANSIENT_RETRIES=<n>   retry rate-limit / overload / server / connection errors n times.
#   RADAR_PRICE_IN, RADAR_PRICE_OUT  USD per million tokens (default 2 / 10, Sonnet 5.5);
#                                 cache reads 0.1x and cache writes 1.25x the input price.
import hashlib
import threading
import time

_RUN_LOCK = threading.Lock()
RUN_STATE = {"stop_reason": None, "spent_usd": 0.0, "replayed_calls": 0, "paid_calls": 0, "retries": 0}
_OCCURRENCE = {}
USAGE_LIMIT_TEXT = "usage limit"
CREDIT_TEXT = "credit balance is too low"   # PY-197: prepaid credits used up
TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def reset_run_state():
    with _RUN_LOCK:
        RUN_STATE.update(stop_reason=None, spent_usd=0.0, replayed_calls=0, paid_calls=0, retries=0)
        _OCCURRENCE.clear()


# USD per million input / output tokens (list prices, platform.claude.com models overview, 2026-10-27).
MODEL_PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0)}


def call_cost_usd(usage: dict, model: str | None = None) -> float:
    """A listed model uses its own price; RADAR_PRICE_IN/OUT apply only to unlisted models (PY-196)."""
    listed = MODEL_PRICES.get(model or "")
    price_in = listed[0] if listed else float(os.environ.get("RADAR_PRICE_IN", "2"))
    price_out = listed[1] if listed else float(os.environ.get("RADAR_PRICE_OUT", "10"))
    plain = usage.get("input_tokens") or 0
    read = usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or 0
    out = usage.get("output_tokens") or 0
    return (plain * price_in + read * price_in * 0.1 + write * price_in * 1.25 + out * price_out) / 1e6


def _cache_path(body: dict):
    root = os.environ.get("RADAR_CALL_CACHE")
    if not root:
        return None
    key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    with _RUN_LOCK:
        n = _OCCURRENCE.get(key, 0)
        _OCCURRENCE[key] = n + 1
    return Path(root) / key[:2] / f"{key}_{n}.json"


def write_run_state():
    """Write RUN_STATE to RADAR_RUN_STATE_FILE (if set) so a wrapper can add up spending across rounds."""
    target = os.environ.get("RADAR_RUN_STATE_FILE")
    if not target:
        return
    with _RUN_LOCK:
        snapshot = dict(RUN_STATE)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(target).with_suffix(f".tmp{threading.get_ident()}")
    tmp.write_text(json.dumps(snapshot), encoding="utf-8")
    os.replace(tmp, target)


def _record_spend(response_dict: dict):
    cost = call_cost_usd(response_dict.get("usage") or {}, response_dict.get("model"))
    budget = os.environ.get("RADAR_BUDGET_USD")
    with _RUN_LOCK:
        RUN_STATE["spent_usd"] += cost
        RUN_STATE["paid_calls"] += 1
        if budget and RUN_STATE["spent_usd"] >= float(budget) and not RUN_STATE["stop_reason"]:
            RUN_STATE["stop_reason"] = "budget_reached"
    write_run_state()


def _as_namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _as_namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_as_namespace(v) for v in value]
    return value


# PY-185: the part of a prompt that every patient shares (system prompt, guideline statements, field
# sets) is sent as its own first block with a cache breakpoint, so later patients read it at 0.1x the
# input price. The text the model sees is unchanged: the user message is split, not edited. Only
# used when the shared prefix is long enough to be cached (about 1,024 tokens with the system prompt).
# Opt-in (RADAR_STATIC_CACHE=1, set by scripts/run_resumable.py and scripts/3_run_radar.sh): the
# budgeted pilot runtimes reserve text-only request bodies and must not see a split message.
DYNAMIC_HEADERS = ("PATIENT AT ", "SCHEMA-GROUNDED EVIDENCE FIELD PATHS", "T0 INFERENCE-SAFE PAYLOAD",
                   "CURRENT CHECKPOINT AND UPSTREAM PAYLOAD")
STATIC_MIN_CHARS = 4400


def static_split(system: str, user: str) -> list:
    if os.environ.get("RADAR_STATIC_CACHE", "0") != "1":
        return [{"type": "text", "text": user}]
    cut = min((i for i in (user.find(h) for h in DYNAMIC_HEADERS) if i > 0), default=-1)
    if cut <= 0 or len(system) + cut < STATIC_MIN_CHARS:
        return [{"type": "text", "text": user}]
    return [{"type": "text", "text": user[:cut], "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": user[cut:]}]


class AnthropicChatAdapter:
    """Expose the existing runner interface over native Messages, without re-prompting."""
    def __init__(self, client, settings, *, journal=None):
        self._client = client
        self._journal = journal
        self.radar_provider = copy.deepcopy(settings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def close(self):
        self._client.close()

    def request_body(self, **kwargs):
        """Build the exact native body locally, including schema and output limits."""
        allowed = {"model", "messages", "response_format", "temperature", "seed",
                   "reasoning_effort", "max_tokens", "max_completion_tokens"}
        if set(kwargs) - allowed or kwargs.get("model") != self.radar_provider["model"]:
            raise ValueError("unsupported_or_mismatched_request")
        messages = kwargs.get("messages", [])
        if (len(messages) != 2 or [m.get("role") for m in messages] != ["system", "user"]
                or any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in messages)):
            raise ValueError("expected_system_and_user_text_messages")
        limit = kwargs.get("max_completion_tokens", kwargs.get("max_tokens", self.radar_provider["max_output_tokens"]))
        if type(limit) is not int or not 0 < limit <= self.radar_provider["max_output_tokens"]:
            raise ValueError("request_exceeds_output_limit")
        body = {"model": kwargs["model"], "max_tokens": limit,
                "system": messages[0]["content"], "messages": [copy.deepcopy(messages[1])]}
        blocks = static_split(messages[0]["content"], messages[1]["content"])
        if CACHE_PROMPT.get():
            blocks[-1]["cache_control"] = {"type": "ephemeral"}
        if len(blocks) > 1 or CACHE_PROMPT.get():
            body["messages"][0]["content"] = blocks
        output = {}
        effort = kwargs.get("reasoning_effort", self.radar_provider["reasoning_effort"])
        if effort is not None:
            if effort not in {"low", "medium", "high", "max"}:
                raise ValueError("unsupported_anthropic_effort")
            output["effort"] = effort
        fmt = kwargs.get("response_format") or {}
        if fmt.get("type") == "json_schema":
            spec = fmt.get("json_schema", fmt)
            if spec.get("strict") is not True or not isinstance(spec.get("schema"), dict):
                raise ValueError("strict_json_schema_required")
            output["format"] = {"type": "json_schema", "schema": copy.deepcopy(spec["schema"])}
        elif fmt != {"type": "json_object"}:
            raise ValueError("unsupported_response_format")
        if output:
            body["output_config"] = output
        return body

    def create(self, **kwargs):
        body = self.request_body(**kwargs)
        if self._journal is not None:
            self._journal({"event": "anthropic_request", "body": copy.deepcopy(body)})
        cache_file = _cache_path(body)
        if cache_file is not None and cache_file.is_file():
            # PY-180: answered from the call store; nothing is sent and nothing is billed again.
            stored = json.loads(cache_file.read_text(encoding="utf-8"))
            with _RUN_LOCK:
                RUN_STATE["replayed_calls"] += 1
            response = _as_namespace(stored)
            response.usage = None
            return self._to_chat(response, kwargs, replayed=True)
        if RUN_STATE["stop_reason"]:
            raise RuntimeError("provider_stopped:" + RUN_STATE["stop_reason"])
        retries = int(os.environ.get("RADAR_TRANSIENT_RETRIES", "0") or 0)
        attempt = 0
        while True:
            try:
                response = self._client.messages.create(**body)
                break
            except Exception as exc:
                # The legacy runners negotiate parameters by inspecting exception text.
                # Do not expose that text; retry only transient failures, and only when opted in.
                status = getattr(exc, "status_code", None)
                text = str(exc).lower()
                stop = ("usage_limit_reached" if USAGE_LIMIT_TEXT in text
                        else "credit_balance_too_low" if CREDIT_TEXT in text else None)
                if self._journal is not None:
                    # Persist only a bounded category; SDK error text may include private input.
                    category = (stop if status == 400 and stop else
                                {400: "request_rejected_unclassified", 401: "authentication_error",
                                 403: "permission_denied", 429: "rate_limited"}.get(status, "service_error"))
                    self._journal({"event": "anthropic_failure", "error_type": type(exc).__name__,
                                   "http_status": status if isinstance(status, int) else None,
                                   "failure_category": category})
                if status == 400 and stop:
                    with _RUN_LOCK:
                        RUN_STATE["stop_reason"] = stop
                    write_run_state()
                    raise RuntimeError("provider_stopped:" + stop) from None
                transient = status in TRANSIENT_STATUS or (status is None and "connection" in type(exc).__name__.lower()) \
                    or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}
                if transient and attempt < retries:
                    attempt += 1
                    with _RUN_LOCK:
                        RUN_STATE["retries"] += 1
                    time.sleep(min(60, 2 ** attempt))
                    continue
                suffix = f":http_{status}" if isinstance(status, int) else ""
                raise RuntimeError("provider_request_failed_no_retry:" + type(exc).__name__ + suffix) from None
        if cache_file is not None or os.environ.get("RADAR_BUDGET_USD"):
            dumped = response.model_dump(mode="json")
            _record_spend(dumped)
            if cache_file is not None and dumped.get("stop_reason") in {"end_turn", "stop_sequence", "max_tokens"}:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(f".tmp{threading.get_ident()}")
                tmp.write_text(json.dumps(dumped, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, cache_file)
        return self._to_chat(response, kwargs)

    def _to_chat(self, response, kwargs, replayed=False):
        if self._journal is not None and not replayed:
            self._journal({"event": "anthropic_reply", "response": response.model_dump(mode="json")})
        text = "".join(b.text for b in response.content if b.type == "text")
        stop = response.stop_reason
        if stop not in {"end_turn", "stop_sequence", "max_tokens"}:
            raise RuntimeError("provider_non_answer:" + str(stop))
        if not text:
            raise RuntimeError("provider_empty_text")
        raw = getattr(response, "usage", None)
        usage = None
        if raw is not None:
            plain = getattr(raw, "input_tokens", None)
            completion = getattr(raw, "output_tokens", None)
            cached = getattr(raw, "cache_read_input_tokens", None)
            created = getattr(raw, "cache_creation_input_tokens", None)
            prompt = plain + (cached or 0) + (created or 0) if plain is not None else None
            usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                total_tokens=prompt + completion if prompt is not None and completion is not None else None,
                prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
                completion_tokens_details=None)
        return SimpleNamespace(id=response.id, model=response.model, system_fingerprint=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                     finish_reason="length" if stop == "max_tokens" else "stop")],
            usage=usage, provider_usage=raw,
            replayed_from_call_store=replayed,
            provider_adaptation={"temperature": "not_sent", "seed": "not_supported",
                                 "json_mode": "native_schema" if kwargs["response_format"]["type"] == "json_schema" else "prompt_and_local_validators"})


class ModelRouter:
    """PY-196: one client object that sends each request to the adapter for its `model` argument, so
    different agents can use different Claude models in one run (e.g. Haiku for A1-A3, Sonnet for A4)."""
    def __init__(self, clients: dict, default_model: str):
        self._clients = dict(clients)
        self.default_model = default_model
        self.radar_provider = {"routing": {m: getattr(c, "radar_provider", None) for m, c in clients.items()},
                               "default_model": default_model}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        client = self._clients.get(kwargs.get("model"))
        if client is None:
            raise ValueError("no_client_for_model:" + str(kwargs.get("model")))
        return client.chat.completions.create(**kwargs)

    def close(self):
        for c in self._clients.values():
            getattr(c, "close", lambda: None)()


def create_client(model, *, provider="auto", base_url=None, http_client=None, journal=None,
                  max_output_tokens=None, reasoning_effort=None):
    from radar.common.policy_integrity import reference_tables
    reference_tables(require_study=True)
    settings = provider_settings(model, provider=provider, base_url=base_url,
                                 max_output_tokens=max_output_tokens, reasoning_effort=reasoning_effort)
    key = _credential(settings["credential_variable"])
    if not key:
        raise ValueError(settings["credential_variable"] + "_not_set")
    if settings["provider"] == "anthropic":
        from anthropic import Anthropic
        options = {"api_key": key, "base_url": settings["base_url"], "max_retries": 0}
        if http_client is not None:
            options["http_client"] = http_client
        workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        if workspace:
            options["default_headers"] = {"anthropic-workspace-id": workspace}
        return AnthropicChatAdapter(Anthropic(**options), settings, journal=journal)
    if journal is not None:
        raise ValueError("native_journal_requires_anthropic")
    from openai import OpenAI
    options = {"http_client": http_client} if http_client is not None else {}
    client = OpenAI(api_key=key, base_url=settings["base_url"], max_retries=0, **options)
    client.radar_provider = settings
    if is_local_endpoint(settings["base_url"]):
        client = unwrap_local_quotes_client(client)
    return client


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def is_local_endpoint(base_url: str | None) -> bool:
    return bool(base_url) and urlsplit(base_url).hostname in LOCAL_HOSTS


def _unwrap(value: str):
    s = value.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and '"' not in s[1:-1]:
        return s[1:-1], True
    return value, False


def unwrap_local_quotes(text: str):
    """PY-198: local open-weight models often wrap a copied guideline quote in one extra pair of ASCII
    double quotes ("..."), which fails the V3 verbatim check although the words are exact. For LOCAL
    endpoints only, remove one enclosing pair of straight double quotes from every "quote" value before
    the reply reaches the validators. Curly quotes are never touched (the guideline text contains them),
    the validators are unchanged, and Claude / remote providers are not affected.
    Returns (text, number_of_quotes_unwrapped); text is unchanged when nothing was unwrapped."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return text, 0
    count = 0

    def walk(o):
        nonlocal count
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "quote" and isinstance(v, str):
                    new, changed = _unwrap(v)
                    if changed:
                        o[k] = new
                        count += 1
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    return (json.dumps(obj, ensure_ascii=False), count) if count else (text, 0)


def unwrap_local_quotes_client(client):
    completions = client.chat.completions
    original = completions.create
    client.radar_provider = {**client.radar_provider, "local_quote_unwrap": "PY-198"}

    def create(*args, **kwargs):
        response = original(*args, **kwargs)
        for choice in getattr(response, "choices", None) or []:
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None)
            if isinstance(content, str):
                new, count = unwrap_local_quotes(content)
                if count:
                    message.content = new
        return response

    completions.create = create
    return client


def needs_prompt_only_json(base_url: str | None) -> bool:
    return bool(base_url) and urlsplit(base_url).hostname == "api.anthropic.com"


def prompt_only_json(client):
    completions = client.chat.completions
    original = completions.create

    def create(*args, **kwargs):
        rf = kwargs.get("response_format")
        if isinstance(rf, dict) and rf.get("type") == "json_object":
            kwargs.pop("response_format")
        return original(*args, **kwargs)

    completions.create = create
    return client


def main():
    import argparse
    load_environment()
    parser = argparse.ArgumentParser(description="Local configuration check; no API request")
    parser.add_argument("--model", default=os.environ.get("RADAR_MODEL"))
    parser.add_argument("--provider", choices=("auto", "openai", "anthropic"),
                        default=os.environ.get("RADAR_PROVIDER", "auto"))
    parser.add_argument("--base-url")
    args = parser.parse_args()
    settings = provider_settings(args.model, provider=args.provider, base_url=args.base_url)
    from radar.common import paths
    print(json.dumps({**settings,
        "credential_present": bool(_credential(settings["credential_variable"])),
        "input_directory": str(paths.INPUT_DIR), "output_directory": str(paths.OUTPUT_DIR),
        "v5_inputs_present": {site: (paths.DATA / name).is_file() for site, name in
            (("MIMIC", "cohort100_longitudinal_cases_v5.json"),
             ("Stanford", "stanford100_longitudinal_cases_v5.json"))},
        "api_requests": 0, "live_authentication_verified": False}, indent=2))


if __name__ == "__main__":
    main()
