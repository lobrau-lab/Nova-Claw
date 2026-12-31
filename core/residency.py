#!/usr/bin/env python3
"""
Nova-Claw - EVR Universe model residency engine.

Nova-Claw is EVR-native: weights are served by EVR Universe over its
OpenAI-compatible HTTP API. The archived embedded MLX/llama backends live in
git tag archive/embedded-backends.
"""

import sys
import os
import json
import re
import time
import uuid
import html
import gc
from contextlib import nullcontext
import urllib.error
import urllib.request
from typing import Dict, Any, Optional, List, Tuple, Callable
import config

_HARMONY_SPECIAL_RE = re.compile(r"<\|(?:start|end|return|call|channel|message|constrain)\|>")
_HARMONY_COMMENTARY_HEADER_RE = re.compile(
    r"(?:<\|channel\|>)?commentary\s+to=functions\.([A-Za-z0-9_]+)(?:[^<{]*<\|constrain\|>\w+|\s+json)?\s*(?:<\|message\|>)?\s*",
    re.DOTALL,
)


def _extract_harmony_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    if not text:
        return calls
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        match = _HARMONY_COMMENTARY_HEADER_RE.search(text, pos)
        if not match:
            break
        name = match.group(1)
        brace = text.find("{", match.end())
        if brace == -1:
            break
        # Reject headers separated from `{` by non-whitespace/non-tag prose.
        between = _HARMONY_SPECIAL_RE.sub("", text[match.end():brace]).strip()
        if between:
            pos = match.end()
            continue
        try:
            parsed, end_idx = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            pos = match.end()
            continue
        if isinstance(parsed, dict):
            calls.append({
                "id": "",
                "type": "function",
                "function": {"name": name, "arguments": parsed},
            })
        pos = end_idx
    return calls


def _extract_bare_tool_call(
    text: str,
    tools: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Recover a bare argument JSON object (e.g. `{"path": ..., "content": ...}`)
    when it covers the entire message and uniquely matches one declared tool schema.
    """
    if not text or not tools:
        return []
    raw = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        raw = fenced.group(1).strip()
    if not (raw.startswith("{") and raw.endswith("}")):
        return []
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(obj, dict) or not obj:
        return []
    # Never treat a chat response wrapper as a tool call.
    if set(obj.keys()) == {"response"}:
        return []

    obj_keys = set(obj.keys())
    matches: List[str] = []
    for definition in tools:
        fn = definition.get("function") if isinstance(definition, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") or {}
        if not isinstance(params, dict):
            continue
        required = set(params.get("required") or [])
        props = set((params.get("properties") or {}).keys())
        if not required or not props:
            continue
        if required.issubset(obj_keys) and obj_keys.issubset(props):
            matches.append(name)

    if len(matches) != 1:
        return []
    return [{
        "id": "",
        "type": "function",
        "function": {"name": matches[0], "arguments": obj},
    }]


def _strip_harmony_channels(text: str) -> str:
    """Keep the Harmony final channel; drop analysis, commentary wrappers, and assistantfinal leaks."""
    if not text:
        return text
    cleaned = text
    final_marker = "<|channel|>final<|message|>"
    if final_marker in cleaned:
        cleaned = cleaned.rsplit(final_marker, 1)[-1]
        cleaned = re.split(r"<\|(?:return|end|start)\|>", cleaned, maxsplit=1)[0]
    elif "<|channel|>analysis" in cleaned or "<|channel|>commentary" in cleaned:
        cleaned = re.sub(
            r"<\|channel\|>analysis(?:<\|message\|>)?.*?(?:<\|end\|>|$)",
            "",
            cleaned,
            flags=re.DOTALL,
        )
        cleaned = re.sub(
            r"(?:<\|start\|>assistant)?<\|channel\|>commentary.*?(?:<\|call\|>|<\|end\|>|$)",
            "",
            cleaned,
            flags=re.DOTALL,
        )
    elif "assistantfinal" in cleaned:
        cleaned = cleaned.rsplit("assistantfinal", 1)[-1]
        if cleaned.startswith("|json"):
            cleaned = cleaned[5:]
        cleaned = cleaned.strip()
        if cleaned.startswith("{"):
            try:
                obj = json.loads(cleaned)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("response"), str):
                cleaned = obj["response"]
    else:
        return text
    return _HARMONY_SPECIAL_RE.sub("", cleaned).strip()


def _optional_metal_lease(op_name: str):
    try:
        from core.supervisor import DEFAULT_SOCKET_PATH, get_active_supervisor, metal_lease
        wait_s = getattr(config, "METAL_LEASE_WAIT_SECONDS", 5.0)
        sup = get_active_supervisor()
        if sup is not None:
            if sup.lease.owns_socket or sup.lease._socket_is_live():
                return metal_lease(owner="mlx-inference", deadline_s=120.0, op_name=op_name, wait_timeout=wait_s)
        elif DEFAULT_SOCKET_PATH.exists():
            return metal_lease(owner="mlx-inference", deadline_s=120.0, op_name=op_name, wait_timeout=wait_s)
    except Exception:
        pass
    return nullcontext()

class ModelResidencyManager:
    _instance = None
    _model = None
    _tokenizer = None
    _processor = None
    _model_name = None
    _lru_cache = None
    _wired_limit_mb = 0.0

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelResidencyManager, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model_name = model_name or os.getenv("NOVA_MODEL", config.DEFAULT_MODEL)
        self.backend = config.MODEL_BACKEND
        self.session_id = os.getenv("NOVA_SESSION_ID") or getattr(self, "session_id", None) or f"nova:{uuid.uuid4().hex[:12]}"
        self._last_load_error: Optional[str] = None
        if self.backend == "omlx":
            self._ensure_loaded()
        else:
            self._last_load_error = self._unsupported_backend_error(self.backend)

    @staticmethod
    def _unsupported_backend_error(backend: str) -> str:
        return (
            f"unsupported inference backend '{backend}'; "
            f"Nova-Claw requires EVR Universe at {config.OMLX_URL}"
        )

    def is_model_loaded(self) -> bool:
        if self.backend == "omlx":
            return bool(ModelResidencyManager._model_name and ModelResidencyManager._model_name == self.model_name)
        return ModelResidencyManager._model is not None

    @classmethod
    def reset_residency(cls) -> None:
        cls._model = None
        cls._tokenizer = None
        cls._processor = None
        cls._model_name = None
        cls._lru_cache = None
        gc.collect()

    def switch_model(self, model_name: str, backend: Optional[str] = None) -> None:
        requested_backend = (backend or self.backend).lower()
        if self.is_model_loaded() and (self.model_name != model_name or self.backend != requested_backend):
            self.reset_residency()
        self.model_name = model_name
        self.backend = requested_backend

    def _ensure_loaded(self) -> bool:
        """Verify the EVR Universe runtime is selected. EVR serves weights remotely."""
        self._last_load_error = None
        if self.backend != "omlx":
            self._last_load_error = self._unsupported_backend_error(self.backend)
            return False
        ModelResidencyManager._model_name = self.model_name
        return True

    def ensure_resident(self) -> bool:
        return self._ensure_loaded()

    def start_residency_watchdog(self) -> None:
        """Keeps weights alive in process memory."""
        self._ensure_loaded()

    def stop_residency_watchdog(self) -> None:
        pass

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Execute inference through EVR Universe with tool-call parsing and optional SSE streaming."""
        if self.backend != "omlx":
            raise RuntimeError(self._last_load_error or "Nova-Claw requires EVR Universe")
        return self._chat_omlx(messages, tools, max_tokens, temperature, stream=stream, on_token=on_token)

    @staticmethod
    def _resolve_omlx_api_key() -> str:
        """Resolve the EVR Universe API key without exposing it to prompts or logs.

        Precedence: OMLX_API_KEY env → ~/.evr/auth_token → legacy ~/.omlx/settings.json.
        The legacy key is only usable for a non-EVR endpoint; it can never authenticate
        against EVR Universe at :8080.
        """
        env_key = os.getenv("OMLX_API_KEY")
        if env_key and env_key.strip():
            return env_key.strip()
        evr_token = os.path.join(os.path.expanduser("~"), ".evr", "auth_token")
        try:
            with open(evr_token, "r", encoding="utf-8") as fh:
                token = fh.read().strip()
                if token:
                    return token
        except OSError:
            pass
        if ":8080" in getattr(config, "OMLX_URL", ""):
            # Never let an unrelated legacy oMLX key authenticate against EVR Universe.
            return ""
        return (getattr(config, "OMLX_API_KEY", "") or "").strip()


    @staticmethod
    def _sanitize_omlx_detail(text: str, api_key: str) -> str:
        cleaned = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", text or "", flags=re.IGNORECASE)
        if api_key:
            cleaned = cleaned.replace(api_key, "[REDACTED]")
        return cleaned

    def _probe_omlx_status(self) -> Dict[str, Any]:
        """Probe EVR Universe and classify availability, auth, endpoint, timeout, or protocol state."""
        api_key = self._resolve_omlx_api_key()
        try:
            req = urllib.request.Request(
                f"{config.OMLX_URL}/v1/models",
                headers={
                    **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                },
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                return {
                    "status": "protocol_error",
                    "model": None,
                    "detail": "EVR Universe returned an invalid /v1/models response",
                }
            models = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict) and m.get("id")]
            if not models:
                return {
                    "status": "protocol_error",
                    "model": None,
                    "detail": "EVR Universe returned no models at /v1/models",
                }
            non_chat_tokens = ("embed", "bge-", "e5-", "minilm", "rerank", "whisper", "kokoro", "tts", "flux", "sdxl", "diffusion")
            chat_models = [
                m for m in models
                if m.lower() != "nova-claw" and not any(tok in m.lower() for tok in non_chat_tokens)
            ]
            if not chat_models:
                return {
                    "status": "protocol_error",
                    "model": None,
                    "detail": "EVR Universe advertised only non-chat models at /v1/models",
                }
            preferred = [self.model_name]
            for entry in getattr(config, "MODEL_CATALOG", {}).values():
                omlx_id = entry.get("omlx_id")
                if omlx_id:
                    preferred.append(omlx_id)
            selected = next((p for p in preferred if p in chat_models), chat_models[0])
            return {"status": "available", "model": selected, "models": chat_models, "detail": ""}
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                return {
                    "status": "auth_error",
                    "http_status": exc.code,
                    "model": None,
                    "detail": f"EVR Universe authentication failed (HTTP {exc.code}): check ~/.evr/auth_token",
                }
            if exc.code == 404:
                return {
                    "status": "endpoint_error",
                    "http_status": exc.code,
                    "model": None,
                    "detail": f"EVR Universe endpoint/API compatibility error (HTTP {exc.code}) at {config.OMLX_URL}/v1/models",
                }
            return {
                "status": "endpoint_error",
                "http_status": exc.code,
                "model": None,
                "detail": f"EVR Universe HTTP error ({exc.code}) at {config.OMLX_URL}/v1/models",
            }
        except TimeoutError:
            return {
                "status": "timeout",
                "model": None,
                "detail": f"EVR Universe unresponsive (timed out) at {config.OMLX_URL}",
            }
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                return {
                    "status": "timeout",
                    "model": None,
                    "detail": f"EVR Universe unresponsive (timed out) at {config.OMLX_URL}",
                }
            return {
                "status": "unavailable",
                "model": None,
                "detail": f"EVR Universe unavailable at {config.OMLX_URL}",
            }
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            return {
                "status": "protocol_error",
                "model": None,
                "detail": "EVR Universe returned an invalid response",
            }

    @staticmethod
    def _consume_sse_stream(
        response: Any,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Consume an OpenAI-compatible SSE stream, emitting text tokens live while assembling delta.tool_calls."""
        content_parts: List[str] = []
        tool_slots: Dict[int, Dict[str, str]] = {}
        usage: Dict[str, Any] = {}
        role = "assistant"
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                continue
            if delta.get("role"):
                role = str(delta["role"])
            piece = delta.get("content")
            if piece:
                text_piece = str(piece)
                content_parts.append(text_piece)
                if on_token is not None:
                    on_token(text_piece)
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0))
                slot = tool_slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = str(fn["name"])
                if fn.get("arguments"):
                    slot["arguments"] += str(fn["arguments"])

        assembled_calls = [
            {
                "id": slot["id"] or f"call_{idx}",
                "type": "function",
                "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"},
            }
            for idx, slot in sorted(tool_slots.items())
            if slot["name"]
        ]
        return {
            "choices": [{
                "message": {
                    "role": role,
                    "content": "".join(content_parts),
                    **({"tool_calls": assembled_calls} if assembled_calls else {}),
                }
            }],
            "usage": usage,
        }

    def _chat_omlx(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: float,
        stream: bool = False,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Call EVR Universe without exposing its API key to prompts, logs, or traces."""
        want_stream = bool(stream or on_token is not None)
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if want_stream:
            payload["stream"] = True
        if tools:
            payload["tools"] = tools

        api_key = self._resolve_omlx_api_key()
        session_id = getattr(self, "session_id", None) or os.getenv("NOVA_SESSION_ID")
        if not session_id:
            session_id = f"nova:{uuid.uuid4().hex[:12]}"
            self.session_id = session_id
        trace_id = (getattr(self, "current_trace_id", None) or "").strip()
        task_id = (getattr(self, "current_task_id", None) or "").strip()
        req_headers = {
            "Content-Type": "application/json",
            "X-EVR-Agent": "nova-claw",
            "X-EVR-Session": session_id,
        }
        if trace_id:
            req_headers["X-EVR-Trace"] = trace_id
        if task_id:
            req_headers["X-EVR-Task"] = task_id
        if api_key:
            req_headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            f"{config.OMLX_URL}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        started = time.time()
        req_timeout = int(os.getenv("NOVA_OMLX_TIMEOUT", "300"))
        if config.is_grok_model_id(self.model_name) and not os.getenv("NOVA_OMLX_TIMEOUT"):
            req_timeout = 3600
        try:
            with urllib.request.urlopen(request, timeout=req_timeout) as response:
                ctype = str(getattr(response, "headers", {}).get("Content-Type", "") or "").lower()
                if want_stream and "text/event-stream" in ctype:
                    result = self._consume_sse_stream(response, on_token=on_token)
                else:
                    raw_body = response.read().decode("utf-8")
                    if want_stream and raw_body.lstrip().startswith("data:"):
                        result = self._consume_sse_stream(raw_body.splitlines(), on_token=on_token)
                    else:
                        result = json.loads(raw_body)
                        if on_token is not None and isinstance(result, dict):
                            ch = (result.get("choices") or [{}])[0]
                            msg_obj = ch.get("message") if isinstance(ch, dict) else {}
                            if isinstance(msg_obj, dict) and msg_obj.get("content") and not msg_obj.get("tool_calls"):
                                on_token(str(msg_obj["content"]))
        except urllib.error.HTTPError as exc:
            raw_detail = exc.read().decode("utf-8", errors="replace")[:1000]
            detail = self._sanitize_omlx_detail(raw_detail, api_key)
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"EVR Universe authentication failed (HTTP {exc.code}): check ~/.evr/auth_token"
                ) from exc
            if exc.code == 404:
                raise RuntimeError(
                    f"EVR Universe endpoint/API compatibility error (HTTP 404, model='{self.model_name}') at {config.OMLX_URL}/v1/chat/completions: {detail}"
                ) from exc
            raise RuntimeError(f"EVR Universe request failed ({exc.code}, model='{self.model_name}'): {detail}") from exc
        except TimeoutError as exc:
            raise RuntimeError(f"EVR Universe request timed out at {config.OMLX_URL}; cold model loads may still be active") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise RuntimeError(f"EVR Universe request timed out at {config.OMLX_URL}; cold model loads may still be active") from exc
            reason = self._sanitize_omlx_detail(str(exc.reason), api_key)
            raise RuntimeError(f"EVR Universe is unavailable at {config.OMLX_URL}: {reason}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(f"EVR Universe returned an invalid response: {exc}") from exc

        if not isinstance(result, dict) or not isinstance(result.get("choices"), list) or not result["choices"]:
            raise RuntimeError("EVR Universe returned a malformed chat response: no choices")
        choice = result["choices"][0]
        if not isinstance(choice, dict):
            raise RuntimeError("EVR Universe returned a malformed chat response: invalid choice")
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise RuntimeError("EVR Universe returned a malformed chat response: invalid message")
        tool_calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"EVR Universe returned invalid tool-call arguments for '{function.get('name', '')}'"
                    ) from exc
            tool_calls.append({
                "id": call.get("id", ""),
                "type": "function",
                "function": {
                    "name": function.get("name", ""),
                    "arguments": arguments,
                },
            })

        content = message.get("content", "") or ""
        if not tool_calls and content:
            extracted = self._extract_tool_calls(content)
            if not extracted:
                extracted = _extract_harmony_tool_calls(content)
            if extracted:
                tool_calls = extracted
                content = ""
        if content:
            content = _strip_harmony_channels(content)
        if not tool_calls and content and tools:
            bare_extracted = _extract_bare_tool_call(content, tools)
            if bare_extracted:
                tool_calls = bare_extracted
                content = ""
        if not tool_calls and not content:
            raise RuntimeError(
                f"EVR Universe returned an empty assistant message for model '{self.model_name}'"
            )

        usage = result.get("usage") or {}
        elapsed = max(0.001, time.time() - started)
        eval_count = int(usage.get("completion_tokens") or 0)
        tok_per_sec = round(eval_count / elapsed, 1) if eval_count > 0 else 0.0
        return {
            "message": {
                "role": message.get("role", "assistant"),
                "content": content,
                "tool_calls": tool_calls,
            },
            "eval_count": eval_count,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "tokens_per_sec": tok_per_sec,
            "duration_sec": round(elapsed, 2),
        }

    def _extract_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Parses JSON tool call objects (including nested arguments) generated by local models."""
        tool_calls = []
        decoder = json.JSONDecoder()
        idx = 0
        while idx < len(text):
            brace = text.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end_idx = decoder.raw_decode(text, brace)
                if isinstance(obj, dict):
                    if isinstance(obj.get("tool_calls"), list):
                        for entry in obj["tool_calls"]:
                            if not isinstance(entry, dict):
                                continue
                            fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
                            fname = fn.get("name") or fn.get("tool")
                            fargs = fn.get("arguments", {})
                            if isinstance(fargs, str):
                                try:
                                    fargs = json.loads(fargs)
                                except Exception:
                                    continue
                            if isinstance(fname, str) and isinstance(fargs, dict):
                                tool_calls.append({"function": {"name": fname, "arguments": fargs}})
                    else:
                        name = obj.get("tool") or obj.get("name")
                        args = obj.get("arguments")
                        if isinstance(name, str) and isinstance(args, dict):
                            tool_calls.append({"function": {"name": name, "arguments": args}})
                idx = end_idx
            except Exception:
                idx = brace + 1

        # Qwen3.5 may emit its native XML function-call format instead of JSON.
        xml_call = re.compile(
            r"<tool_call>\s*<function=([A-Za-z0-9_]+)>(.*?)</function>\s*</tool_call>",
            re.DOTALL | re.IGNORECASE,
        )
        xml_param = re.compile(
            r"<parameter=([A-Za-z0-9_]+)>(.*?)</parameter>",
            re.DOTALL | re.IGNORECASE,
        )
        for name, body in xml_call.findall(text):
            arguments = {}
            for key, value in xml_param.findall(body):
                value = html.unescape(value.strip())
                try:
                    arguments[key] = json.loads(value)
                except json.JSONDecodeError:
                    arguments[key] = value
            tool_calls.append({"function": {"name": name, "arguments": arguments}})

        # Gemma 4 native tool-call format: <|tool_call>call:name{key:<|"|>val<|"|>}<tool_call|>
        tool_calls.extend(self._extract_gemma4_tool_calls(text))

        return tool_calls

    @staticmethod
    def _parse_gemma4_args(raw_args: str) -> Optional[Dict[str, Any]]:
        # Step 1: Replace <|"|>...<|"|> literals with standard JSON-escaped strings.
        out: List[str] = []
        i = 0
        n = len(raw_args)
        delim = '<|"|>'
        while i < n:
            if raw_args.startswith(delim, i):
                end = raw_args.find(delim, i + len(delim))
                if end == -1:
                    return None
                out.append(json.dumps(raw_args[i + len(delim):end]))
                i = end + len(delim)
            else:
                out.append(raw_args[i])
                i += 1
        normalized = "".join(out)
        # Step 2: Quote unquoted object keys outside JSON string literals.
        parts = re.split(r'("(?:\\.|[^"\\])*")', normalized)
        for idx in range(0, len(parts), 2):
            parts[idx] = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', parts[idx])
        try:
            parsed = json.loads("".join(parts))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _extract_gemma4_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        calls: List[Dict[str, Any]] = []
        pattern = re.compile(
            r'(?:<\|tool_call>|<tool_call>)\s*call:([A-Za-z0-9_]+)(\{.*?\})\s*(?:<tool_call\|>|<\|tool_call\|>|</tool_call>)',
            re.DOTALL,
        )
        for name, raw_args in pattern.findall(text):
            args = self._parse_gemma4_args(raw_args)
            if args is not None:
                calls.append({"function": {"name": name, "arguments": args}})
        return calls


_CANNED_MARKERS = (
    '"action":"send_osc"',
    '"event":"start_',
    '"action": "send_osc"',
)


def _looks_canned(text: str) -> bool:
    compact = re.sub(r"\s+", "", (text or "").lower())
    if compact.startswith('{"action"') or compact.startswith("{'action'"):
        return True
    return any(marker.replace(" ", "") in compact for marker in _CANNED_MARKERS)


def diagnose_evr_generation(
    model_name: Optional[str] = None,
    *,
    prompt: str = "Reply with exactly: pong",
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe EVR Universe with one tiny generation and report observable defects.

    Never raises: callers (claw doctor, self_inspect) treat a failure as a report,
    not an exception. Detects auth/transport failures, unadvertised models, empty
    or canned placeholder output, broken non-ASCII text, missing usage, and zero
    completion tokens.
    """
    model = model_name or config.DEFAULT_MODEL
    request_timeout = float(timeout if timeout is not None else os.getenv("NOVA_EVR_DIAG_TIMEOUT", "60"))
    report: Dict[str, Any] = {
        "ok": False,
        "model": model,
        "endpoint": config.OMLX_URL,
        "status": "unknown",
        "issues": [],
        "warnings": [],
        "sample": "",
    }
    manager = ModelResidencyManager.__new__(ModelResidencyManager)
    manager.model_name = model
    probe = manager._probe_omlx_status()
    if probe.get("status") != "available":
        report["status"] = str(probe.get("status") or "unavailable")
        report["issues"].append(report["status"])
        report["detail"] = probe.get("detail", "")
        return report

    advertised = list(probe.get("models") or [])
    if advertised and model not in advertised:
        report["issues"].append("unadvertised_model")

    api_key = ModelResidencyManager._resolve_omlx_api_key()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{config.OMLX_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-EVR-Agent": "nova-claw",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=request_timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        report["status"] = "auth_error" if exc.code in (401, 403) else "http_error"
        report["issues"].append(report["status"])
        report["detail"] = f"HTTP {exc.code}"
        return report
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        report["status"] = "unavailable"
        report["issues"].append("unavailable")
        report["detail"] = str(getattr(exc, "reason", exc))
        return report
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        report["status"] = "protocol_error"
        report["issues"].append("protocol_error")
        report["detail"] = str(exc)
        return report

    report["status"] = "reachable"
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices:
        report["issues"].append("malformed_response")
        return report
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = str(message.get("content") or "")
    report["sample"] = content[:200]
    report["finish_reason"] = choice.get("finish_reason")

    if not content.strip():
        report["issues"].append("empty_response")
    elif _looks_canned(content):
        report["issues"].append("canned_placeholder")
    if "\ufffd" in content or any(ord(ch) < 9 for ch in content):
        report["issues"].append("non_ascii_output")

    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        report["warnings"].append("missing_usage")
    else:
        completion = usage.get("completion_tokens")
        report["completion_tokens"] = completion
        if not completion:
            report["warnings"].append("zero_completion_tokens")
    if report["finish_reason"] == "length":
        report["warnings"].append("finish_reason_length")

    report["ok"] = not report["issues"]
    return report
