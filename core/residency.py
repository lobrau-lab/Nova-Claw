#!/usr/bin/env python3
"""
Nova-Claw - Native Apple Silicon MLX Model Residency Engine
Loads and permanently pins MLX models (e.g. Qwen3-14B-4bit) in Unified Memory (Metal).
Zero HTTP overhead, zero-copy unified memory weight sharing, zero eviction.
"""

import sys
import os
import json
import re
import time
import html
import gc
from contextlib import nullcontext
import urllib.error
import urllib.request
from typing import Dict, Any, Optional, List, Tuple
import config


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
        self._last_load_error: Optional[str] = None
        # Embedded weights load on the first real inference, not when tools are inspected.
        if self.backend != "embedded":
            self._ensure_loaded()

    def is_model_loaded(self) -> bool:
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
        """Loads model into 32GB Unified Memory and pins it."""
        self._last_load_error = None
        if self.backend == "omlx":
            ModelResidencyManager._model_name = self.model_name
            return True
        if self.backend == "embedded":
            return self._ensure_embedded_loaded()
        if self.is_model_loaded():
            return True

        from core.model_manager import check_model_requirements
        requirements = check_model_requirements(self.model_name, backend=self.backend)
        if not requirements["ok"]:
            self._last_load_error = requirements.get("reason") or f"model requirements not met for '{self.model_name}'"
            print(f"⚠️ [Model Guard] Refusing '{self.model_name}': {requirements}")
            return False

        print(f"⚡ [MLX Engine] Pinning '{self.model_name}' into Apple Silicon Unified RAM...")
        start_t = time.time()
        try:
            # Avoid triggering large network downloads during status/startup; use cached snapshot only.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import mlx.core as mx
            from mlx_lm import load
            from mlx_lm.models.cache import LRUPromptCache

            # Pin Metal working set to M5 hardware recommended limit for zero-eviction GPU neural acceleration
            dev_info = mx.device_info()
            rec_bytes = int(dev_info.get("max_recommended_working_set_size", 0))
            if rec_bytes > 0 and hasattr(mx, "set_wired_limit"):
                mx.set_wired_limit(rec_bytes)
                ModelResidencyManager._wired_limit_mb = rec_bytes / (1024 * 1024)

            ModelResidencyManager._model, ModelResidencyManager._tokenizer = load(self.model_name)
            ModelResidencyManager._model_name = self.model_name
            try:
                max_bytes = getattr(config, "KV_CACHE_MAX_BYTES", 1 << 63)
                max_slots = int(os.getenv("NOVA_KV_SLOTS", getattr(config, "KV_CACHE_SLOTS", 8)))
                ModelResidencyManager._lru_cache = LRUPromptCache(max_size=max_slots, max_bytes=max_bytes)
            except Exception:
                ModelResidencyManager._lru_cache = LRUPromptCache(max_size=8)
            load_dur = time.time() - start_t
            print(
                f"🟢 [MLX Engine] Model '{self.model_name}' locked in Unified RAM ({load_dur:.2f}s). "
                f"Zero-copy Metal + Wired Limit ({ModelResidencyManager._wired_limit_mb:.0f} MB) + KV Trie Cache active."
            )
            return True
        except ImportError as exc:
            self._last_load_error = f"backend package 'mlx_lm' is not installed: {exc}"
            print(f"⚠️ [MLX Engine] {self._last_load_error}")
            return False
        except Exception as e:
            self._last_load_error = f"could not load '{self.model_name}' via MLX: {e}"
            print(f"⚠️ [MLX Engine] {self._last_load_error}")
            return False

    def _ensure_embedded_loaded(self) -> bool:
        self._last_load_error = None
        if (
            ModelResidencyManager._model is not None
            and ModelResidencyManager._processor is not None
            and ModelResidencyManager._model_name == self.model_name
        ):
            return True
        from core.model_manager import check_model_requirements, resolve_local_model_path
        requirements = check_model_requirements(self.model_name, backend="embedded")
        if not requirements["ok"]:
            reason = requirements.get("reason") or f"model requirements not met for '{self.model_name}'"
            self._last_load_error = reason
            print(f"⚠️ [Model Guard] Refusing '{self.model_name}': {requirements}")
            return False
        load_target = resolve_local_model_path(self.model_name)
        print(f"⚡ [Embedded MLX] Loading '{load_target}' inside Nova...")
        start_t = time.time()
        try:
            from mlx_vlm import load
            model, processor = load(load_target)
            ModelResidencyManager._model = model
            ModelResidencyManager._processor = processor
            ModelResidencyManager._model_name = self.model_name
            print(f"🟢 [Embedded MLX] Model ready ({time.time() - start_t:.2f}s).")
            return True
        except ImportError as exc:
            self._last_load_error = f"mlx-vlm is unavailable in Nova's environment: {exc}"
            print(f"⚠️ [Embedded MLX] {self._last_load_error}")
        except Exception as exc:
            self._last_load_error = f"could not load '{self.model_name}': {exc}"
            print(f"⚠️ [Embedded MLX] {self._last_load_error}")
        return False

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
    ) -> Dict[str, Any]:
        """
        Executes native MLX inference with tool schema formatting and parsing.
        """
        if self.backend == "omlx":
            return self._chat_omlx(messages, tools, max_tokens, temperature)
        if self.backend == "embedded":
            try:
                return self._chat_embedded(messages, tools, max_tokens, temperature)
            except RuntimeError as exc:
                omlx_model = self._probe_omlx_model()
                if omlx_model:
                    prev_model = self.model_name
                    try:
                        self.model_name = omlx_model
                        return self._chat_omlx(messages, tools, max_tokens, temperature)
                    finally:
                        self.model_name = prev_model
                probe_err = getattr(self, "_last_omlx_probe_error", None)
                if probe_err:
                    raise RuntimeError(f"{exc}; {probe_err}") from exc
                raise

        if not self._ensure_loaded() or ModelResidencyManager._model is None or ModelResidencyManager._tokenizer is None:
            omlx_model = self._probe_omlx_model()
            if omlx_model:
                prev_model = self.model_name
                try:
                    self.model_name = omlx_model
                    return self._chat_omlx(messages, tools, max_tokens, temperature)
                finally:
                    self.model_name = prev_model
            detail = getattr(self, "_last_load_error", None) or f"MLX backend is unavailable for '{self.model_name}'"
            probe_err = getattr(self, "_last_omlx_probe_error", None)
            if probe_err:
                detail = f"{detail}; {probe_err}"
            raise RuntimeError(detail)

        from mlx_lm import generate

        tokenizer = ModelResidencyManager._tokenizer
        model = ModelResidencyManager._model

        # Augment system message with tool schemas if provided (deep-copy dicts to preserve KV prefix cache)
        formatted_messages = [dict(m) for m in messages]
        if tools:
            tools_json = json.dumps(tools, indent=2)
            tool_instruction = (
                f"\n\nAvailable tools (use strictly when needed):\n```json\n{tools_json}\n```\n"
                "To call a tool, respond with ONLY a JSON object in this format:\n"
                '{"tool": "<name>", "arguments": {<args>}}\n'
            )
            # Append to system message
            if formatted_messages and formatted_messages[0]["role"] == "system":
                formatted_messages[0]["content"] += tool_instruction
            else:
                formatted_messages.insert(0, {"role": "system", "content": tool_instruction})

        # Apply chat template
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                formatted_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            # Fallback simple prompt
            prompt = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in formatted_messages]) + "\nASSISTANT: "

        # Native Apple Metal Generation with Two-Level KV Prefix Trie Caching
        import copy
        import mlx.core as mx
        from mlx_lm.generate import stream_generate
        from mlx_lm.models.cache import make_prompt_cache
        try:
            from mlx_lm.sample_utils import make_sampler
            sampler = make_sampler(temp=temperature)
            gen_kwargs = {"sampler": sampler}
        except ImportError:
            gen_kwargs = {"temp": temperature}

        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        lru = ModelResidencyManager._lru_cache
        cache = None
        rest_tokens = prompt_tokens
        cached_count = 0
        start_gen = time.time()

        if lru is not None:
            cache, rest_tokens = lru.fetch_nearest_cache(self.model_name, prompt_tokens)
            if not rest_tokens:
                rest_tokens = prompt_tokens[-1:]
            cached_count = max(0, len(prompt_tokens) - len(rest_tokens))
        if cache is None:
            cache = make_prompt_cache(model)

        # Prefill uncached prompt tokens in chunks and snapshot KV state into LRUPromptCache
        if len(rest_tokens) > 1:
            # Snapshot 1: system+tools boundary so every turn reuses the 2,000+ token tool schema
            sys_len = 0
            if formatted_messages and formatted_messages[0].get("role") == "system" and hasattr(tokenizer, "apply_chat_template"):
                sys_str = tokenizer.apply_chat_template(formatted_messages[:1], tokenize=False, add_generation_prompt=False)
                sys_len = len(tokenizer.encode(sys_str, add_special_tokens=False))

            prefill_target = len(rest_tokens) - 1
            sys_rel = sys_len - cached_count
            cursor = 0
            if lru is not None and 0 < sys_rel < prefill_target:
                while cursor < sys_rel:
                    step_end = min(cursor + 2048, sys_rel)
                    model(mx.array(rest_tokens[cursor:step_end])[None], cache=cache)
                    mx.eval([c.state for c in cache])
                    cursor = step_end
                lru.insert_cache(self.model_name, prompt_tokens[:sys_len], copy.deepcopy(cache), cache_type="system")

            while cursor < prefill_target:
                step_end = min(cursor + 2048, prefill_target)
                model(mx.array(rest_tokens[cursor:step_end])[None], cache=cache)
                mx.eval([c.state for c in cache])
                cursor = step_end

            if lru is not None:
                lru.insert_cache(self.model_name, prompt_tokens[:-1], copy.deepcopy(cache), cache_type="user")
            rest_tokens = rest_tokens[-1:]

        chunks = []
        gen_tokens = 0
        gen_tps = 0.0
        prompt_tps = 0.0
        peak_gb = 0.0
        with _optional_metal_lease("mlx_chat"):
            for resp in stream_generate(
                model,
                tokenizer,
                prompt=rest_tokens,
                max_tokens=max_tokens,
                prompt_cache=cache,
                **gen_kwargs,
            ):
                chunks.append(resp.text)
                gen_tokens = getattr(resp, "generation_tokens", gen_tokens + 1)
                gen_tps = getattr(resp, "generation_tps", gen_tps)
                prompt_tps = getattr(resp, "prompt_tps", prompt_tps)
                peak_gb = getattr(resp, "peak_memory", peak_gb)

        raw_output = "".join(chunks)
        dur = max(1e-6, time.time() - start_gen)
        if not gen_tps and gen_tokens:
            gen_tps = gen_tokens / dur

        # Strip optional thinking blocks before extracting final response / tool calls
        cleaned = re.sub(r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)", "", raw_output, flags=re.DOTALL).strip()
        content = cleaned or raw_output.strip()
        tool_calls = self._extract_tool_calls(content)

        return {
            "message": {
                "role": "assistant",
                "content": content if not tool_calls else "",
                "tool_calls": tool_calls
            },
            "eval_count": gen_tokens or len(content.split()),
            "prompt_tokens": len(prompt_tokens),
            "cached_tokens": cached_count,
            "prompt_tps": round(prompt_tps, 1),
            "tokens_per_sec": round(gen_tps, 1),
            "peak_memory_gb": round(peak_gb, 2),
            "duration_sec": round(dur, 2),
        }

    @staticmethod
    def _resolve_omlx_api_key() -> str:
        """Resolve oMLX/evrd API key with OMLX_API_KEY env var taking precedence over config."""
        key = os.getenv("OMLX_API_KEY") or getattr(config, "OMLX_API_KEY", "") or ""
        if key:
            return key
        if ":8080" in getattr(config, "OMLX_URL", ""):
            evr_token = os.path.join(os.path.expanduser("~"), ".evr", "auth_token")
            try:
                with open(evr_token, "r", encoding="utf-8") as fh:
                    return fh.read().strip()
            except OSError:
                pass
        return ""

    @staticmethod
    def _sanitize_omlx_detail(text: str, api_key: str) -> str:
        cleaned = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", text or "", flags=re.IGNORECASE)
        if api_key:
            cleaned = cleaned.replace(api_key, "[REDACTED]")
        return cleaned

    def _probe_omlx_status(self) -> Dict[str, Any]:
        """Probe local oMLX server and classify availability, auth, endpoint, timeout, or protocol state."""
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
                    "detail": "oMLX returned an invalid /v1/models response",
                }
            models = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict) and m.get("id")]
            if not models:
                return {
                    "status": "protocol_error",
                    "model": None,
                    "detail": "oMLX returned no loaded models at /v1/models",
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
                    "detail": "oMLX advertised only non-chat models at /v1/models",
                }
            preferred = [self.model_name]
            for entry in getattr(config, "MODEL_CATALOG", {}).values():
                omlx_id = entry.get("omlx_id")
                if omlx_id:
                    preferred.append(omlx_id)
            selected = next((p for p in preferred if p in chat_models), chat_models[0])
            return {"status": "available", "model": selected, "detail": ""}
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                return {
                    "status": "auth_error",
                    "http_status": exc.code,
                    "model": None,
                    "detail": f"oMLX authentication failed (HTTP {exc.code}): check OMLX_API_KEY or ~/.omlx/settings.json",
                }
            if exc.code == 404:
                return {
                    "status": "endpoint_error",
                    "http_status": exc.code,
                    "model": None,
                    "detail": f"oMLX endpoint/API compatibility error (HTTP {exc.code}) at {config.OMLX_URL}/v1/models",
                }
            return {
                "status": "endpoint_error",
                "http_status": exc.code,
                "model": None,
                "detail": f"oMLX HTTP error ({exc.code}) at {config.OMLX_URL}/v1/models",
            }
        except TimeoutError:
            return {
                "status": "timeout",
                "model": None,
                "detail": f"oMLX server unresponsive (timed out) at {config.OMLX_URL}",
            }
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                return {
                    "status": "timeout",
                    "model": None,
                    "detail": f"oMLX server unresponsive (timed out) at {config.OMLX_URL}",
                }
            return {
                "status": "unavailable",
                "model": None,
                "detail": f"oMLX server unavailable at {config.OMLX_URL}",
            }
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            return {
                "status": "protocol_error",
                "model": None,
                "detail": "oMLX returned an invalid response",
            }

    def _probe_omlx_model(self) -> Optional[str]:
        """Return an available oMLX model ID if reachable and authenticated, else None (recording non-unavailable errors)."""
        self._last_omlx_probe_error = None
        probe = self._probe_omlx_status()
        if probe["status"] == "available":
            return probe["model"]
        if probe["status"] != "unavailable":
            self._last_omlx_probe_error = probe["detail"]
        return None

    def _chat_embedded(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Run MLX-VLM directly in this process; no model server is used."""
        if not self._ensure_embedded_loaded():
            detail = getattr(self, "_last_load_error", None) or "embedded MLX runtime is unavailable"
            raise RuntimeError(detail)

        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        formatted_messages = [
            {**message, "content": "" if message.get("content") is None else message.get("content")}
            for message in messages
        ]
        if tools:
            tool_instruction = (
                "\n\nAvailable tools (use strictly when needed):\n"
                f"```json\n{json.dumps(tools, indent=2)}\n```\n"
                'To call a tool, respond with ONLY a JSON object in this format:\n'
                '{"tool": "<name>", "arguments": {<args>}}\n'
            )
            if formatted_messages and formatted_messages[0].get("role") == "system":
                formatted_messages[0]["content"] += tool_instruction
            else:
                formatted_messages.insert(0, {"role": "system", "content": tool_instruction})

        prompt = apply_chat_template(
            ModelResidencyManager._processor,
            ModelResidencyManager._model.config,
            formatted_messages,
            num_images=0,
        )
        chunks = []
        last = None
        started = time.time()
        with _optional_metal_lease("mlx_embedded_chat"):
            for result in stream_generate(
                ModelResidencyManager._model,
                ModelResidencyManager._processor,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=False,
            ):
                chunks.append(result.text)
                last = result

        raw_output = "".join(chunks)
        cleaned = re.sub(
            r"(?:<think>.*?</think>|<\|channel\>thought.*?<channel\|>)",
            "",
            raw_output,
            flags=re.DOTALL,
        ).strip()
        tool_calls = self._extract_tool_calls(cleaned or raw_output)
        return {
            "message": {
                "role": "assistant",
                "content": cleaned if not tool_calls else "",
                "tool_calls": tool_calls,
            },
            "eval_count": getattr(last, "generation_tokens", 0) if last else 0,
            "prompt_tokens": getattr(last, "prompt_tokens", 0) if last else 0,
            "cached_tokens": getattr(last, "cached_tokens", 0) if last else 0,
            "prompt_tps": getattr(last, "prompt_tps", 0.0) if last else 0.0,
            "tokens_per_sec": getattr(last, "generation_tps", 0.0) if last else 0.0,
            "peak_memory_gb": getattr(last, "peak_memory", 0.0) if last else 0.0,
            "duration_sec": round(time.time() - started, 2),
        }

    def _chat_omlx(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Call oMLX without exposing its API key to prompts, logs, or traces."""
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload["tools"] = tools

        api_key = self._resolve_omlx_api_key()
        request = urllib.request.Request(
            f"{config.OMLX_URL}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
            method="POST",
        )
        started = time.time()
        req_timeout = int(os.getenv("NOVA_OMLX_TIMEOUT", "300"))
        try:
            with urllib.request.urlopen(request, timeout=req_timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw_detail = exc.read().decode("utf-8", errors="replace")[:1000]
            detail = self._sanitize_omlx_detail(raw_detail, api_key)
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"oMLX authentication failed (HTTP {exc.code}): check OMLX_API_KEY or ~/.omlx/settings.json"
                ) from exc
            if exc.code == 404:
                raise RuntimeError(
                    f"oMLX endpoint/API compatibility error (HTTP 404, model='{self.model_name}') at {config.OMLX_URL}/v1/chat/completions: {detail}"
                ) from exc
            raise RuntimeError(f"oMLX request failed ({exc.code}, model='{self.model_name}'): {detail}") from exc
        except TimeoutError as exc:
            raise RuntimeError(f"oMLX server unresponsive (timed out) at {config.OMLX_URL}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise RuntimeError(f"oMLX server unresponsive (timed out) at {config.OMLX_URL}") from exc
            reason = self._sanitize_omlx_detail(str(exc.reason), api_key)
            raise RuntimeError(f"oMLX is unavailable at {config.OMLX_URL}: {reason}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(f"oMLX returned an invalid response: {exc}") from exc

        choice = (result.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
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
            if extracted:
                tool_calls = extracted
                content = ""

        usage = result.get("usage") or {}
        return {
            "message": {
                "role": message.get("role", "assistant"),
                "content": content,
                "tool_calls": tool_calls,
            },
            "eval_count": usage.get("completion_tokens", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "tokens_per_sec": 0.0,
            "duration_sec": round(time.time() - started, 2),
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

    def _emulated_chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        user_text = messages[-1].get("content", "")
        low = user_text.lower()
        if "safari" in low and ("open" in low or "volume" in low):
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "function": {
                            "name": "computer_control",
                            "arguments": {"action": "open_app", "target": "Safari"}
                        }
                    }]
                }
            }
        return {
            "message": {
                "role": "assistant",
                "content": f"[Nova MLX Engine active for model {self.model_name}]"
            }
        }
