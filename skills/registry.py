#!/usr/bin/env python3
"""
Nova-Claw - Dynamic Skill & Plugin Registry
Allows hot-loading, listing, and dynamic execution of tools & autonomous plugins.
"""

import os
import sys
import importlib.util
import time
from pathlib import Path
from typing import Dict, Any, Callable, List, Optional
import config

_FAILED_STATUS_MARKERS = (
    "[Status: BLOCKED",
    "[Status: FAILED",
    "[Status: TIMEOUT",
    "[Status: CANCELED",
)


def is_tool_result_success(result: Any) -> bool:
    text = str(result or "").lstrip()
    if text.startswith("Error:"):
        return False
    return not any(marker in text for marker in _FAILED_STATUS_MARKERS)


class Skill:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Any],
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def to_ollama_definition(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }

class SkillRegistry:
    def __init__(self, skills_dir: Optional[Path] = None):
        self.skills_dir = skills_dir or config.SKILLS_DIR
        self._skills: Dict[str, Skill] = {}
        if config.ENABLE_EXTERNAL_SKILLS:
            self.load_all_skills()

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def list_definitions(self) -> List[Dict[str, Any]]:
        return [s.to_ollama_definition() for s in self._skills.values()]

    # Stable, minimal core toolset for coding/workspace turns (kept sorted for KV prefix stability).
    _CORE_TOOL_NAMES = (
        "edit_file",
        "grep_content",
        "list_directory",
        "read_file",
        "run_terminal_command",
        "search_index",
        "write_file",
    )

    _ACTION_CUES = (
        "open", "close", "quit", "run", "exec", "execute", "read", "write", "edit",
        "patch", "fix", "build", "create", "delete", "remove", "search", "find",
        "grep", "list", "inspect", "check", "verify", "test", "debug", "refactor",
        "save", "note", "obsidian", "vault", "vrchat", "avatar", "blender", "audio",
        "volume", "play", "pause", "screenshot", "notify", "todo", "memory", "fetch",
        "url", "web", "online", "install", "plugin", "skill", "mcp", "ltx", "takeover",
        "delegate", "subtask", "status", "health", "clean", "caches", "file", "folder",
        "dir", "directory", "repo", "codebase", "git", "terminal", "shell", "command",
        "generate", "story", "poem", "game", "sync", "import", "docx", "research",
        "cascade", "lexicon", "gloss", "trajectory",
        "smack", "synonym", "thesaurus", "synonymize", "define", "webster",
        "ideas", "connections", "link", "crawl",
        "weather", "wether", "forecast", "temperature", "news", "latest",
        "currently", "today", "price", "stock", "score", "lookup", "urban",
        "brightkb", "kb", "howto", "how-to", "knowledge",
    )

    def select_definitions(
        self,
        prompt: str,
        intent: str = "",
        max_tools: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return a bounded, KV-cache-friendly subset of tool definitions for a turn.

        - Pure Q&A / conversational turns with no action or workspace cues receive `[]`
          so the model skips ~6,000 tokens of unused tool schemas.
        - Action / coding turns receive a small, stable Core set plus top-K matched
          domain skills (capped at `max_tools`).
        - Set `NOVA_EXPOSE_ALL_TOOLS=1` to expose all registered tools.
        """
        if os.environ.get("NOVA_EXPOSE_ALL_TOOLS", "").strip().lower() in ("1", "true", "yes"):
            return self.list_definitions()

        import re as _re

        text = (prompt or "").strip()
        low = text.lower()
        has_path_or_url = bool(
            _re.search(r"(https?://|~/|/\w|\.\w{1,5}\b)", text)
        )
        has_action_cue = any(
            _re.search(r"\b" + _re.escape(cue) + r"\b", low) is not None
            for cue in self._ACTION_CUES
        )

        # Tier 0: pure conversational / conceptual Q&A -> 0 tool schemas.
        if (
            intent in ("exploratory", "evaluation", "trivial", "explicit", "")
            and not has_path_or_url
            and not has_action_cue
        ):
            return []

        # Tier 1: stable Core set + top-K matched domain skills, sorted for KV prefix stability.
        selected: Dict[str, Skill] = {}
        for name in self._CORE_TOOL_NAMES:
            skill = self._skills.get(name)
            if skill is not None:
                selected[name] = skill

        # Always include search_online for live/temporal/weather/news queries even if the word "search" isn't used.
        live_cues = ("weather", "wether", "forecast", "temperature", "news", "latest", "currently", "right now", "today", "price", "stock")
        if any(c in low for c in live_cues) and "search_online" in self._skills:
            selected["search_online"] = self._skills["search_online"]

        # Always include BrightKB utility-belt tools when offline knowledge/how-to cues appear.
        kb_cues = ("brightkb", "kb", "howto", "how-to", "how to", "knowledge base")
        if any(_re.search(r"\b" + _re.escape(c) + r"\b", low) for c in kb_cues):
            for kb_tool in ("brightkb_query", "brightkb_howto"):
                if kb_tool in self._skills:
                    selected[kb_tool] = self._skills[kb_tool]
            if any(c in low for c in ("brightkb", "status", "module", "modules", "packs")) and "brightkb_status" in self._skills:
                selected["brightkb_status"] = self._skills["brightkb_status"]

        budget = max(len(selected), int(max_tools))
        for skill in self.match_skills(text, top_k=budget):
            if len(selected) >= budget:
                break
            selected.setdefault(skill.name, skill)

        return [selected[name].to_ollama_definition() for name in sorted(selected)]

    def match_skills(self, prompt: str, top_k: int = 3) -> List[Skill]:
        """Autonomously match relevant skills from natural-language intent without '/' commands."""
        import re as _re
        stop = {"a", "an", "the", "to", "for", "of", "in", "on", "with", "and", "or", "is", "are", "my", "me", "it", "do"}
        q_tokens = {t for t in _re.findall(r"[a-z0-9]+", str(prompt or "").lower()) if len(t) > 1 and t not in stop}
        if not q_tokens:
            return []
        scored: List[tuple[int, Skill]] = []
        for skill in self._skills.values():
            name_tokens = {t for t in _re.findall(r"[a-z0-9]+", skill.name.lower()) if t not in stop}
            desc_tokens = {t for t in _re.findall(r"[a-z0-9]+", skill.description.lower()) if len(t) > 1 and t not in stop}
            props = (skill.parameters or {}).get("properties", {})
            prop_tokens = {
                t
                for k, v in props.items()
                for t in _re.findall(r"[a-z0-9]+", f"{k} {v.get('description', '')}".lower())
                if len(t) > 1 and t not in stop
            }
            score = 3 * len(q_tokens & name_tokens) + 2 * len(q_tokens & desc_tokens) + len(q_tokens & prop_tokens)
            if score > 0:
                scored.append((score, skill))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [skill for _, skill in scored[:max(1, top_k)]]

    def execute(self, name: str, args: Dict[str, Any], observer: Optional[Callable[[Dict[str, Any]], None]] = None) -> str:
        started = time.monotonic()
        event = {"tool": name, "valid": False, "success": False}
        skill = self._skills.get(name)
        if not skill:
            result = f"Error: Tool '{name}' not found. Available tools: {list(self._skills.keys())}"
            event["error"] = result
            return self._finish_tool_event(event, result, started, observer)
        error = self._validate_args(skill, args)
        if error:
            event["error"] = error
            return self._finish_tool_event(event, error, started, observer)
        try:
            res = skill.handler(**args)
            result = str(res)
            event["valid"] = True
            event["success"] = is_tool_result_success(result)
            return self._finish_tool_event(event, result, started, observer)
        except Exception as e:
            result = f"Error executing tool '{name}': {e}"
            event["valid"] = True
            event["error"] = result
            return self._finish_tool_event(event, result, started, observer)

    @staticmethod
    def _validate_args(skill: Skill, args: Dict[str, Any]) -> Optional[str]:
        if not isinstance(args, dict):
            return f"Error: Tool '{skill.name}' arguments must be a JSON object."
        schema = skill.parameters or {}
        missing = [key for key in schema.get("required", []) if key not in args]
        if missing:
            return f"Error: Tool '{skill.name}' is missing required argument(s): {', '.join(missing)}."
        for key, value in args.items():
            definition = schema.get("properties", {}).get(key)
            if definition is None and schema.get("additionalProperties") is False:
                return f"Error: Tool '{skill.name}' received unknown argument '{key}'."
            definition = definition or {}
            expected = definition.get("type")
            if expected == "string" and not isinstance(value, str):
                return f"Error: Tool '{skill.name}' argument '{key}' must be a string."
            if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                return f"Error: Tool '{skill.name}' argument '{key}' must be an integer."
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if "minimum" in definition and value < definition["minimum"]:
                    return f"Error: Tool '{skill.name}' argument '{key}' must be at least {definition['minimum']}."
                if "maximum" in definition and value > definition["maximum"]:
                    return f"Error: Tool '{skill.name}' argument '{key}' must be at most {definition['maximum']}."
            if expected == "object" and not isinstance(value, dict):
                return f"Error: Tool '{skill.name}' argument '{key}' must be an object."
            allowed = definition.get("enum")
            if allowed is not None and value not in allowed:
                return f"Error: Tool '{skill.name}' argument '{key}' must be one of: {', '.join(map(str, allowed))}."
        return None

    @staticmethod
    def _finish_tool_event(event, result, started, observer):
        event["duration_ms"] = round((time.monotonic() - started) * 1000, 2)
        if observer:
            observer({**event, "result": result[:4000]})
        return result

    def load_skill_file(self, file_path: Path) -> bool:
        if not file_path.suffix == ".py":
            return False
        module_name = f"nova_skill_{file_path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, str(file_path))
            if not spec or not spec.loader:
                return False
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)

            if hasattr(mod, "get_skill"):
                skill = mod.get_skill()
                if isinstance(skill, Skill):
                    self.register(skill)
                    return True
        except Exception as e:
            print(f"Warning: Failed to load skill from {file_path}: {e}")
        return False

    def load_all_skills(self) -> int:
        count = 0
        if self.skills_dir.exists():
            for p in self.skills_dir.glob("*.py"):
                if self.load_skill_file(p):
                    count += 1
        return count
