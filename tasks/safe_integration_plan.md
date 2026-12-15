# Action Plan: Safe Nova-Claw Integration

Authoritative runbook for hardening Nova-Claw's routing, rule validation, capability contracts, background service lifecycles, and safe onboarding of reusable helpers from `/Users/tk/Documents/py`.

## Operating Rules for Every Agent

Before changing anything:
1. Read relevant `AGENTS.md`.
2. Inspect Git status (`git status --short`). Do not overwrite unrelated in-progress changes.
3. Do not execute untrusted scripts.
4. Do not delete files; archive or move only with explicit approval.
5. Preserve existing Nova-Claw approval and Desktop-storage rules (`~/Desktop/DeepClaw_Notes` and `~/Desktop/Nova-Claw_Research`).
6. Make one scoped change at a time.
7. Add tests before enabling behavior.
8. Report: files changed, tests run, safety impact, rollback method, and remaining risks.

Required loop: `inspect → plan → edit → test → inspect diff → report`

---

## Execution Milestones (Recommended Batching)

| Milestone | Phases | Scope |
| --- | --- | --- |
| **M1 — Hardening** | **Phases 2–3** | `core/rules.py`, `config/rules.schema.json`, `core/static_router.py` (schema validation, explicit matchers + priorities, AST calculator, atomic non-overwriting Desktop notes) |
| **M2 — Engine & Registry** | **Phases 4 + 11** | `core/capabilities.py`, `core/tool_contracts.py`, `core/tool_loader.py`, `core/shadow_router.py` / declarative decision engine in **shadow mode** |
| **M3 — Safe Onboarding** | **Phases 1 + 5–8** | Quarantine `/Users/tk/Documents/py` with SHA-256 manifest → pure generators → single audio core → read-only VRChat/Blender → approved temp-collection Blender ops |
| **M4 — Consolidation & Rollout** | **Phases 9–10 + 12–13** | Single agent loop, `Service` lifecycle protocol, full security/regression suite, staged rollout (`Stage A` read-only → `Stage D` background) |

---

## Phase 1 — Quarantine Unsafe and Malformed Scripts
- **Goal:** Prevent accidental imports or capability discovery from seeing unsafe legacy files.
- **Quarantine root (outside active import path):**
  `/Users/tk/Documents/py-quarantine/{malformed,destructive,duplicate,platform-specific,demo-only,needs-review}/`
- **Do not delete originals** until the user confirms archival is complete.
- **Candidates:**
  - *Malformed:* `d11.py`, `decomp.py`, `logic.py`, `logic2.py`, `vrchat_v2.py`
  - *Destructive:* `mrclean.py`, `mrclean2.py`, `mrclean2 (1).py`, `verify_avatar.py`, `check_bones.py`, `check_vrchat_avatar.py`, `vrchat_clean.py`, `vrchat_final.py`, `vrchat_avatar_script.py`
  - *Duplicate:* `one.py.py`, `mrclean2 (1).py`, `guardian (1).py`, `stopwatch (1).py`, `acerecord (1).py`, `swarm (1).py`
  - *Platform-specific / unavailable dependency:* CUDA/Windows capture scripts (`2faz2cap.py`, `fazcap.py`, `assbug.py`, `fast_capture.py`, `v2b.py`), Linux-only `aether.py`, broken `socketd.py`, Blender-only scripts, old local LLM server scripts, unavailable audio device scripts.
- **Manifest entry:** `{"path": "...", "reason": "destructive|malformed|duplicate|platform_specific", "sha256": "...", "review_status": "quarantined", "replacement": null}`.
- **Acceptance criteria:** Nova-Claw never imports from `/Users/tk/Documents/py` automatically; every quarantined file has a reason and SHA-256 checksum; no original file is deleted; no malformed file is registered as a tool.

## Phase 2 — Add Nova-Claw Rule Schema Validation
- **Primary files:** `core/static_router.py`, `config.py`, `core/rules.py`, `config/rules.schema.json`, `static_rules.json` (if present).
- **Required fields:** `rule_id`, `version`, `enabled`, `priority`, `category`, `conditions`, `action` (`type`, `parameters`), `risk_tier`, `requires_approval`, `explanation`.
- **Reject:** missing/duplicate IDs, unknown action types, invalid priorities, arbitrary executable expressions, unrecognized risk tiers, malformed conditions, and rules that bypass approval.
- **Required APIs:** `RuleValidationError`, `load_rules()`, `validate_rule()`, `validate_rule_set()`, deterministic ordering, structured validation errors, disabled-rule handling. Never silently swallow malformed rule errors.
- **Acceptance criteria:** Invalid rule files fail closed; errors identify rule ID and field; safety rules always outrank convenience rules; tests cover malformed, duplicate, disabled, and unsafe rules.

## Phase 3 — Fix Static-Router Behavior
- **Matching:** Replace `kw in norm` with explicit matcher types (`exact_phrase`, `word_boundary`, `regex`, `structured_prefix`, `intent/category`), priorities, and conflict reporting.
- **Calculator:** Replace `eval()` with an `ast`-based evaluator allowing only numeric constants and `+`, `-`, `*`, `/`, `%` (and optionally bounded exponentiation); reject names, attributes, calls, subscripts, oversized values, and oversized expressions.
- **Note writes:** Fail if target exists by default; generate unique filename when no title is supplied; require explicit overwrite; write atomically; preserve Desktop storage policy.
- **Persistence:** Never swallow rule-write exceptions; return structured errors and log failures.
- **Acceptance criteria:** False-positive keyword matches covered by tests; calculator cannot evaluate arbitrary Python; existing notes never silently overwritten; interrupted writes leave no partial notes; existing static-router tests stay green.

## Phase 4 — Add Capability Registry and Adapter Contract
- **Modules:** `core/capabilities.py`, `core/tool_contracts.py`, `core/tool_loader.py`.
- **Contracts:** `CapabilitySpec` (`name`, `description`, `input_schema`, `output_schema`, `risk_tier`, `platforms`, `dependencies`, `timeout_seconds`, `enabled`) and `CapabilityAdapter` (`healthcheck()`, `execute(args, context)`).
- **Registry behavior:** Validate schemas, check dependencies/platform/health, enforce risk tier, route writes through approval, apply timeouts, return structured failures, expose traceable capability ID.
- **Acceptance criteria:** No helper is callable unless registered; unknown capabilities fail closed; every capability has schema and risk tier; tests cover unavailable dependencies and denied approvals.

## Phase 5 — Integrate Safe Pure Generators
- **Candidates:** `16bit_game_generator.py`, `16bit_ideas.py`, `adventure_game.py`, `boring_text_generator.py`, `creative_text_generator.py`, `dragon_fantasy_generator.py`, `romantic_text_generator.py`, `sci_fi_text_generator.py`, `spooky_text_generator.py`, `wisdom_text_generator.py`.
- **Capabilities:** `creative.generate`, `creative.generate_16bit`, `creative.generate_sci_fi`, `creative.generate_wisdom` with deterministic `seed`, `style`, `length`, optional `topic`, and structured JSON output; remove direct printing from library functions.
- **Acceptance criteria:** Zero side effects on import; deterministic with same seed; invalid lengths rejected; zero filesystem/network/device access; focused tests per generator.

## Phase 6 — Consolidate Audio Helpers
- **Architecture:** `Nova-Claw/audio/{devices,buffers,dsp,capture,analysis,lifecycle}.py` exposing `audio.list_devices`, `audio.capture`, `audio.monitor_level`, `audio.detect_speech`, `audio.frequency_analysis`, `audio.mix`, `audio.record`. Keep UI/CLI separate.
- **Requirements:** Explicit device selection, zero device access on import, bounded buffers, callback-safe code, `threading.Event` cancellation, clean stream shutdown, sample-rate validation, optional dependency handling.
- **Acceptance criteria:** One canonical implementation per DSP function; duplicate audio scripts unregistered; tests cover empty buffers, mono/stereo, clipping, device failure, shutdown; zero leaked threads.

## Phase 7 — Read-Only VRChat and Blender Inspection Adapters
- **Capabilities:** `vrchat.find_latest_log`, `vrchat.scan_log`, `avatar.inspect`, `avatar.list_bones`, `avatar.validate_structure`.
- **Requirements:** Explicit input path, existence validation, subprocess or isolated temp file for Blender (never touch user's active scene, zero scene deletion), real bone/mesh validation (no false "verified"), dependency healthcheck.
- **Acceptance criteria:** Active scene unchanged; missing files return structured failure; fixture-based tests pass; read-only adapters need no approval while writes remain disabled.

## Phase 8 — Approved Destructive Blender Operations
- **Capabilities:** `avatar.generate` (`WRITE`), `avatar.retarget` (`WRITE`), `avatar.export` (`WRITE`), `avatar.replace_scene` (`DESTRUCTIVE`).
- **Requirements:** Create temporary collection, snapshot relevant scene state, operate only within temp collection, validate, export to explicit destination, require explicit approval before replacing/deleting anything, restore/remove only created objects on failure.
- **Acceptance criteria:** Zero global `bpy.data.objects` deletion; destructive ops gated by approval; failed ops restore scene; no silent file overwrites; disposable fixture tests.

## Phase 9 — Refactor One Agent into Nova-Claw
- **Source of concepts only (never direct import):** `/Users/tk/Documents/py/agent.py`.
- **Extract:** Local OpenAI-compatible client, streaming response handling, tool-call assembly, bounded iteration, tool-result formatting.
- **Replace:** `run_bash()` → Nova-Claw command policy; direct file ops → capability adapters; local model selection → Nova-Claw model router; unstructured errors → `ToolResult`.
- **Archive after parity tests:** `one.py`, `one.py.py`, `main_agent.py`, `all_in_one_agent_grok.py`, `Heyy.py`, `conditional_llm.py`, `ai_if_tree.py`, `swarm.py`, `swarm (1).py`.

## Phase 10 — Lifecycle Management for Background Services
- **Contract:** `Service` protocol (`start()`, `stop()`, `health()`, `status()`).
- **Applies to:** Audio capture/mixer, VRChat log monitor, watchdog, OSC server, model server, opt-in learning/data collection, voice services.
- **Requirements:** Explicit start/stop, cancellation event, bounded queue, exception propagation, cleanup, heartbeat, timeout, zero import-time startup, no silent `except Exception: continue` on permanent failures.

## Phase 11 — Shadow-Mode Rule Evaluation
- **Behavior:** Run legacy routing and new rule engine side-by-side, log redacted disagreements (`request_hash`, `legacy_decision`, `new_decision`, `rule_id`, `agreement`, `latency_ms`), and execute only legacy behavior until promoted.
- **Promotion gate:** ≥95% agreement on golden tests, zero safety disagreements, zero unauthorized writes, no unexplained model-routing or latency regressions, all disagreement classes reviewed.

## Phase 12 — Full Test and Adapter Validation
- Run full existing Nova-Claw suite + new tests (rule schema, static router, capability registry, generators, audio core, VRChat/Blender fixtures, service lifecycle, shadow mode, rollback) + security tests (shell injection, path traversal, destructive approvals, unknown tools, malformed rules, oversized payloads, network gates, clean service shutdown).
- **Blocker rule:** Do not enable automatic helper selection if any P0 test fails, any safety regression exists, any service leaks resources, or any write lacks approval coverage.

## Phase 13 — Staged Rollout of Automatic Helper Selection
- **Stage A (Read-only):** Pure generators, file inspection, model status, VRChat/Blender inspection, audio device listing.
- **Stage B (Approved writes):** Desktop notes, research reports, audio recordings, exported Blender files, generated artifacts.
- **Stage C (Controlled automation):** Audio services, VRChat monitors, Blender generation, application takeover, model-server lifecycle.
- **Stage D (Background automation):** Explicit user opt-in, status visibility, stop command, resource limits, audit logs, tested restart behavior.
