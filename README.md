# Nova-Claw

Local-first autonomous coding, systems, and voice agent built for Apple Silicon (M5, 32 GB Unified Memory). Nova-Claw is EVR-native: it pairs the authenticated EVR Universe model server with a Unix-domain-socket P0 supervisor, serialized SQLite WAL memory, deterministic static routing, and a full-screen terminal HUD (`claw-hud`).

## Architecture & Repository Layout

```text
Nova-Claw/
├── nova.py                     # Primary CLI entrypoint (status, hud, ask, repl, live, model, jobs, a2a)
├── config.py                   # +5% tightened 32 GB UMA thresholds, model catalog, paths, env vars
├── scripts/
│   ├── claw                    # Shell launcher wrapping nova.py
│   ├── install_embedded.sh     # Embedded MLX-VLM installer (--no-deps for Python 3.15 compatibility)
│   └── install_launchd.py      # Optional macOS LaunchAgent plist generator
├── core/
│   ├── supervisor.py           # P0 Supervisor: UDS Metal lease (FIFO + monotonic TTL) & SqliteWriterActor
│   ├── residency.py            # ModelResidencyManager: embedded mlx-vlm, mlx-lm, oMLX fallback & probing
│   ├── model_manager.py        # Model catalog resolution, RAM/dependency guards, local weight lookup & download
│   ├── model_router.py         # Deterministic task-to-model routing (deep_reasoning, structured_tools, low_memory)
│   ├── hud.py                  # Full-screen Mission Control HUD (claw-hud) with 1 Hz telemetry & slash commands
│   ├── runner.py               # Bounded command execution governor
│   ├── throttling.py           # Asymptotic unified memory throttling
│   ├── harness.py              # Model family detection, auto-tuning, and runtime profiles
│   ├── static_router.py        # Zero-token deterministic shortcuts & Desktop note saving
│   ├── command_policy.py       # Working-directory and command policy checks
│   ├── workspace.py            # Approved workspace boundary checks
│   ├── approval.py             # Mutative tool approval gates
│   ├── job_store.py            # Persistent agent task & checkpoint store
│   ├── index_store.py          # Local SQLite FTS5 retrieval index with provenance
│   ├── a2a_protocol.py         # Google A2A / ADK message envelopes & agent card
│   └── a2a_server.py           # Local A2A JSON-RPC / SSE daemon
├── memory/
│   ├── db.py                   # SQLite WAL store (routed through SqliteWriterActor when supervisor is active)
│   ├── manager.py              # Dual-pool context assembly & conversation rollover
│   └── compactor.py            # Opt-in background workspace compaction
├── voice/
│   ├── assistant.py            # NovaVoiceAssistant agent loop, auto-routing, and task pause/resume
│   ├── stt.py                  # Whisper speech-to-text backends
│   └── tts.py                  # macOS say / MLX-Audio / XTTS / voice-clone TTS
├── tools/
│   ├── system.py               # System, file, and shell tools
│   └── web_search.py           # Local web search integration
├── skills/                     # Local dev suite, OMP/Hermes skills, LTX-2 bridge, research storage
├── control/                    # macOS app/UI bridge
├── training/                   # On-device dataset & LoRA/MLX training pipeline
└── benchmarks/                 # Deterministic harness benchmarks
```

## Installation

### 1. Python Environment & Embedded MLX Runtime

Use the target Python environment to install dependencies and `mlx-vlm` (see [`INSTALL.md`](INSTALL.md) for why `--no-deps` is used on Python 3.15):

```bash
cd /Users/tk/Desktop/Nova-Claw
sh scripts/install_embedded.sh ./venv/bin/python
```

### 2. Launcher (`claw`)

`scripts/claw` wraps `nova.py` using `./venv/bin/python` (or `DEEPCLAW_PYTHON` / `DEEPCLAW_HOME` if set). Symlink or add `scripts/` to your `PATH` to invoke `claw` directly from anywhere.

### 3. Optional Always-On LaunchAgent

```bash
./venv/bin/python scripts/install_launchd.py
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.lobrau-lab.nova-claw.plist"
```

## Model Backend, Catalog & Routing

Nova-Claw is **EVR-native**. The only supported inference backend is `omlx` (`NOVA_MODEL_BACKEND=omlx`), an OpenAI-compatible HTTP client pointed at an authenticated **EVR Universe** server (default `http://127.0.0.1:8080`). The old in-process `embedded`/`mlx` and `ollama` runtimes were archived at git tag `archive/embedded-backends`; asking for them now raises an explicit error instead of silently falling back.

| Backend | Transport | Notes |
|---|---|---|
| `omlx` (only) | HTTP (`http://127.0.0.1:8080`) | OpenAI-compatible `/v1/chat/completions`; bearer key resolves from `OMLX_API_KEY`, then `~/.evr/auth_token`, then legacy `~/.omlx/settings.json` (non-`:8080` only) |

### EVR Model Catalog (`config.MODEL_CATALOG`)

| Key | Server model ID | Max tokens | Notes |
|---|---|---|---|
| `evr-auto` (default) | `evr/auto` | `32` | Server-side router model |
| `evr-chat` | `evr/evr-model-a-chat` | `512` | Chat / general |
| `evr-code` | `evr/evr-model-b-code` | `2048` | Coding, bounded by `min(budget, context/32k)` at runtime |

Archived `qwen`, `gemma`, `deepseek`, `gpt-oss` catalog entries remain visible in `claw model list` for reference but `claw model select` refuses them.

### Routing & Diagnostics

- **Exact model resolution**: `resolve_model_choice()` matches a catalog alias, an `omlx_id`, or an arbitrary EVR server model ID. Unknown IDs are sent to the server as-is — Nova never invents or silently substitutes a model.
- **Verified recommendations only**: `recommend_best_model()` only recommends models the live EVR server actually advertises, and sets `recommended_verified` accordingly.
- **EVR diagnostics (`diagnose_evr_generation`)**: `claw doctor` and `self_inspect` probe `OMLX_URL/v1/models` and issue one tiny completion, then report auth/transport failure, unadvertised model, empty output, canned placeholder output, non-ASCII output, missing usage, zero tokens, or `finish_reason=length`.
  - Classifies `200` (available), `401`/`403` (`auth_error`), `404`/HTTP errors (`endpoint_error`), timeouts (`timeout`), connection failures (`unavailable`), and malformed/empty payloads (`protocol_error`).
  - Filters out non-chat models (`embed`, `bge-`, `e5-`, `minilm`, `rerank`, `whisper`, `kokoro`, `tts`, `flux`, `sdxl`, `diffusion`) and prefers `self.model_name` or catalog `omlx_id` entries.
  - Redacts bearer tokens and `OMLX_API_KEY` from all error strings.
  - Set `NOVA_SKIP_EVR_DIAGNOSTIC=1` to skip the live completion probe (e.g. offline test runs).

## CLI & `claw-hud` Usage

### Core Commands

```bash
# Hardware, memory, supervisor, and model status
venv/bin/python nova.py status

# Non-interactive single prompt (use a non-casual prompt to exercise LLM inference)
venv/bin/python nova.py ask "summarize the current repo status in one sentence"

# Launch Mission Control HUD
venv/bin/python nova.py hud

# Interactive REPL / live voice mode
venv/bin/python nova.py repl
venv/bin/python nova.py live

# Select, list, or download models (pinned revision required for downloads)
venv/bin/python nova.py model list
venv/bin/python nova.py model select gemma4
venv/bin/python nova.py download-model gemma4 --model-revision <commit-sha>

# Manage checkpointed tasks
venv/bin/python nova.py jobs --status PAUSED
venv/bin/python nova.py continue <task-id>
venv/bin/python nova.py discard-task <task-id>

# Save a note directly to ~/Desktop/DeepClaw_Notes
venv/bin/python nova.py note "architecture check complete"

# Diagnostics, benchmarks, and A2A daemon
venv/bin/python nova.py doctor
venv/bin/python nova.py benchmark
venv/bin/python nova.py agent-card
venv/bin/python nova.py serve-a2a
```

### `claw-hud` Slash Commands

Inside `nova.py hud` (supports Up/Down command history with draft preservation and a 1 Hz background telemetry refresh):

- `/status` — Show RAM/swap/disk, active model & backend, supervisor mode/lease state, active jobs, and Static Router tokens saved
- `/note <text>` — Save a note to `~/Desktop/DeepClaw_Notes`
- `/model [name|list]` — List catalog models or switch and auto-tune the active model
- `/jobs` — List recent governor jobs
- `/clear` — Clear HUD output log
- `/help` — Show available HUD commands
- `/exit` — Exit HUD

## P0 Supervisor & Safety Design

- **Exclusive Metal Lease (`core/supervisor.py`)**: Coordinates GPU access over `~/.deepclaw/supervisor.sock` using atomic `bind(tmp) + os.replace()` under `flock()`, generation-scoped leases, a FIFO waiter queue with monotonic `1.5s` TTL (`50 ms` polling), interruptible waiting (`NOVA_METAL_LEASE_WAIT_SECONDS`, default `5.0s`), and ownership verification via `LOCAL_PEERPID`, `token`, and `lease_id` (preserving `token` + `pid` compatibility for legacy clients).
- **Serialized SQLite Writes**: `SqliteWriterActor` serializes writes to `nova_memory.db` when the supervisor is active.
- **+5% Tightened Memory & Runtime Limits (`config.py`)**: `MAX_SAFE_RAM_MB=26752.0`, `RESERVE_RAM_MB=3225.6`, `MAX_SWAP_MB=1945.6`, `MAX_AGENT_STEPS=95`, `DEFAULT_COMMAND_TIMEOUT_SECONDS=114`, `MAX_TOOL_OUTPUT_CHARS=5700`.
- **Execution Boundary Note**: Nova validates command working directories against `WORKSPACE_ROOTS`, but macOS does not wrap shell commands in an OS-level filesystem sandbox; commands run with the invoking user's permissions (see [`SPEC-execution-safety.md`](SPEC-execution-safety.md)).

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `NOVA_MODEL_BACKEND` | `embedded` | Primary inference backend (`embedded`, `omlx`, `mlx`, `ollama`) |
| `NOVA_MODEL` | `mlx-community/Qwen3.5-35B-A3B-4bit` | Default model repo ID or local path |
| `NOVA_MODEL_ROUTING` | `auto` | Task-based model routing (`auto` or `manual`) |
| `NOVA_MODELS_DIR` | `~/Desktop/DeepClaw_Models` | Local model weights directory |
| `OMLX_URL` | `http://127.0.0.1:8000` | oMLX server base URL |
| `OMLX_API_KEY` | `~/.omlx/settings.json` (`auth.api_key`) | Bearer token for oMLX (env var takes precedence) |
| `NOVA_METAL_LEASE_WAIT_SECONDS` | `5.0` | Max seconds to wait for an active Metal lease |
| `NOVA_ENABLE_OFFLINE_FALLBACK` | `0` | Enable deterministic offline action fallback when model inference fails |
| `NOVA_COMPACTOR_ROOTS` | `""` | Colon-separated workspace directories opted in for background compaction |
| `NOVA_MAX_AGENT_STEPS` | `95` | Max agent loop steps before checkpointing and pausing |
| `NOVA_COMMAND_TIMEOUT_SECONDS` | `114` | Default shell command timeout (max `1800`) |

## Testing & Verification

Run the unit and acceptance suites from the repository root:

```bash
cd /Users/tk/Desktop/Nova-Claw

# All non-supervisor unit test modules
venv/bin/python -m unittest \
  test_a2a_server test_approval test_command_policy test_computer_control \
  test_config_import test_embedded_backend test_execution_safety \
  test_index_store test_job_store test_launchd test_local_dev_suite \
  test_memory_compactor test_memory_manager test_model_router test_nova_cli \
  test_omlx_backend test_research_storage test_tool_contracts test_voice_and_models

# Acceptance suite (12 checks)
venv/bin/python test_nova.py

# Supervisor P0 regression suite (run outside any OS sandbox that blocks UDS peer credentials)
venv/bin/python -m unittest test_supervisor_p0
```
