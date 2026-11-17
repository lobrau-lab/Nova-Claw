# Nova-Claw

Local-first autonomous coding, systems, and voice agent built for Apple Silicon (M5, 32 GB Unified Memory). Nova-Claw pairs in-process MLX model residency and authenticated oMLX fallback with a Unix-domain-socket P0 supervisor, serialized SQLite WAL memory, deterministic task routing, and a full-screen terminal HUD (`claw-hud`).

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

## Model Backends, Catalog & Routing

Nova-Claw supports four backend modes (`NOVA_MODEL_BACKEND`, default `embedded`):

| Backend | Transport | Notes |
|---|---|---|
| `embedded` | In-process `mlx-vlm` | Default; lazy-loads on first inference, prefers local weights in `~/Desktop/DeepClaw_Models`, falls back to live oMLX if available |
| `omlx` | HTTP (`http://127.0.0.1:8000`) | OpenAI-compatible `/v1/chat/completions`; resolves bearer key from `OMLX_API_KEY` or `~/.omlx/settings.json` (`auth.api_key`) |
| `mlx` | In-process `mlx-lm` | Requires `mlx_lm` installed in `venv` |
| `ollama` | HTTP (`http://127.0.0.1:11434`) | Local Ollama endpoint |

### Curated Model Catalog (`config.MODEL_CATALOG`)

| Key | Repo ID | Default Backend | Required RAM (+3,225.6 MB Reserve) |
|---|---|---|---|
| `qwen3.5` (default) | `mlx-community/Qwen3.5-35B-A3B-4bit` | `embedded` | `18,000 MB` (`21,226 MB` total) |
| `qwen2.5` | `mlx-community/Qwen2.5-Coder-32B-Instruct-4bit` | `embedded` | `18,000 MB` (`21,226 MB` total) |
| `gemma4` | `mlx-community/gemma-4-E4B-it-4bit` | `embedded` | `12,000 MB` (`15,226 MB` total) |
| `gemma3` / `gemma` | `mlx-community/gemma-3-27b-it-4bit` | `embedded` | `19,000 MB` (`22,226 MB` total) |
| `deepseek` | `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit` | `mlx` | `24,000 MB` (`27,226 MB` total) |
| `gpt-oss` | `mlx-community/gpt-oss-20b-4bit` | `mlx` | `16,000 MB` (`19,226 MB` total) |

### Routing & Fallback Behavior

- **Exact `repo_id` resolution**: `resolve_model_choice()` matches full `repo_id`, `omlx_id`, and local `DeepClaw_Models` folder suffixes before falling back to family defaults (preventing `gemma-4-E4B-it-4bit` from colliding with `gemma3` or `qwen2.5` with `qwen3.5`).
- **Safe auto-routing (`NOVA_MODEL_ROUTING=auto`)**: `NovaVoiceAssistant` checks `check_model_requirements()` before switching models. If a routed model requires an uninstalled backend (such as `mlx_lm` for `deepseek`/`gpt-oss`) or exceeds available RAM, auto-routing skips it and steps down to the smallest runnable catalog model (e.g., `gemma4`) when needed.
- **oMLX fallback & diagnostics**: When embedded loading fails (RAM shortfall, missing local weights, or `HF_HUB_OFFLINE`), `ModelResidencyManager.chat()` probes `OMLX_URL/v1/models`:
  - Classifies `200` (available), `401`/`403` (`auth_error`), `404`/HTTP errors (`endpoint_error`), timeouts (`timeout`), connection failures (`unavailable`), and malformed/empty payloads (`protocol_error`).
  - Filters out non-chat models (`embed`, `bge-`, `e5-`, `minilm`, `rerank`, `whisper`, `kokoro`, `tts`, `flux`, `sdxl`, `diffusion`) and prefers `self.model_name` or catalog `omlx_id` entries.
  - Redacts bearer tokens and `OMLX_API_KEY` from all error strings.
  - Restores `self.model_name` in a `finally:` block after fallback inference.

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
