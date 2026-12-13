# Nova-Claw Privacy Policy

**Effective Date:** December 13, 2026  
**Maintainer:** Tanner King / `lobrau-lab` (`lordlobrau@gmail.com`)

## 1. Local-First by Default
Nova-Claw runs locally on your machine, collects **no telemetry by default**, and keeps your data on your device except for the specific provider, channel, or update requests you configure or initiate.

## 2. Data Stored Locally
By default, Nova-Claw stores configuration, session state, memory, logs, and optional commercial license files locally on your machine (such as under `~/.deepclaw/` and your project directories).
- **Offline License Verification:** Commercial license checks (`core/licensing.py`) run 100% offline using an embedded Ed25519 public key and local revocation list. They do not phone home or transmit license or usage data.

## 3. When Data Leaves Your Machine
Nova-Claw only sends data off your machine when you explicitly configure or trigger one of the following:
- **Model Providers:** If you configure a remote/cloud AI provider (instead of local `evrd` / MLX / localhost inference), prompts and context needed to fulfill your request are sent to that provider under their privacy policy.
- **Channels & External Tools:** If you connect messaging channels, MCP servers, GitHub, Hugging Face, or web search/fetch tools, data required for those actions is sent only to the services you enabled.
- **Updates:** Update checks or downloads occur only when you run update commands or enable automatic update checks.

## 4. Future Optional Crash Reports
Nova-Claw currently collects **no automatic crash reports**. If optional crash reporting or maintenance diagnostics are introduced in a future version:
- It will remain **opt-in (disabled by default)** unless you explicitly enable it.
- Reports will be limited to technical diagnostic metadata (such as stack traces, app version, and OS version) and will not intentionally include prompts, credentials, or local workspace files.
- Any change to default collection behavior will be reflected in an updated version of this policy before taking effect.

## 5. Contact
For privacy questions or requests, contact `lordlobrau@gmail.com`.
