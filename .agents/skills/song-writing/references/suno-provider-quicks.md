# Suno AI Provider Quirks

## URLs and Access

**Current URL**: `suno.com` (not `app.sound.com` — old link dead)

**OAuth Flow**:
- User must login via browser: Google/Apple/Discord/Microsoft SSO
- Agent can navigate to suno.com, watch workflow, but cannot handle credentials
- Pattern: `new_tab("https://suno.com")` → user clicks Sign In → paste lyrics/prompt → generate

## URL Change Log

| Old URL | New URL | Status |
|---------|---------|--------|
| `app.sound.com` | `suno.com` | Dead redirect |

**Pitfall**: Always verify Suno URL before navigation attempts. The domain changed;
attempts to reach `app.sound.com` will timeout or show no content.

## ACE Studio CLI Pattern

**Check availability**:
```bash
which acestudio-cli  # returns path if installed
```

**If present** (`/opt/homebrew/bin/acestudio-cli`):
- Agent can drive lyric input, generation jobs, exports via commands
- Requires app-side "Connect to Agents" config in ACE Studio Settings
- Command reference: `acestudio-cli help <command>` (e.g., `lyric`, `generative`, `export`)

**If absent**:
- Install via ACE Studio app → Connect to Agents → download CLI
- Or skip CLI, use Suno web UI for generation

### Tooling Decision Tree

```
Do you need AI music generation?
├── Agent control of generation required? → Yes → ACE Studio CLI available? 
│   ├── Yes → Use `acestudio-cli` commands (lyric, generative, export)
│   └── No → User must auth manually at suno.com
└── Just need Suno interface? → Navigate to suno.com via browser tool → user logs in
```

## OAuth Pattern for Agents

**Never attempt**: typing credentials, storing tokens, guessing auth flows
- **Correct approach**: navigate to provider's login page, hand off credential entry to user
- **Example**: `new_tab("https://suno.com")` → show loading screen → user signs in → proceed with generation

---

## [[Songwriting & AI Music Generation]]