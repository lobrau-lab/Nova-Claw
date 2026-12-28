---
name: peer-check
description: Single-turn "classmate proofreader" cross-model check using a second warm co-resident model on evrd/oMLX. Use when the user asks to double-check, proofread, get a second opinion, or peer-review a code patch, creative writing draft, or reasoning answer before finalizing.
---

# Peer-Check (Classmate Proofreader)

Use a second already-warm model family (e.g., `gemma` checking `gpt-oss`, or `gpt-oss` checking `gemma`) for a fast, single-turn red-pen proofread before handing the final answer to the user.

## Rules

1. **Draft first on your primary model.** Never split or duplicate the full conversation history.
2. **Hand ONLY `{ask, draft, mode}` to the classmate** via the shared CLI tool:
   ```bash
   python3 /Users/tk/projects/evr-universe/evr/peer_check.py \
     --mode <code|write|check> \
     --primary "<your_active_model_id>" \
     --ask "<original_user_request>" \
     --draft "<your_draft_response>"
   ```
   - `code`: hunts for real logic bugs, missed edge cases, wrong APIs/types, and security holes.
   - `write`: checks continuity, pacing, awkward phrasing, repetition, and tone drift without rewriting voice.
   - `check`: flags contradictions, unsupported claims, or missing caveats.
3. **Strict 1-pass cap:**
   - If `"verdict": "pass"` (or `"status": "skipped"` / `"failed"`), deliver your draft immediately.
   - If `"verdict": "revise"`, inspect each item in `"issues"`, fix only the genuinely valid points in one quick polish pass, and optionally include a 1-line note of what the peer check caught.
4. **Fail-open:** If no second model is warm or the peer returns `uma_pressure` / invalid JSON, never retry and never block the user's answer.
