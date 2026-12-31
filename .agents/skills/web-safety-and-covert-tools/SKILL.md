---
name: web-safety-and-covert-tools
description: Protect models from shortened/obfuscated links via wheregoes.com, encode/decode silly covert emoji messages via emoji.paulbutler.org (Unicode Variation Selectors), and generate secret-safe breach triage & incident reports for thecyberhelpline.com.
---

# Web Safety, Covert Emoji & Breach Response Skill

Use `/Users/tk/projects/evr-universe/evr/web_safety_tools.py` (or the `evr-universe-mcp` tools `wheregoes_check`, `emoji_encode`, `emoji_decode`, and `cyber_helpline_report`) whenever you need to:

1. **Protect the model from untrusted or shortened links (`wheregoes.com`)**
   - Always inspect untrusted/shortened URLs before fetching or opening them.
   - If `WHEREGOES_API_TOKEN` is set in the environment, `check_wheregoes` calls `POST https://api.wheregoes.com/v1/route` remotely so the local host never touches the target server.
   - Without an API token, it runs a safe no-body `HEAD` redirect tracer with SSRF/private-IP blocking, scheme validation, punycode (`xn--`), userinfo (`@`), and hidden Unicode smuggling detection.

   ```bash
   python3 /Users/tk/projects/evr-universe/evr/web_safety_tools.py wheregoes "https://bit.ly/example"
   ```

2. **Encode or decode silly covert emoji messages (`emoji.paulbutler.org`)**
   - Uses Paul Butler's Unicode Variation Selector encoding (`U+FE00..U+FE0F` for bytes `0..15`, `U+E0100..U+E01EF` for bytes `16..255`).
   - Also acts as a **prompt-injection / Unicode smuggling detector** on untrusted inputs.

   ```bash
   python3 /Users/tk/projects/evr-universe/evr/web_safety_tools.py emoji-encode "secret noodle coordinates" --carrier "🕵️"
   python3 /Users/tk/projects/evr-universe/evr/web_safety_tools.py emoji-decode "<emoji-string>"
   ```

3. **Triage and report a security breach (`thecyberhelpline.com`)**
   - Generates a structured, secret-safe incident report and immediate containment checklist with official links to `https://www.thecyberhelpline.com/gethelp` and category guides (`account_takeover`, `data_breach`, `ransomware`, `phishing`, `harassment`, `doxxing`, `general`).
   - **Never** include raw passwords, API tokens, or private keys in reports or transmit them automatically.

   ```bash
   python3 /Users/tk/projects/evr-universe/evr/web_safety_tools.py breach-report \
     --type data_breach \
     --summary "Unauthorized token usage observed" \
     --affected staging-api github-deploy-key \
     --markdown
   ```
