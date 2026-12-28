---
name: reference-lookup
description: Zero-LLM offline/online reference lookup across macOS Dictionary.app (specific dictionaries), Oxford Thesaurus, offline Webster's 1913 Unabridged, Wikipedia summaries, and fuzzy spelling prediction ("find a word before you know how to spell it").
---

# Reference Lookup (`/define`, `/thesaurus`, `/webster`, `/wiki`)

Use the shared EVR reference engine (`evr/reference_lookup.py`) for instant zero-LLM lookups and spelling predictions:

```bash
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py define <word> [--dict "Oxford"]
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py thesaurus <word>
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py webster <word>
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py wiki <term>
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py suggest <partial_or_misspelled>
python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py dicts
```

- When a word isn't found, always surface the fuzzy `Did you mean:` spelling suggestions.
- Supports offline Webster's 1913 JSON at `~/.evr/dictionaries/webster_1913.json` (with automatic macOS Dictionary.app fallback).
