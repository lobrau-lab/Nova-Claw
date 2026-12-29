---
name: song-writing
description: EVRverse lyricism, music-theory prosody, rhetorical/theatrical delivery, physical breath-phrasing, and AI/studio production skill (adapted from Hermes songwriting-and-ai-music). Use whenever writing lyrics, album concepts, hooks, cadences, parodies, or ACE Studio / Suno / HeartMuLa prompts.
---

# Song-Writing: Music Theory, Rhetoric, Stage Delivery & Breath Prosody

Craft serves the song — break any guideline deliberately when a raw line hits harder.

---

## 1. Structure Diversity Protocol (Album & Multi-Song Sessions)

When developing multiple tracks or lyric seeds in one session:
- **Never repeat the same skeleton back-to-back** unless asked. Track structures already used in the session.
- Rotate forms intentionally: `ABABCB` (pop/rock arc), `AABA` (jazz/ballad refrain), `AAA` (strophic storytelling), **through-composed crescendo**, **call-and-response**, **bookend/palindrome** (`Intro → A → B → Peak → B' → A'`), or **spoken-monologue → sung-release**.

---

## 2. Music Theory & Prosody Alignment

Treat lyrics and harmony as one unified system:

1. **Stress-to-Downbeat Locking:** Natural spoken word stress **must** land on musical strong beats (beats `1` and `3` in `4/4`, or syncopated anticipations on the `&` of `4`). Never twist English into awkward "Yoda-speak" just to force an end-rhyme.
2. **Harmonic Tension ↔ Rhyme Stability:**
   - *Resolved / grounded emotion* → tonic cadence, even line lengths, tight/perfect or family rhymes.
   - *Unresolved longing / conflict / fracture* → suspended or deceptive harmony (`IV`, `vi`, `V/vi`, modal mixture), odd line counts, slant/assonance/consonance rhymes, and overhanging enjambment.
3. **Vowel Acoustics on Sustained Notes:** High or belted notes need **open vowels** (`ah`, `oh`, `ay`, `aw`). Close vowels (`ee`, `ih`, `oo`) pinch the throat at high pitch — reserve them for intimate low-register lines or rapid staccato passages.
4. **Rhyme Palette (Blend Tight + Loose):** Combine internal rhymes, assonance, consonance, family rhymes (`crate/braid`), and deliberate perfect rhymes at emotional landing points.

---

## 3. Rhetoric, Theater & Physical Breath Stamina ("Stage & Gym Test")

Every great lyric is a **physical vocal performance** — half speech/debate rhetoric, half theater staging, half athletic breath control:

1. **Speech & Debate Rhetoric:**
   - **Anaphora / Epistrophe:** Repeat an opening or closing anchor phrase across 3 lines while escalating imagery on the 3rd.
   - **Antithesis & Chiasmus:** Contrast two sharp opposites in balanced halves (`"Built a cathedral out of static / Prayed for silence in the noise"`).
   - **The Volta (Turn):** Every bridge or final verse needs an earned shift in perspective, stakes, or self-awareness — never just repeat Verse 1 in different words.
2. **Theatrical Subtext & Concrete Blocking:**
   - Show physical objects, posture, room details, and sensory micro-moments (`"hoodie still hanging on the brass hook"`) instead of abstract labels (`"I felt lonely"`), *except* when one stark, unadorned thesis line lands as the knockout punch after rich imagery.
3. **Athletic Breath Phrasing ("Gym-Class Stamina Rule"):**
   - Mark real **inhale points**! A human singer/MC needs recovery windows.
   - Keep standard melodic phrases under ~10–12 syllables per breath, or pair rapid 16th-note double-time bars with a half-bar rest / short punch line so the performer never suffocates live on stage.
   - **Read-Aloud 4x Stamina Check:** Every chorus hook must survive being spoken/sung 4 times back-to-back out loud without tongue-twisting accidental consonant clusters (`sts`, `sks`, `ths` colliding).

---

## 4. Polysemy, Precision Diction & EVRverse Zero-LLM Tools

Exploit English's multiple word senses (**polysemy** / double entendre) deliberately:
- Before settling on a generic verb or adjective, check exact numbered senses, etymology, and synonyms via EVR's local 0-token reference engine:
  ```bash
  python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py webster <word>
  python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py thesaurus <word>
  python3 /Users/tk/projects/evr-universe/evr/reference_lookup.py define <word>
  ```
  *(Webster's 1913 is especially rich for concrete, literary, root-level imagery and classic rhetorical definitions.)*
- **Classmate Proofread (`peer-check --mode write`):** Before finalizing a full lyric draft, optionally pass `{ask, draft}` to the second warm co-resident model (`peer_check.py --mode write`) to flag accidental clichés, scansion stumbles, or breath-busters **without** overwriting the artist's voice.

---

## 5. Studio & AI Music Production Direction (ACE Studio / Suno / Local)

When generating production briefs or vocal synthesis tags alongside lyrics:
- **Dynamic Journey > Genre Soup:** Describe the *arc* (`"Opens as an intimate close-mic baritone whisper over lone Rhodes in D minor (78 BPM) → builds through muted cello and swung snare → erupts into harmonized chest-voice belt on final chorus → strips back to dry room breath"`).
- **No Artist Trademarks in Prompt Fields:** Describe era, timbre, instrumentation, key, BPM, and vocal persona (`"weathered alto with slight tape saturation and late-beat jazz phrasing"`).
- **Section Metatags (5–8 max, never contradictory):** `[Intro - Sparse]` `[Verse 1 - Spoken/Intimate]` `[Pre-Chorus - Building Tension]` `[Chorus - Full Belt, Stacked Harmonies]` `[Bridge - Half-Time, Vulnerable]` `[Outro - Dry Vocal, Fade]`.
- **Phonetic Guidance for Synth/AI Vocals:** Spell out numbers (`"twenty four seven"`), space acronyms (`"E V R"`), hyphenate tricky syllabification, and match sustained vowel shapes when writing adaptations/parodies.

---

## 6. Session Output Format

When delivering a completed song draft:
1. **Header Card:** Title · Key / Mode · Tempo (BPM & feel) · Form Skeleton · Breath/Delivery Persona.
2. **Lyrics with Breath & Dynamic Cues:** Clean section headers (`[Verse 1]`, `[Chorus]`, etc.) with natural lineation that mirrors actual breath phrasing.
3. **Production / Arrangement Notes:** 1 compact block (chord movement / instrumentation arc / AI style prompt if requested).
4. **Save on Request:** When saving notes/drafts without an explicit repo target, store under `~/Desktop/DeepClaw_Notes/Songwriting/Song - <Title>.md` (or the user's Obsidian vault when requested) with cross-links.
