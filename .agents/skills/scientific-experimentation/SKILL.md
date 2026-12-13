---
name: scientific-experimentation
description: Runs engineering, AI, model, training, inference, and system experiments using the scientific method, preserves evidence, and converts discoveries and failures into durable project knowledge.
---

# Scientific Experimentation Workflow

Use this skill whenever the user asks to try an unproven architecture, model, training method, inference optimization, routing strategy, tool integration, performance change, or other experimental engineering idea.

The purpose is not to make every experiment succeed. The purpose is to learn reliably, preserve what was learned, and prevent unsupported conclusions from becoming system behavior.

## Absolute rules

1. Never report an experiment as successful because code compiled, a process started, a model appeared in a registry, or an endpoint returned HTTP 200.
2. Never hide, delete, or overwrite a failed result merely because it is inconvenient.
3. Never change several independent variables and then claim to know which change caused the result.
4. Never use a fallback, mock, cached response, greeting, placeholder, or silent alternate backend as proof that the target system worked.
5. Never treat an assumption, model output, log line, or external document as verified evidence without checking it against the stated claim.
6. Preserve user work. Inspect the working tree before editing and do not discard unrelated changes.
7. Keep secrets, private prompts, tokens, credentials, and private model state out of experiment records.
8. If an experiment cannot be run, label it `NOT RUN` or `BLOCKED`; do not convert a plan into a result.
9. If evidence is contradictory, report the contradiction explicitly and keep the claim unresolved.
10. Prefer a small decisive experiment over a large ambiguous one.

## Required scientific cycle

Every experiment must follow this order:

1. **Question** — State exactly what is being investigated.
2. **Current observation** — Record what is already known, including relevant failures.
3. **Hypothesis** — State one falsifiable explanation or prediction.
4. **Mechanism** — Explain why the hypothesis should produce the predicted result.
5. **Variables** — Identify:
   - independent variable;
   - dependent measurements;
   - controlled variables;
   - confounders;
   - hardware, software, model, data, and environment versions.
6. **Prediction** — Define the expected measurable result before running the test.
7. **Control** — Define the baseline or comparison condition.
8. **Procedure** — Write the exact commands, inputs, fixtures, and stopping conditions.
9. **Execution** — Run the actual procedure and capture raw outputs.
10. **Analysis** — Compare the result against the prediction and control.
11. **Conclusion** — Mark the hypothesis as `SUPPORTED`, `REFUTED`, `INCONCLUSIVE`, `BLOCKED`, or `NOT RUN`.
12. **Next action** — Specify the smallest next experiment justified by the evidence.

Do not move to implementation or scale-up before the smallest useful test has been analyzed.

## Measurement requirements

Choose measurements that can falsify the hypothesis. Depending on the experiment, record:

- exact input and output;
- exit status;
- HTTP status and response body;
- first-token latency;
- total latency;
- warm versus cold latency;
- memory usage and residency state;
- CPU/GPU/Metal/Accelerate path;
- token IDs and decoded text;
- tokenizer and vocabulary metadata;
- loss, perplexity, accuracy, recall, precision, or benchmark score;
- file hashes, sizes, and metadata;
- error messages and timeout duration;
- test count and pass/fail/skip results.

For model or inference experiments, a successful load is not a successful generation. A successful generation is not a successful answer. Measure all three separately:

```text
artifact load → execution → decoded response → task correctness
```

For agent/tool experiments, separate:

```text
tool discovery → tool selection → tool invocation → tool result → final answer
```

## Controls and isolation

Use one of these controls whenever practical:

- unchanged baseline;
- previous model checkpoint;
- same model with the new runtime disabled;
- same request through the lower-level boundary;
- deterministic seed and temperature zero;
- fixed dataset split;
- fixed prompt fixture;
- fixed hardware and environment;
- repeated trials for noisy measurements.

If no control is possible, state why and reduce the strength of the conclusion.

When debugging a pipeline, test boundaries in order:

```text
source data
→ tokenizer
→ serialized artifact
→ native/runtime loader
→ raw logits or intermediate result
→ decoding/sampling
→ provider protocol
→ HTTP server
→ client application
```

Do not debug only from the final UI when a lower-level boundary can isolate the failure.

## Failure classification

Classify every unsuccessful or surprising result as one or more of:

- `BUILD_FAILURE`
- `ENVIRONMENT_BLOCKED`
- `DEPENDENCY_FAILURE`
- `DATA_FAILURE`
- `TOKENIZER_MISMATCH`
- `EXPORT_FAILURE`
- `RUNTIME_FAILURE`
- `PROTOCOL_FAILURE`
- `ROUTING_FAILURE`
- `TOOL_FAILURE`
- `PERFORMANCE_FAILURE`
- `QUALITY_FAILURE`
- `TEST_ASSUMPTION_FAILURE`
- `UNKNOWN`

Do not call a quality failure a networking failure merely because the request reached the server. Do not call a timeout a model-quality failure until loading, residency, and runtime latency have been measured.

## Model and AI-specific rules

For any model experiment, record:

- model identity and hash;
- architecture metadata;
- tokenizer identity and vocabulary size;
- quantization format;
- training data identity and size;
- checkpoint/stage/step;
- inference runtime;
- sampling settings;
- context length;
- hardware path;
- exact evaluation prompts;
- raw and cleaned outputs.

If output is empty, `[]`, malformed, or unexpectedly short, determine whether it came from:

1. the model;
2. the stop-token logic;
3. the tokenizer decoder;
4. the quantized/native runtime;
5. the provider adapter;
6. the HTTP response wrapper;
7. the client or UI.

Use a boundary-by-boundary test and preserve the raw evidence.

## Experiment ledger

After every experiment, append a record to the project’s experiment ledger. Prefer:

```text
<project-root>/docs/EXPERIMENT_LOG.md
```

and, for machine-readable measurements:

```text
<project-root>/docs/experiment-ledger.jsonl
```

If those files do not exist, create them unless the user has requested a different location. Do not store credentials, private memory, or complete private datasets in the ledger.

Each Markdown entry must contain:

```markdown
## EXP-YYYYMMDD-NNN — Short title

- Status: SUPPORTED | REFUTED | INCONCLUSIVE | BLOCKED | NOT RUN
- Question:
- Observation:
- Hypothesis:
- Prediction:
- Control:
- Independent variable:
- Controlled variables:
- Procedure:
- Evidence:
- Result:
- Interpretation:
- Failure classification:
- Artifacts and logs:
- Reproducibility command:
- Next experiment:
```

The JSONL record should include the same core fields plus timestamps, commit IDs, host information, and numeric measurements where available.

## Evidence hierarchy

Use this order of trust:

1. reproducible direct measurement;
2. captured test output;
3. inspected source and configuration;
4. controlled comparison;
5. logs without reproduction;
6. model or agent assertion;
7. expectation or intuition.

When sources disagree, prefer the higher-level evidence and document the disagreement.

## Reporting format

End every experiment report with:

```text
Verdict: SUPPORTED / REFUTED / INCONCLUSIVE / BLOCKED / NOT RUN
What the evidence proves:
What the evidence does not prove:
What changed:
What remains uncertain:
Next smallest decisive experiment:
```

Use precise language. Say “the endpoint returned HTTP 200” instead of “the model works” when task correctness was not measured. Say “the hypothesis is currently unsupported” instead of “the idea failed” when the experiment was blocked or confounded.

## Completion standard

An experiment is complete only when:

- the hypothesis and prediction were written before execution;
- a control or reason for lacking one was recorded;
- the real procedure was executed or explicitly marked blocked;
- raw evidence was preserved;
- the result was compared to the prediction;
- the conclusion was classified;
- the experiment ledger was updated;
- the next action is justified by evidence.
