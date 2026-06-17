# Business Impact — Architecture & Design Decisions

This document maps the **actual engineering decisions in the code** to their business
consequences. Each entry follows: **technical reason → business consequence → risk/cost
impact.** Impacts are stated as risk and cost *categories and direction* — this is a
portfolio project with no production telemetry, so no measured dollar figures are claimed.

> Scope note: the choice of LLM (`gpt-4o-mini`) is a tech-stack/cost detail, not an
> architectural decision, and is intentionally excluded from this analysis. The decisions
> below are model-independent.

---

## 1. Deterministic scoring, generative explanation (the core decision)

**What the code does.** Every analyzer computes its 1–10 score with fixed rule functions
(`_rules_score`, `_current_condition_rules_score`, etc.). The LLM is called *only* to write the
human-readable `reason`. The model never produces a number.

- **Technical reason:** Rule-based scores are reproducible, inspectable, and unit-testable;
  LLM output is nondeterministic and can hallucinate.
- **Business consequence:** Every risk score can be recomputed and defended after the fact, and
  the same patient always produces the same score. The narrative stays readable for clinicians
  without putting the model in the decision loop.
- **Risk/cost impact:** Removes the regulatory and patient-safety risk of an LLM silently
  altering a clinical risk number; makes the system auditable — a prerequisite for anything
  touching healthcare decisions.

## 2. Escalation is rule-based; the model only drafts the message

**What the code does.** `_escalation_rules()` is a pure function (`HIGH`, or score `>= 7.0`
when the label is missing → escalate). The LLM is only asked to write the notification text in
`_ai_notification()`.

- **Technical reason:** The consequential branch (escalate vs. discharge) must be deterministic
  and testable; prose generation can fail or vary without harm.
- **Business consequence:** The decision to pull a care coordinator before discharge is governed
  by explicit policy, not by model mood — and that policy lives in one auditable function.
- **Risk/cost impact:** Directly mitigates the worst-case failure (a high-risk patient *not*
  escalated). The model cannot accidentally suppress an escalation.

## 3. Graceful degradation — no agent ever leaves an empty slot

**What the code does.** `make_failed_result()` returns a neutral `5.0 / MEDIUM` marker with
`success=False`, the error string, and timing; the failing agent's name is appended to
`agents_failed`. Every agent body and the supervisor wrap work in try/except.

- **Technical reason:** A single flaky network call or exception must not produce a `None` slot
  that crashes downstream math.
- **Business consequence:** One failed analyzer doesn't take down a discharge screening — the
  patient still gets a complete, usable result, and the failure is visible rather than silent.
- **Risk/cost impact:** Higher effective availability; reduced operational/on-call cost from
  hard crashes; failures are observable for debugging instead of hidden.

## 4. Bounded latency via parallel fan-out + supervisor timeout

**What the code does.** The supervisor runs all 6 agents in a `ThreadPoolExecutor` and waits at
most `_SUPERVISOR_TIMEOUT = 8.0s`; stragglers are cancelled and given a timeout fallback. The
integration test additionally flags any run over 15s.

- **Technical reason:** I/O-bound LLM calls run concurrently, and a hard deadline caps tail
  latency from a slow or hanging API call.
- **Business consequence:** Per-patient processing time is predictable regardless of how many
  analyzers run or how slow one provider call is — the property that makes batch discharge
  screening viable.
- **Risk/cost impact:** Predictable throughput/latency; no unbounded waits or hung workers tying
  up capacity.

## 5. Per-agent state isolation (deepcopy)

**What the code does.** `_run_single_agent` and `supervisor` give each concurrent agent its own
`copy.deepcopy` of the state; results are merged back by the supervisor on a single thread.

- **Technical reason:** Six threads writing one shared dict would race; isolated copies + a
  single-threaded merge eliminate that class of bug.
- **Business consequence:** Concurrency can't corrupt a patient's record or drop a result — the
  parallelism is safe, not just fast.
- **Risk/cost impact:** Eliminates data-race defects, which are the most expensive kind to
  reproduce and debug in production.

## 6. Fail-safe default when everything fails

**What the code does.** If all six agents fail, the supervisor sets `escalate = True`;
`risk_score_calculator` and the downstream nodes write neutral placeholders and an
"URGENT — Manual Review Required" notification instead of inventing a score.

- **Technical reason:** With zero signal, any computed score would be fiction.
- **Business consequence:** When the system can't assess a patient, it routes to a human rather
  than emitting a confident-looking but baseless number.
- **Risk/cost impact:** Patient-safety fail-safe — prevents a false "low risk" on total failure,
  the highest-severity error mode.

## 7. Explicit, validated weighting

**What the code does.** `_WEIGHTS` encodes clinical priority (medical history and disease-specific
risk at 0.30 each, social/compliance at 0.05), with a module-load `assert` that the weights sum
to `1.0`. The final score is clamped to 1–10.

- **Technical reason:** Centralized, asserted weights make calibration explicit and prevent a
  silently broken score after an edit.
- **Business consequence:** Clinical priorities are tunable in one obvious place and reviewable;
  a miscalibration (weights not summing to 1) fails loudly at startup, not silently in production.
- **Risk/cost impact:** Lower maintenance risk and a guardrail against the subtle, hard-to-detect
  failure of a quietly miscalibrated risk model.

## 8. Self-validating result contract

**What the code does.** `AgentResult.__post_init__` and `PatientInput.__post_init__` enforce
invariants on construction: score in 1–10, label ∈ {LOW, MEDIUM, HIGH}, an error required when
`success=False`, non-negative duration, positive age, non-blank patient id.

- **Technical reason:** Invalid objects can't exist; bad data fails at the boundary, loudly.
- **Business consequence:** Every downstream stage can trust the shape of the data it receives,
  so garbage can't quietly flow into a clinical recommendation.
- **Risk/cost impact:** Data-integrity protection; cheaper failures (caught at construction) and
  fewer corrupt outputs reaching a care team.

## 9. Layered fallbacks on every LLM call

**What the code does.** `_call_ai` returns `None` on any exception, and every consumer
(`reason`, `explanation`, `notification`) has a structured deterministic fallback builder.

- **Technical reason:** The external model is the least reliable dependency; it must never be a
  single point of failure.
- **Business consequence:** During an LLM outage the system still returns scores, labels,
  escalation decisions, and readable (if less polished) text.
- **Risk/cost impact:** No hard dependency on a third-party API for core function; graceful
  quality degradation instead of an outage.

## 10. Built-in observability metadata

**What the code does.** `PatientState` carries `run_id` (UUID), `started_at`, and `agents_failed`;
each `AgentResult` carries `duration_ms`, `success`, and `error`.

- **Technical reason:** A clinical-support system must be debuggable when it misbehaves.
- **Business consequence:** Every run is traceable to a specific failed analyzer and timing,
  enabling root-cause analysis without reproducing the case.
- **Risk/cost impact:** Lower mean-time-to-resolution and audit-trail support for a
  decision-support context.

---

## Summary

| # | Decision (in code) | Technical reason | Business consequence | Risk/cost impact |
|---|---|---|---|---|
| 1 | Rules set the score; LLM writes only the reason | Reproducible vs. nondeterministic | Defensible, repeatable scores | Removes hallucination/regulatory risk on the number |
| 2 | Escalation decided by pure rules | Consequential branch must be testable | Policy-governed escalation | Model can't suppress an escalation |
| 3 | Neutral fallback result, never a `None` slot | One failure must not crash the run | Complete result under partial failure | Higher availability; visible failures |
| 4 | Parallel agents + 8s supervisor timeout | Concurrent I/O + capped tail latency | Predictable per-patient time | Predictable throughput; no hung waits |
| 5 | Per-agent `deepcopy` isolation | Avoid shared-state races | Safe concurrency | Eliminates data-race defects |
| 6 | All-fail → auto-escalate to human | No signal → no fabricated score | Routes to a clinician | Prevents false "low risk" |
| 7 | Explicit weights, asserted to sum to 1.0 | Centralized, guarded calibration | Tunable, reviewable priorities | Guards against silent miscalibration |
| 8 | Self-validating dataclasses | Invalid objects can't exist | Trusted data shape downstream | Data-integrity; cheaper failures |
| 9 | Deterministic fallback for every LLM call | External model is least reliable dep | Works during LLM outage | No third-party single point of failure |
| 10 | `run_id`, timing, `agents_failed` metadata | Must be debuggable | Traceable runs | Faster RCA; audit trail |
