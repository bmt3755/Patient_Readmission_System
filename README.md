# Patient Readmission Risk Prediction — Multi-Agent Pipeline

A production-style, multi-agent system that scores a patient's **30‑day hospital
readmission risk** from structured discharge data and produces an auditable,
explainable recommendation for the care team.

Given one patient record, the pipeline returns:

- a **risk score** from 1–10 and a **LOW / MEDIUM / HIGH** label,
- a **plain-English explanation** written for a hospital care team, and
- an **escalation decision** — whether to alert a care coordinator before discharge,
  with a ready-to-send notification.

> ⚠️ **Educational / portfolio project.** It runs on synthetic test patients only and
> is **not** a medical device and **not** intended for real clinical use.

---

## Architecture

The system uses a **supervisor + parallel agents** pattern followed by a **sequential
finalization chain**, orchestrated as a [LangGraph](https://langchain-ai.github.io/langgraph/)
`StateGraph`. A single typed state object (`PatientState`) flows through every node.

<div align="center">
  <a href="docs/system_flow.png">
    <img src="docs/system_flow.png" alt="Overall system flow: supervisor fans out to six parallel agents, then risk-score calculator, explanation generator, and escalation router" width="720">
  </a>
  <br/>
  <sub><i>Click to enlarge · Mermaid source: <a href="docs/system_flow.mmd">docs/system_flow.mmd</a></i></sub>
</div>

### The design principle: deterministic scoring, generative explanation

Every analyzer computes its **score with fixed, auditable rules** — never with the LLM.
The language model (`gpt-4o-mini`) is used **only to turn those numbers into readable
prose**. This keeps every risk score reproducible and defensible while still giving the
care team a human-friendly narrative. The consequential **escalation decision is also
rule-based**; the model only drafts the notification text.

### Components

**Supervisor** (`supervisor`)
- Launches all 6 analyzer agents concurrently with a `ThreadPoolExecutor` (`max_workers=6`).
- Each agent runs on a private `deepcopy` of the state, so there are no shared-state races.
- Waits up to a bounded budget (`_SUPERVISOR_TIMEOUT = 8.0s`); agents that miss the deadline
  are cancelled and given a neutral fallback result.
- If *every* agent fails, it sets `escalate = True` so the system never guesses.

**6 parallel analyzer agents** — each returns an `AgentResult` (`score`, `label`, `reason`,
`success`, `error`, `duration_ms`):

| Agent | What it scores | Key rule signals |
|---|---|---|
| `medical_history_analyzer` | Chronic-condition / history burden | # comorbidities, missed-appointment rate, age |
| `current_condition_analyzer` | Acuity of current vitals | O₂ saturation, blood pressure, heart rate, temperature, age |
| `medications_analyzer` | Polypharmacy risk | medication count, comorbidities, age |
| `social_factors_checker` | Home / support situation | lives alone, family support, insurance, age |
| `appointment_compliance_checker` | Follow-up reliability | historical missed-appointment rate |
| `disease_specific_risk_checker` | High-readmission diagnoses | match against known high-risk conditions, comorbidities, age |

**Sequential finalization chain:**
- `risk_score_calculator` — weighted average of the 6 scores → final `risk_score` + `risk_label`.
- `explanation_generator` — builds a structured summary of all findings, asks the model for a
  3–5 sentence care-team explanation, falls back to deterministic text on any failure.
- `escalation_router` — applies pure escalation rules, then (if escalating) asks the model to
  write a care-coordinator notification, with a deterministic fallback.

### How the final score is weighted

Clinical priority is encoded as explicit weights (asserted at import time to sum to `1.0`):

| Agent | Weight |
|---|---|
| Medical history | 0.30 |
| Disease-specific risk | 0.30 |
| Current condition | 0.20 |
| Medications | 0.10 |
| Social factors | 0.05 |
| Appointment compliance | 0.05 |

Final label: `>= 7.0 → HIGH`, `>= 4.0 → MEDIUM`, else `LOW`. A patient is escalated when the
label is `HIGH` (or the score is `>= 7.0` when no label is available).

### Resilience — the pipeline always returns a complete, valid result

- A failed or timed-out agent never leaves an empty slot: `make_failed_result()` writes a neutral
  `5.0 / MEDIUM` marker with `success=False` and the error, and the agent name is recorded in
  `agents_failed` for debugging.
- Every LLM call has a deterministic fallback, so an API outage degrades the *prose*, not the result.
- All-agents-failed → automatic escalation to manual clinical review (fail-safe default).
- `AgentResult` validates itself on construction (score in 1–10, valid label, error required on
  failure), so an invalid result can't propagate downstream.

---

## Detailed flow

<div align="center">
  <a href="docs/detailed_flow.png">
    <img src="docs/detailed_flow.png" alt="Detailed flow: per-agent rules-then-LLM logic, result collection with timeout fallbacks, all-agents-failed fail-safe, and the escalation branches" width="480">
  </a>
  <br/>
  <sub><i>Click to enlarge · Mermaid source: <a href="docs/detailed_flow.mmd">docs/detailed_flow.mmd</a></i></sub>
</div>

---

## Tech stack

- **Python 3.12**
- **[LangGraph](https://langchain-ai.github.io/langgraph/)** — graph orchestration (`StateGraph`)
- **OpenAI Python SDK** — `gpt-4o-mini` for natural-language reasoning text only
- **python-dotenv** — environment configuration
- Standard library: `concurrent.futures` (parallelism), `dataclasses`, `typing.TypedDict`, `copy`, `uuid`, `time`

> The specific model (`gpt-4o-mini`) is a tech-stack detail, not part of the architecture — scoring
> and escalation logic are model-independent.

---

## Project structure

```
patient_readmission/
├── patient_readmission.py     # Core: state schema, 6 agents, supervisor, scorer, explainer, router
├── langgraph_pipeline.py      # Builds the LangGraph StateGraph; runs one sample patient + prints Mermaid
├── langgraph_pipeline.ipynb   # Notebook version with graph visualization and demo runs
├── test_pipeline.py           # End-to-end integration test across 5 patient scenarios
├── requirements.txt
├── .env.example
├── business_impact.md         # Architecture/design decisions and their business consequences
├── LICENSE
└── README.md
```

---

## Setup

```bash
# 1. (recommended) create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. configure your API key
cp .env.example .env          # then edit .env and set OPENAI_API_KEY
```

## Running it

**Run the LangGraph pipeline on a sample patient** (also prints the Mermaid graph):

```bash
python langgraph_pipeline.py
```

**Run the end-to-end integration tests** (5 scenarios: low / medium / high risk + 2 edge cases):

```bash
python test_pipeline.py
```

Each scenario is validated for score range, label/score consistency, non-empty explanation, a set
escalation flag, and total runtime. The integration tests make **real OpenAI API calls**, so they
require a valid `OPENAI_API_KEY` and will incur usage cost.

**Explore interactively:** open `langgraph_pipeline.ipynb` in Jupyter.

---

## Security & privacy

- **No real patient data.** All patients in the test files are synthetic.
- **No secrets in the repo.** `.env` is git-ignored; only `.env.example` (placeholders) is committed.
- **Deterministic, auditable scoring.** The LLM never sets a risk score or an escalation decision —
  it only writes explanatory text, so model behavior can't silently change a clinical recommendation.
- **Not for clinical use.** This is a portfolio/educational demonstration of multi-agent architecture,
  not a validated medical tool.
