from __future__ import annotations

import copy
import os
import uuid
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import TypedDict

import openai


# ---------------------------------------------------------------------------
# Patient Input
# ---------------------------------------------------------------------------

@dataclass
class SocialFactors:
    lives_alone: bool
    has_family_support: bool
    has_insurance: bool
    insurance_type: str = ""


@dataclass
class AppointmentHistory:
    total_scheduled: int
    total_missed: int

    @property
    def compliance_rate(self) -> float:
        if self.total_scheduled == 0:
            return 1.0
        return (self.total_scheduled - self.total_missed) / self.total_scheduled


@dataclass
class Vitals:
    heart_rate: float
    blood_pressure_systolic: float
    blood_pressure_diastolic: float
    temperature_f: float
    oxygen_saturation: float


@dataclass
class PatientInput:
    patient_id: str
    age: int
    gender: str
    primary_diagnosis: str
    comorbidities: list[str]
    vitals: Vitals
    medications: list[str]
    social_factors: SocialFactors
    appointment_history: AppointmentHistory

    def __post_init__(self):
        if not self.patient_id or not self.patient_id.strip():
            raise ValueError("patient_id cannot be blank")
        if self.age <= 0:
            raise ValueError(f"age must be a positive integer, got {self.age}")


# ---------------------------------------------------------------------------
# Agent Result
# ---------------------------------------------------------------------------

VALID_LABELS = {"LOW", "MEDIUM", "HIGH"}


@dataclass
class AgentResult:
    score: float
    label: str
    reason: str
    success: bool
    error: str | None
    duration_ms: float

    def __post_init__(self):
        if not (1.0 <= self.score <= 10.0):
            raise ValueError(f"score must be between 1.0 and 10.0, got {self.score}")
        if self.label not in VALID_LABELS:
            raise ValueError(f"label must be one of {VALID_LABELS}, got '{self.label}'")
        if not self.success and not self.error:
            raise ValueError("error message is required when success=False")
        if self.duration_ms < 0:
            raise ValueError(f"duration_ms cannot be negative, got {self.duration_ms}")


def make_failed_result(error: str, duration_ms: float = 0.0) -> AgentResult:
    """Returns a safe failure marker so a failed agent never leaves an empty slot."""
    return AgentResult(
        score=5.0,
        label="MEDIUM",
        reason="Agent failed — defaulting to neutral score.",
        success=False,
        error=error,
        duration_ms=duration_ms,
    )


# ---------------------------------------------------------------------------
# Patient State (flows through the entire system)
# ---------------------------------------------------------------------------

class PatientState(TypedDict):
    # Input
    patient: PatientInput

    # Parallel agent results (None until each agent writes its result)
    medical_history_result: AgentResult | None
    current_condition_result: AgentResult | None
    medications_result: AgentResult | None
    social_factors_result: AgentResult | None
    appointment_compliance_result: AgentResult | None
    disease_specific_risk_result: AgentResult | None

    # Sequential stage outputs
    risk_score: float | None
    risk_label: str | None
    explanation: str | None
    escalate: bool | None

    # Session metadata
    run_id: str
    started_at: float
    agents_failed: list[str]


def create_initial_state(patient: PatientInput) -> PatientState:
    """Creates a fresh PatientState with all result slots empty."""
    return PatientState(
        patient=patient,
        medical_history_result=None,
        current_condition_result=None,
        medications_result=None,
        social_factors_result=None,
        appointment_compliance_result=None,
        disease_specific_risk_result=None,
        risk_score=None,
        risk_label=None,
        explanation=None,
        escalate=None,
        run_id=str(uuid.uuid4()),
        started_at=time.time(),
        agents_failed=[],
    )


# ---------------------------------------------------------------------------
# Medical History Analyzer Agent
# ---------------------------------------------------------------------------

def _score_to_label(score: float) -> str:
    if score <= 3.0:
        return "LOW"
    if score <= 6.0:
        return "MEDIUM"
    return "HIGH"


def _rules_score(patient: PatientInput) -> float:
    """Fixed point rules — fast, auditable, no AI needed."""
    score = 1.0
    score += min(len(patient.comorbidities), 4)  # cap at +4 so one factor can't dominate

    missed_rate = 1.0 - patient.appointment_history.compliance_rate
    if missed_rate > 0.5:
        score += 2.0
    elif missed_rate > 0.25:
        score += 1.0

    if patient.age >= 80:
        score += 2.0
    elif patient.age >= 65:
        score += 1.0

    return max(1.0, min(10.0, score))


def _call_ai(prompt: str) -> str | None:
    """Shared helper — calls gpt-4o-mini and returns the text, or None on failure."""
    try:
        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        message = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=80,
            messages=[{"role": "user", "content": prompt}],
        )
        content = message.choices[0].message.content
        return content.strip() if content else None
    except Exception:
        return None


def _medical_history_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    diseases = ", ".join(patient.comorbidities) if patient.comorbidities else "none on record"
    missed = patient.appointment_history.total_missed
    scheduled = patient.appointment_history.total_scheduled
    prompt = (
        f"A patient aged {patient.age} with these chronic conditions: {diseases}. "
        f"They missed {missed} of {scheduled} past appointments. "
        f"A rules-based system scored their medical history readmission risk at "
        f"{rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Be specific about which factors drove the score. Do not use medical jargon."
    )
    return _call_ai(prompt)


def medical_history_analyzer(state: PatientState) -> PatientState:
    """Analyzes medical history risk. Runs as one of 6 parallel agents."""
    start = time.time()
    patient = state["patient"]

    try:
        rules_score = _rules_score(patient)
        label = _score_to_label(rules_score)

        ai_text = _medical_history_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            diseases = ", ".join(patient.comorbidities) if patient.comorbidities else "none"
            reason = (
                f"Rules-based score {rules_score:.1f}/10 based on "
                f"{len(patient.comorbidities)} chronic condition(s) ({diseases}), "
                f"age {patient.age}, and appointment compliance rate "
                f"{patient.appointment_history.compliance_rate:.0%}."
            )

        result = AgentResult(
            score=rules_score,
            label=label,
            reason=reason,
            success=True,
            error=None,
            duration_ms=(time.time() - start) * 1000,
        )

    except Exception as exc:
        duration_ms = (time.time() - start) * 1000
        result = make_failed_result(error=str(exc), duration_ms=duration_ms)
        state["agents_failed"].append("medical_history")

    state["medical_history_result"] = result
    return state


# ---------------------------------------------------------------------------
# Current Condition Analyzer Agent
# ---------------------------------------------------------------------------

def _current_condition_rules_score(patient: PatientInput) -> float:
    score = 1.0
    v = patient.vitals

    if v.oxygen_saturation < 90:
        score += 3.0
    elif v.oxygen_saturation < 95:
        score += 2.0

    if v.blood_pressure_systolic > 180 or v.blood_pressure_systolic < 80:
        score += 2.0
    elif v.blood_pressure_systolic > 160 or v.blood_pressure_systolic < 90:
        score += 1.0

    if v.heart_rate > 120 or v.heart_rate < 45:
        score += 2.0
    elif v.heart_rate > 100 or v.heart_rate < 55:
        score += 1.0

    if v.temperature_f > 102 or v.temperature_f < 96:
        score += 1.0

    if patient.age >= 80:
        score += 2.0
    elif patient.age >= 65:
        score += 1.0

    return max(1.0, min(10.0, score))


def _current_condition_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    v = patient.vitals
    prompt = (
        f"A patient aged {patient.age} with primary diagnosis: {patient.primary_diagnosis}. "
        f"Current vitals — heart rate: {v.heart_rate}, blood pressure: {v.blood_pressure_systolic}/{v.blood_pressure_diastolic}, "
        f"temperature: {v.temperature_f}°F, oxygen saturation: {v.oxygen_saturation}%. "
        f"A rules-based system scored their current condition readmission risk at {rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Be specific about which vitals drove the score. Do not use medical jargon."
    )
    return _call_ai(prompt)


def current_condition_analyzer(state: PatientState) -> PatientState:
    start = time.time()
    patient = state["patient"]
    try:
        rules_score = _current_condition_rules_score(patient)
        label = _score_to_label(rules_score)
        ai_text = _current_condition_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            v = patient.vitals
            reason = (
                f"Rules-based score {rules_score:.1f}/10 based on vitals: "
                f"O2 sat {v.oxygen_saturation}%, BP {v.blood_pressure_systolic}/{v.blood_pressure_diastolic}, "
                f"HR {v.heart_rate}, temp {v.temperature_f}°F, age {patient.age}."
            )
        result = AgentResult(
            score=rules_score, label=label, reason=reason,
            success=True, error=None, duration_ms=(time.time() - start) * 1000,
        )
    except Exception as exc:
        result = make_failed_result(error=str(exc), duration_ms=(time.time() - start) * 1000)
        state["agents_failed"].append("current_condition")
    state["current_condition_result"] = result
    return state


# ---------------------------------------------------------------------------
# Medications Analyzer Agent
# ---------------------------------------------------------------------------

def _medications_rules_score(patient: PatientInput) -> float:
    score = 1.0
    med_count = len(patient.medications)

    if med_count > 10:
        score += 4.0
    elif med_count > 5:
        score += 2.0
    elif med_count > 0:
        score += 1.0

    score += min(len(patient.comorbidities) * 0.5, 2.0)

    if patient.age >= 80:
        score += 2.0
    elif patient.age >= 65:
        score += 1.0

    return max(1.0, min(10.0, score))


def _medications_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    meds = ", ".join(patient.medications) if patient.medications else "none on record"
    diseases = ", ".join(patient.comorbidities) if patient.comorbidities else "none"
    prompt = (
        f"A patient aged {patient.age} is taking {len(patient.medications)} medication(s): {meds}. "
        f"Their chronic conditions are: {diseases}. "
        f"A rules-based system scored their medication-related readmission risk at {rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Focus on polypharmacy risk and how the number of medications relates to readmission. Do not use medical jargon."
    )
    return _call_ai(prompt)


def medications_analyzer(state: PatientState) -> PatientState:
    start = time.time()
    patient = state["patient"]
    try:
        rules_score = _medications_rules_score(patient)
        label = _score_to_label(rules_score)
        ai_text = _medications_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            reason = (
                f"Rules-based score {rules_score:.1f}/10 based on "
                f"{len(patient.medications)} medication(s), "
                f"{len(patient.comorbidities)} chronic condition(s), age {patient.age}."
            )
        result = AgentResult(
            score=rules_score, label=label, reason=reason,
            success=True, error=None, duration_ms=(time.time() - start) * 1000,
        )
    except Exception as exc:
        result = make_failed_result(error=str(exc), duration_ms=(time.time() - start) * 1000)
        state["agents_failed"].append("medications")
    state["medications_result"] = result
    return state


# ---------------------------------------------------------------------------
# Social Factors Checker Agent
# ---------------------------------------------------------------------------

def _social_factors_rules_score(patient: PatientInput) -> float:
    score = 1.0
    sf = patient.social_factors

    if sf.lives_alone:
        score += 2.0
    if not sf.has_family_support:
        score += 2.0
    if not sf.has_insurance:
        score += 3.0

    if patient.age >= 65 and sf.lives_alone:
        score += 1.0

    return max(1.0, min(10.0, score))


def _social_factors_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    sf = patient.social_factors
    living = "lives alone" if sf.lives_alone else "does not live alone"
    support = "has family support" if sf.has_family_support else "has no family support"
    insurance = f"has insurance ({sf.insurance_type})" if sf.has_insurance else "has no insurance"
    prompt = (
        f"A patient aged {patient.age} — {living}, {support}, {insurance}. "
        f"A rules-based system scored their social readmission risk at {rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Focus on how their home situation and support network affect their chance of being readmitted. Do not use medical jargon."
    )
    return _call_ai(prompt)


def social_factors_checker(state: PatientState) -> PatientState:
    start = time.time()
    patient = state["patient"]
    try:
        rules_score = _social_factors_rules_score(patient)
        label = _score_to_label(rules_score)
        ai_text = _social_factors_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            sf = patient.social_factors
            reason = (
                f"Rules-based score {rules_score:.1f}/10 — "
                f"lives alone: {sf.lives_alone}, family support: {sf.has_family_support}, "
                f"insurance: {sf.has_insurance}."
            )
        result = AgentResult(
            score=rules_score, label=label, reason=reason,
            success=True, error=None, duration_ms=(time.time() - start) * 1000,
        )
    except Exception as exc:
        result = make_failed_result(error=str(exc), duration_ms=(time.time() - start) * 1000)
        state["agents_failed"].append("social_factors")
    state["social_factors_result"] = result
    return state


# ---------------------------------------------------------------------------
# Appointment Compliance Checker Agent
# ---------------------------------------------------------------------------

def _appointment_compliance_rules_score(patient: PatientInput) -> float:
    ah = patient.appointment_history
    if ah.total_scheduled == 0:
        return 3.0  # no history — mild uncertainty, not high risk

    missed_rate = 1.0 - ah.compliance_rate
    if missed_rate >= 0.75:
        score = 9.0
    elif missed_rate >= 0.5:
        score = 7.0
    elif missed_rate >= 0.25:
        score = 5.0
    elif missed_rate > 0:
        score = 3.0
    else:
        score = 1.0

    return max(1.0, min(10.0, score))


def _appointment_compliance_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    ah = patient.appointment_history
    rate = f"{ah.compliance_rate:.0%}"
    prompt = (
        f"A patient kept {ah.total_scheduled - ah.total_missed} of {ah.total_scheduled} scheduled appointments "
        f"(compliance rate: {rate}). "
        f"A rules-based system scored their appointment compliance readmission risk at {rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Focus on how missing appointments relates to the chance of being readmitted. Do not use medical jargon."
    )
    return _call_ai(prompt)


def appointment_compliance_checker(state: PatientState) -> PatientState:
    start = time.time()
    patient = state["patient"]
    try:
        rules_score = _appointment_compliance_rules_score(patient)
        label = _score_to_label(rules_score)
        ai_text = _appointment_compliance_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            ah = patient.appointment_history
            reason = (
                f"Rules-based score {rules_score:.1f}/10 — "
                f"missed {ah.total_missed} of {ah.total_scheduled} appointments "
                f"(compliance rate: {ah.compliance_rate:.0%})."
            )
        result = AgentResult(
            score=rules_score, label=label, reason=reason,
            success=True, error=None, duration_ms=(time.time() - start) * 1000,
        )
    except Exception as exc:
        result = make_failed_result(error=str(exc), duration_ms=(time.time() - start) * 1000)
        state["agents_failed"].append("appointment_compliance")
    state["appointment_compliance_result"] = result
    return state


# ---------------------------------------------------------------------------
# Disease-Specific Risk Checker Agent
# ---------------------------------------------------------------------------

_HIGH_RISK_DIAGNOSES = {
    "heart failure", "chf", "copd", "diabetes", "pneumonia", "sepsis",
    "ckd", "chronic kidney disease", "cirrhosis", "stroke", "ami",
    "acute myocardial infarction", "heart attack",
}


def _disease_specific_rules_score(patient: PatientInput) -> float:
    score = 1.0

    all_conditions = [patient.primary_diagnosis.lower()] + [c.lower() for c in patient.comorbidities]
    high_risk_matches = sum(
        1 for condition in all_conditions
        if any(hr in condition for hr in _HIGH_RISK_DIAGNOSES)
    )
    score += min(high_risk_matches * 2.0, 5.0)

    score += min(len(patient.comorbidities) * 0.5, 2.0)

    if patient.age >= 80:
        score += 2.0
    elif patient.age >= 65:
        score += 1.0

    return max(1.0, min(10.0, score))


def _disease_specific_ai_reason(patient: PatientInput, rules_score: float, label: str) -> str | None:
    diseases = ", ".join(patient.comorbidities) if patient.comorbidities else "none"
    prompt = (
        f"A patient aged {patient.age} with primary diagnosis: {patient.primary_diagnosis}. "
        f"Additional chronic conditions: {diseases}. "
        f"A rules-based system scored their disease-specific readmission risk at {rules_score:.1f}/10 ({label}). "
        "Write one or two plain English sentences explaining this risk level to a hospital care team. "
        "Focus on which specific diseases are known to cause high readmission rates. Do not use medical jargon."
    )
    return _call_ai(prompt)


def disease_specific_risk_checker(state: PatientState) -> PatientState:
    start = time.time()
    patient = state["patient"]
    try:
        rules_score = _disease_specific_rules_score(patient)
        label = _score_to_label(rules_score)
        ai_text = _disease_specific_ai_reason(patient, rules_score, label)
        if ai_text:
            reason = ai_text
        else:
            diseases = ", ".join(patient.comorbidities) if patient.comorbidities else "none"
            reason = (
                f"Rules-based score {rules_score:.1f}/10 — "
                f"primary diagnosis: {patient.primary_diagnosis}, "
                f"comorbidities: {diseases}, age {patient.age}."
            )
        result = AgentResult(
            score=rules_score, label=label, reason=reason,
            success=True, error=None, duration_ms=(time.time() - start) * 1000,
        )
    except Exception as exc:
        result = make_failed_result(error=str(exc), duration_ms=(time.time() - start) * 1000)
        state["agents_failed"].append("disease_specific_risk")
    state["disease_specific_risk_result"] = result
    return state


# ---------------------------------------------------------------------------
# Supervisor Agent
# ---------------------------------------------------------------------------

_SUPERVISOR_TIMEOUT = 8.0  # seconds — AI calls via OpenAI typically take 2-4s each

_AGENT_REGISTRY: list[tuple[str, str]] = [
    ("medical_history",        "medical_history_result"),
    ("current_condition",      "current_condition_result"),
    ("medications",            "medications_result"),
    ("social_factors",         "social_factors_result"),
    ("appointment_compliance", "appointment_compliance_result"),
    ("disease_specific_risk",  "disease_specific_risk_result"),
]

_AGENT_FNS = {
    "medical_history":        medical_history_analyzer,
    "current_condition":      current_condition_analyzer,
    "medications":            medications_analyzer,
    "social_factors":         social_factors_checker,
    "appointment_compliance": appointment_compliance_checker,
    "disease_specific_risk":  disease_specific_risk_checker,
}


def _run_single_agent(
    name: str,
    result_key: str,
    state_snapshot: PatientState,
) -> tuple[str, str, AgentResult]:
    """Runs one agent on a private copy of state. Returns (name, result_key, result)."""
    start = time.time()
    try:
        agent_state = copy.deepcopy(state_snapshot)
        returned_state = _AGENT_FNS[name](agent_state)
        result = returned_state[result_key]  # type: ignore[literal-required]
        return name, result_key, result
    except Exception as exc:
        duration_ms = (time.time() - start) * 1000
        return name, result_key, make_failed_result(error=str(exc), duration_ms=duration_ms)


def supervisor(state: PatientState) -> PatientState:
    """Launches all 6 agents in parallel, waits up to 4 seconds, then collects results."""
    state_snapshot = copy.deepcopy(state)

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_meta = {
            executor.submit(_run_single_agent, name, key, state_snapshot): (name, key)
            for name, key in _AGENT_REGISTRY
        }

        done, pending = wait(future_to_meta.keys(), timeout=_SUPERVISOR_TIMEOUT)

        # Collect results from agents that finished in time
        for future in done:
            name, key = future_to_meta[future]
            try:
                _, _, result = future.result()
            except Exception as exc:
                result = make_failed_result(error=str(exc))
            state[key] = result  # type: ignore[literal-required]
            if not result.success:
                state["agents_failed"].append(name)

        # Cancel timed-out agents and write fallback results
        for future in pending:
            future.cancel()
            name, key = future_to_meta[future]
            state[key] = make_failed_result(  # type: ignore[literal-required]
                error=f"{name} timed out after {_SUPERVISOR_TIMEOUT}s"
            )
            state["agents_failed"].append(name)

    # If every agent failed, escalate immediately so downstream steps don't guess
    if len(state["agents_failed"]) == len(_AGENT_REGISTRY):
        state["escalate"] = True

    return state


# ---------------------------------------------------------------------------
# Risk Score Calculator (sequential — runs after supervisor)
# ---------------------------------------------------------------------------

_WEIGHTS: dict[str, float] = {
    "medical_history":        0.30,
    "disease_specific_risk":  0.30,
    "current_condition":      0.20,
    "medications":            0.10,
    "social_factors":         0.05,
    "appointment_compliance": 0.05,
}

assert abs(sum(_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

_RESULT_KEY_FOR: dict[str, str] = {
    "medical_history":        "medical_history_result",
    "disease_specific_risk":  "disease_specific_risk_result",
    "current_condition":      "current_condition_result",
    "medications":            "medications_result",
    "social_factors":         "social_factors_result",
    "appointment_compliance": "appointment_compliance_result",
}


def _weighted_score(state: PatientState) -> float:
    total = 0.0
    for agent_name, weight in _WEIGHTS.items():
        result: AgentResult | None = state[_RESULT_KEY_FOR[agent_name]]  # type: ignore[literal-required]
        if result is None:
            # Slot never filled — treat as failed, use neutral fallback score
            state["agents_failed"].append(agent_name)
            score = 5.0
        else:
            score = result.score
        total += score * weight
    return max(1.0, min(10.0, total))


def _label_from_score(score: float) -> str:
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MEDIUM"
    return "LOW"


def risk_score_calculator(state: PatientState) -> PatientState:
    """Computes the final weighted risk score from all 6 agent results."""
    # All-agents-failed path: supervisor already set escalate=True;
    # write a neutral placeholder so downstream steps always have a value.
    if state.get("escalate") is True:
        state["risk_score"] = 5.0
        state["risk_label"] = "MEDIUM"
        return state

    score = _weighted_score(state)
    state["risk_score"] = score
    state["risk_label"] = _label_from_score(score)
    return state


# ---------------------------------------------------------------------------
# Explanation Generator (sequential — runs after risk_score_calculator)
# ---------------------------------------------------------------------------

_AGENT_DISPLAY_NAMES = {
    "medical_history":        "Medical History",
    "current_condition":      "Current Condition",
    "medications":            "Medications",
    "social_factors":         "Social Factors",
    "appointment_compliance": "Appointment Compliance",
    "disease_specific_risk":  "Disease-Specific Risk",
}


def _build_structured_summary(state: PatientState) -> str:
    """Builds a clean structured summary of agent findings for the AI prompt."""
    lines: list[str] = [
        f"Final risk score: {state['risk_score']:.1f}/10 ({state['risk_label']})",
        "",
        "Agent findings:",
    ]
    for agent_name, result_key in _RESULT_KEY_FOR.items():
        result: AgentResult | None = state[result_key]  # type: ignore[literal-required]
        display = _AGENT_DISPLAY_NAMES[agent_name]
        if result is None or not result.success:
            lines.append(f"  - {display}: FAILED (no data available)")
        else:
            lines.append(f"  - {display} [{result.label}, score {result.score:.1f}]: {result.reason}")

    if state["agents_failed"]:
        failed_display = ", ".join(
            _AGENT_DISPLAY_NAMES.get(n, n) for n in state["agents_failed"]
        )
        lines.append(f"\nFailed analyzers: {failed_display}")

    return "\n".join(lines)


def _build_fallback_explanation(state: PatientState) -> str:
    """Readable plain-text fallback used when the AI call fails."""
    if state.get("escalate") is True:
        return (
            "All risk analyzers failed to complete. "
            "Manual clinical review is required before discharge decisions are made."
        )

    score = state.get("risk_score") or 5.0
    label = state.get("risk_label") or "MEDIUM"

    high_agents = []
    for agent_name, result_key in _RESULT_KEY_FOR.items():
        result: AgentResult | None = state[result_key]  # type: ignore[literal-required]
        if result and result.success and result.label == "HIGH":
            high_agents.append(_AGENT_DISPLAY_NAMES[agent_name])

    parts = [f"Overall readmission risk: {label} (score {score:.1f}/10)."]
    if high_agents:
        parts.append(f"Elevated risk flagged in: {', '.join(high_agents)}.")
    if state["agents_failed"]:
        failed_display = ", ".join(
            _AGENT_DISPLAY_NAMES.get(n, n) for n in state["agents_failed"]
        )
        parts.append(f"Note: the following analyzers did not complete — {failed_display}.")
    if label == "HIGH":
        parts.append(
            "Recommend: care coordinator follow-up within 48 hours, "
            "medication reconciliation, and confirmed post-discharge appointment."
        )
    return " ".join(parts)


def _ai_explanation(summary: str, label: str) -> str | None:
    """Asks gpt-4o-mini to turn the structured summary into a doctor-friendly narrative."""
    intervention_note = (
        " Include 1–2 specific recommended interventions tailored to the flagged risk factors."
        if label == "HIGH" else ""
    )
    prompt = (
        "You are a clinical decision support system. "
        "Based on the following risk analysis summary, write a clear 3–5 sentence explanation "
        "for a hospital care team explaining why this patient has this readmission risk level. "
        "Use plain, professional language — no medical jargon. "
        "Highlight the most important risk factors."
        f"{intervention_note}\n\n"
        f"{summary}"
    )
    return _call_ai(prompt)


def explanation_generator(state: PatientState) -> PatientState:
    """Generates a plain English explanation of the patient's risk level."""
    fallback = _build_fallback_explanation(state)

    if state.get("escalate") is True:
        state["explanation"] = fallback
        return state

    summary = _build_structured_summary(state)
    label = state.get("risk_label") or "MEDIUM"

    ai_text = _ai_explanation(summary, label)
    state["explanation"] = ai_text if ai_text else fallback
    return state


# ---------------------------------------------------------------------------
# Escalation Router (final sequential step)
# ---------------------------------------------------------------------------

def _escalation_rules(label: str | None, score: float | None) -> bool:
    """Pure rules — returns True if patient should be escalated to care coordinator."""
    if label == "HIGH":
        return True
    if label is None:
        # Derive from score if label is missing
        if score is None:
            return True  # no data at all — escalate as safe default
        return score >= 7.0
    return False


def _top_high_agents(state: PatientState) -> list[str]:
    """Returns display names of agents that flagged HIGH risk."""
    high = []
    for agent_name, result_key in _RESULT_KEY_FOR.items():
        result: AgentResult | None = state[result_key]  # type: ignore[literal-required]
        if result and result.success and result.label == "HIGH":
            high.append(_AGENT_DISPLAY_NAMES[agent_name])
    return high


def _build_fallback_notification(state: PatientState, escalate: bool) -> str:
    """Readable fallback used when AI call fails or is skipped."""
    score = state.get("risk_score") or 5.0
    label = state.get("risk_label") or "MEDIUM"
    patient = state["patient"]

    if state.get("escalate") is True and not state.get("risk_score"):
        return (
            f"URGENT — Manual Review Required\n"
            f"Patient: {patient.patient_id}, Age {patient.age}\n"
            f"All risk analyzers failed. Risk level cannot be determined automatically. "
            f"Clinical review is required before discharge."
        )

    high_agents = _top_high_agents(state)
    header = "ESCALATION ALERT" if escalate else f"Discharge Summary — {label} Risk"

    lines = [
        header,
        f"Patient: {patient.patient_id}, Age {patient.age}, Diagnosis: {patient.primary_diagnosis}",
        f"Risk Score: {score:.1f}/10 ({label})",
    ]
    if high_agents:
        lines.append(f"Elevated risk areas: {', '.join(high_agents)}")
    if state["agents_failed"]:
        failed_display = ", ".join(
            _AGENT_DISPLAY_NAMES.get(n, n) for n in state["agents_failed"]
        )
        lines.append(f"Note: analyzers that did not complete — {failed_display}")
    if escalate:
        lines.append("Action required: care coordinator follow-up before discharge.")
    elif label == "MEDIUM":
        lines.append("Recommendation: confirm follow-up appointment is scheduled.")
    else:
        lines.append("No immediate follow-up action required.")

    if state.get("explanation"):
        lines += ["", "Risk summary:", state["explanation"]]

    return "\n".join(lines)


def _ai_notification(state: PatientState) -> str | None:
    """Asks gpt-4o-mini to write a tailored care coordinator notification."""
    score = state.get("risk_score") or 5.0
    label = state.get("risk_label") or "HIGH"
    patient = state["patient"]
    high_agents = _top_high_agents(state)
    explanation = state.get("explanation") or "No explanation available."

    high_str = ", ".join(high_agents) if high_agents else "none specifically flagged"

    prompt = (
        "You are a clinical decision support system. "
        "Write a concise, professional escalation notification for a hospital care coordinator. "
        "Use plain language — no jargon. Include: patient summary, risk level, top concerns, "
        "and 1–2 specific recommended actions before discharge. Keep it under 150 words.\n\n"
        f"Patient ID: {patient.patient_id}, Age: {patient.age}, "
        f"Primary diagnosis: {patient.primary_diagnosis}\n"
        f"Final risk score: {score:.1f}/10 ({label})\n"
        f"Highest-risk areas: {high_str}\n"
        f"Risk explanation: {explanation}"
    )
    return _call_ai(prompt)


def escalation_router(state: PatientState) -> PatientState:
    """Decides escalation via rules, then uses AI to write the care coordinator notification."""
    # All-agents-failed path — escalation already set by supervisor
    if state.get("escalate") is True and state.get("risk_score") is None:
        state["explanation"] = _build_fallback_notification(state, escalate=True)
        return state

    score = state.get("risk_score")
    label = state.get("risk_label")
    escalate = _escalation_rules(label, score)
    state["escalate"] = escalate

    if escalate:
        notification = _ai_notification(state)
        state["explanation"] = notification if notification else _build_fallback_notification(state, escalate=True)
    else:
        state["explanation"] = _build_fallback_notification(state, escalate=False)

    return state
