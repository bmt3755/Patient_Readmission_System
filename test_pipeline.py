from __future__ import annotations

import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()  # loads OPENAI_API_KEY (and others) from .env in this directory

from patient_readmission import (
    AppointmentHistory,
    PatientInput,
    PatientState,
    SocialFactors,
    Vitals,
    create_initial_state,
    escalation_router,
    explanation_generator,
    risk_score_calculator,
    supervisor,
)

# ---------------------------------------------------------------------------
# Guard: fail fast if API key is missing
# ---------------------------------------------------------------------------

if not os.environ.get("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY environment variable is not set.")
    print("Set it before running: set OPENAI_API_KEY=your-key-here")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Test patients
# ---------------------------------------------------------------------------

PATIENTS: list[tuple[str, str, PatientInput]] = [
    (
        "LOW RISK",
        "Young, healthy, no conditions, perfect compliance",
        PatientInput(
            patient_id="PT-001",
            age=27,
            gender="Female",
            primary_diagnosis="Appendectomy recovery",
            comorbidities=[],
            vitals=Vitals(
                heart_rate=68,
                blood_pressure_systolic=118,
                blood_pressure_diastolic=76,
                temperature_f=98.6,
                oxygen_saturation=99.0,
            ),
            medications=[],
            social_factors=SocialFactors(
                lives_alone=False,
                has_family_support=True,
                has_insurance=True,
                insurance_type="PPO",
            ),
            appointment_history=AppointmentHistory(total_scheduled=4, total_missed=0),
        ),
    ),
    (
        "MEDIUM RISK",
        "Middle-aged, diabetes, some missed appointments",
        PatientInput(
            patient_id="PT-002",
            age=54,
            gender="Male",
            primary_diagnosis="Type 2 diabetes management",
            comorbidities=["diabetes", "hypertension"],
            vitals=Vitals(
                heart_rate=85,
                blood_pressure_systolic=145,
                blood_pressure_diastolic=92,
                temperature_f=98.9,
                oxygen_saturation=96.0,
            ),
            medications=["metformin", "lisinopril", "aspirin"],
            social_factors=SocialFactors(
                lives_alone=False,
                has_family_support=True,
                has_insurance=True,
                insurance_type="HMO",
            ),
            appointment_history=AppointmentHistory(total_scheduled=8, total_missed=2),
        ),
    ),
    (
        "HIGH RISK",
        "Elderly, heart failure + COPD + diabetes, lives alone, poor compliance",
        PatientInput(
            patient_id="PT-003",
            age=81,
            gender="Male",
            primary_diagnosis="Heart failure exacerbation",
            comorbidities=["heart failure", "COPD", "diabetes", "chronic kidney disease"],
            vitals=Vitals(
                heart_rate=112,
                blood_pressure_systolic=168,
                blood_pressure_diastolic=98,
                temperature_f=99.8,
                oxygen_saturation=89.0,
            ),
            medications=[
                "furosemide", "carvedilol", "lisinopril", "spironolactone",
                "metformin", "insulin", "albuterol", "tiotropium", "aspirin", "warfarin",
            ],
            social_factors=SocialFactors(
                lives_alone=True,
                has_family_support=False,
                has_insurance=False,
                insurance_type="",
            ),
            appointment_history=AppointmentHistory(total_scheduled=12, total_missed=9),
        ),
    ),
    (
        "EDGE CASE — Minimal Data",
        "No medications, no appointment history, no comorbidities",
        PatientInput(
            patient_id="PT-004",
            age=45,
            gender="Female",
            primary_diagnosis="Knee surgery recovery",
            comorbidities=[],
            vitals=Vitals(
                heart_rate=74,
                blood_pressure_systolic=122,
                blood_pressure_diastolic=80,
                temperature_f=98.4,
                oxygen_saturation=98.0,
            ),
            medications=[],
            social_factors=SocialFactors(
                lives_alone=False,
                has_family_support=True,
                has_insurance=True,
                insurance_type="Medicare",
            ),
            appointment_history=AppointmentHistory(total_scheduled=0, total_missed=0),
        ),
    ),
    (
        "EDGE CASE — Maximum Detail",
        "All fields filled, multiple high-risk conditions, moderate compliance",
        PatientInput(
            patient_id="PT-005",
            age=69,
            gender="Female",
            primary_diagnosis="Pneumonia with sepsis",
            comorbidities=["COPD", "diabetes", "stroke", "hypertension", "cirrhosis"],
            vitals=Vitals(
                heart_rate=104,
                blood_pressure_systolic=88,
                blood_pressure_diastolic=58,
                temperature_f=101.4,
                oxygen_saturation=91.0,
            ),
            medications=[
                "amoxicillin", "metformin", "insulin", "amlodipine",
                "atorvastatin", "clopidogrel", "omeprazole",
            ],
            social_factors=SocialFactors(
                lives_alone=True,
                has_family_support=False,
                has_insurance=True,
                insurance_type="Medicaid",
            ),
            appointment_history=AppointmentHistory(total_scheduled=10, total_missed=4),
        ),
    ),
]

# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(patient: PatientInput) -> tuple[PatientState, float]:
    """Runs the full pipeline and returns (final_state, elapsed_seconds)."""
    start = time.time()
    state = create_initial_state(patient)
    state = supervisor(state)
    state = risk_score_calculator(state)
    state = explanation_generator(state)
    state = escalation_router(state)
    elapsed = time.time() - start
    return state, elapsed

# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------

def validate(state: PatientState, elapsed: float) -> list[str]:
    """Returns a list of warning strings. Empty list means all checks passed."""
    warnings = []

    score = state.get("risk_score")
    label = state.get("risk_label")
    explanation = state.get("explanation")
    escalate = state.get("escalate")

    if score is None:
        warnings.append("risk_score is None")
    elif not (1.0 <= score <= 10.0):
        warnings.append(f"risk_score {score:.2f} is outside 1–10")

    if label not in {"LOW", "MEDIUM", "HIGH"}:
        warnings.append(f"risk_label '{label}' is not LOW/MEDIUM/HIGH")

    if score is not None and label:
        expected = "HIGH" if score >= 7.0 else ("MEDIUM" if score >= 4.0 else "LOW")
        if label != expected:
            warnings.append(f"label '{label}' does not match score {score:.2f} (expected {expected})")

    if not explanation or not explanation.strip():
        warnings.append("explanation is empty")

    if escalate is None:
        warnings.append("escalate flag is None")

    if elapsed > 15.0:
        warnings.append(f"total time {elapsed:.2f}s exceeds 15-second limit")

    return warnings

# ---------------------------------------------------------------------------
# Printer
# ---------------------------------------------------------------------------

def print_result(
    scenario: str,
    description: str,
    state: PatientState,
    elapsed: float,
    warnings: list[str],
) -> None:
    score = state.get("risk_score")
    label = state.get("risk_label")
    escalate = state.get("escalate")
    agents_failed = state.get("agents_failed", [])
    explanation = state.get("explanation", "")

    status = "PASS" if not warnings else "WARN"

    print("=" * 70)
    print(f"  {scenario}  |  {status}")
    print(f"  {description}")
    print("-" * 70)
    print(f"  Score      : {score:.1f}/10" if score is not None else "  Score      : N/A")
    print(f"  Label      : {label}")
    print(f"  Escalate   : {escalate}")
    print(f"  Time       : {elapsed:.2f}s")
    print(f"  Agents OK  : {6 - len(agents_failed)}/6")
    if agents_failed:
        print(f"  Failed     : {', '.join(agents_failed)}")
    print(f"\n  Explanation:\n  {explanation[:400]}{'...' if len(explanation or '') > 400 else ''}")
    if warnings:
        print(f"\n  WARNINGS:")
        for w in warnings:
            print(f"    - {w}")
    print()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\nPatient Readmission Risk — End-to-End Integration Tests")
    print(f"Running {len(PATIENTS)} test patients against real OpenAI API\n")

    total_pass = 0
    total_warn = 0

    for scenario, description, patient in PATIENTS:
        state, elapsed = run_pipeline(patient)
        warnings = validate(state, elapsed)
        print_result(scenario, description, state, elapsed, warnings)
        if warnings:
            total_warn += 1
        else:
            total_pass += 1

    print("=" * 70)
    print(f"  Results: {total_pass} passed, {total_warn} with warnings  (out of {len(PATIENTS)})")
    print("=" * 70)
