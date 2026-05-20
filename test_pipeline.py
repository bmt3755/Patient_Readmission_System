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

