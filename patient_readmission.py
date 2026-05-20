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


