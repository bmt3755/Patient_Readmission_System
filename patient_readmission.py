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


