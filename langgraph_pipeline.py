from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, START, END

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
# Build the graph
# ---------------------------------------------------------------------------
#
# Flow:
#
#   START
#     │
#     ▼
#  supervisor          ← launches 6 agents in parallel internally (ThreadPoolExecutor)
#     │                  waits up to 8s, collects all AgentResults into state
#     ▼
#  risk_score_calculator  ← pure math, weighted average of 6 scores → risk_score + risk_label
#     │
#     ▼
#  explanation_generator  ← builds structured summary, calls gpt-4o-mini → explanation
#     │
#     ▼
#  escalation_router      ← rules decide escalate flag, AI writes care coordinator notification
#     │
#     ▼
#    END

graph = StateGraph(PatientState)

graph.add_node("supervisor",             supervisor)
graph.add_node("risk_score_calculator",  risk_score_calculator)
graph.add_node("explanation_generator",  explanation_generator)
graph.add_node("escalation_router",      escalation_router)

graph.add_edge(START,                    "supervisor")
graph.add_edge("supervisor",             "risk_score_calculator")
graph.add_edge("risk_score_calculator",  "explanation_generator")
graph.add_edge("explanation_generator",  "escalation_router")
graph.add_edge("escalation_router",      END)

app = graph.compile()

# ---------------------------------------------------------------------------
# Mermaid diagram — paste at https://mermaid.live to visualize
# ---------------------------------------------------------------------------

print("-- Mermaid diagram ------------------------------------------")
print(app.get_graph().draw_mermaid())
print("-------------------------------------------------------------\n")

# ---------------------------------------------------------------------------
# Run a sample patient through the graph
# ---------------------------------------------------------------------------

high_risk_patient = PatientInput(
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
)

initial_state = create_initial_state(high_risk_patient)

print(f"Running patient {high_risk_patient.patient_id} through LangGraph pipeline...\n")

final_state = app.invoke(initial_state)

print(f"Risk Score  : {final_state['risk_score']:.1f}/10")
print(f"Risk Label  : {final_state['risk_label']}")
print(f"Escalate    : {final_state['escalate']}")
print(f"Agents OK   : {6 - len(final_state['agents_failed'])}/6")
if final_state["agents_failed"]:
    print(f"Failed      : {', '.join(final_state['agents_failed'])}")
print(f"\nExplanation:\n{final_state['explanation']}")
