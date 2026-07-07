"""
main.py
Entry point: run an interactive loop for consultations using the orchestrator agent.
"""
from agents.orchestrator_agent import create_orchestrator_agent
from utils.helper import pretty_print, save_patient_tab, simple_log, ensure_dir
import json, os

def main():
    ensure_dir("logs")
    orchestrator = create_orchestrator_agent(verbose=True)

    session_counter = 0
    print("Medical Multi-Agent Consultation (Orchestrator) — type 'exit' to quit.\n")

    while True:
        user = input("Doctor> Enter chief complaint or patient summary: ").strip()
        if not user:
            continue
        if user.lower() in ("exit", "quit"):
            break

        session_counter += 1
        simple_log(f"Session {session_counter} started. Chief complaint: {user}")

        # Run Orchestrator — AgentExecutor expects a dict input for many setups; we pass {"input": ...}
        try:
            orchestrator_result = orchestrator.invoke({"input": user})
        except Exception as e:
            simple_log(f"Orchestrator error: {e}")
            orchestrator_result = {"error": str(e)}

        print("\n--- Orchestrator Result ---")
        pretty_print(orchestrator_result)

        # Save a patient tab for this session
        patient_tab = {
            "session": session_counter,
            "chief_complaint": user,
            "orchestrator_result": orchestrator_result
        }

        path = save_patient_tab(patient_tab)
        simple_log(f"Saved patient tab: {path}\n")

    print("Exiting. Goodbye.")

if __name__ == "__main__":
    main()
