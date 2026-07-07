"""
agents/orchestrator_agent.py
Top-level ReAct orchestrator that decides which specialized agent to call.
Uses create_react_agent + AgentExecutor.
"""
from langchain_groq import ChatGroq
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
# Optionally load a ReAct-style prompt from hub; we'll use default when not available
# from langchain import hub

from agents.history_agent import create_history_agent
from agents.exam_agent import create_exam_agent
from agents.diagnosis_agent import create_diagnosis_agent
from agents.treatment_agent import create_treatment_agent

from utils.helper import simple_log

def create_orchestrator_agent(verbose: bool = True):
    """
    Build the orchestrator using ReAct pattern.
    The orchestrator is itself an agent that can call specialized agent functions (wrapped as Tools).
    """
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)

    # Create tools wrapping our specialized agents (functions)
    history_tool = Tool(
        name="HistoryAgent",
        func=create_history_agent(),
        description="Extract structured history (chief complaint, duration, symptoms)."
    )
    exam_tool = Tool(
        name="ExamAgent",
        func=create_exam_agent(),
        description="Generate follow-up questions (11-12) and examination points."
    )
    diagnosis_tool = Tool(
        name="DiagnosisAgent",
        func=create_diagnosis_agent(),
        description="Create a ranked differential diagnosis with recommended tests."
    )
    treatment_tool = Tool(
        name="TreatmentAgent",
        func=create_treatment_agent(),
        description="Recommend treatments, doses; check Pakistan availability."
    )

    tools = [history_tool, exam_tool, diagnosis_tool, treatment_tool]

    # Create ReAct agent — create_react_agent will build agent reasoning loop using the LLM + tools
    react_agent = create_react_agent(llm=llm, tools=tools)
    agent_executor = AgentExecutor(agent=react_agent, verbose=verbose)

    simple_log("Orchestrator initialized.")
    return agent_executor
