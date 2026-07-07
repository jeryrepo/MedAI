"""
agents/history_agent.py
Extract structured history (chief complaint + fields) using Macleod's PDF RAG.
"""
from langchain.chains import RetrievalQA
# Replace ChatGroq with your actual Groq wrapper if different
from langchain_groq import ChatGroq
from retriever.retriever import build_retriever
import json

def create_history_agent():
    retriever = build_retriever("data/Macleod.pdf", k=6)
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)

    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")

    def history_tool(free_text: str):
        prompt = (
            "You are a clinical history-taking assistant using Macleod's Clinical Examination.\n"
            "Extract a structured JSON with keys: chief_complaint, onset, duration, severity, associated_symptoms,"
            " relieving_factors, aggravating_factors, past_medical_history, medications, allergies, social_history.\n"
            f"Input: {free_text}\n"
            "Return only valid JSON."
        )
        out = qa.run(prompt)
        # Try to return parsed JSON when possible
        try:
            return json.loads(out)
        except Exception:
            return out

    return history_tool
