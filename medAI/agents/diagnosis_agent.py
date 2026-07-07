"""
agents/diagnosis_agent.py
Produce top differential diagnoses using Davidson's RAG + LLM reasoning.
"""
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from retriever.retriever import build_retriever
import json

def create_diagnosis_agent():
    retriever = build_retriever("data/Davidson.pdf", k=6)
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")

    def diagnosis_tool(context: dict):
        """
        context expected:
        {
          "history": {...} or str,
          "followup_answers": "..."
        }
        Returns JSON: {'diagnoses':[{'name':..., 'probability':..., 'supporting_features':[], 'recommended_tests':[]}, ...]}
        """
        prompt = (
            "You are a diagnostic assistant using Davidson's Principles of Medicine.\n"
            "Given the patient's history and follow-up answers below, list 3-5 differential diagnoses with estimated probabilities,"
            " supporting features, and 1-2 recommended tests for each.\n"
            f"Context:\n{context}\n"
            "Return valid JSON only."
        )
        out = qa.run(prompt)
        try:
            return json.loads(out)
        except Exception:
            return out

    return diagnosis_tool
