"""
agents/exam_agent.py
Generates 11-12 follow-up questions and 6-8 examination points based on a chief complaint.
Uses Macleod + Davidson RAG context for accuracy.
"""
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from retriever.retriever import build_retriever
import json

def create_exam_agent():
    retriever_m = build_retriever("data/Macleod.pdf", k=5)
    retriever_d = build_retriever("data/Davidson.pdf", k=5)
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)

    qa_m = RetrievalQA.from_chain_type(llm=llm, retriever=retriever_m, chain_type="stuff")
    qa_d = RetrievalQA.from_chain_type(llm=llm, retriever=retriever_d, chain_type="stuff")

    def exam_tool(chief_complaint: str):
        """
        Returns dict:
        {
          "chief_complaint": "...",
          "follow_up_questions": [...], # 11-12
          "examination_points": [...]   # 6-8
        }
        """
        instr = (
            "You are a senior clinician. For the chief complaint below, generate:\n"
            "1) A list of 11-12 focused follow-up questions (include red flags first)\n"
            "2) A list of 6-8 targeted physical examination points (what to inspect/palpate/percuss/auscultate)\n"
            "Return valid JSON as described.\n"
            f"Chief complaint: {chief_complaint}\n"
            "Use the retrieved guideline information to avoid hallucination."
        )
        out1 = qa_m.run(instr)
        out2 = qa_d.run(instr)

        # Synthesize with the LLM (single-call) to a final JSON
        synth_prompt = (
            "Synthesize the two outputs below into a single JSON with keys: chief_complaint, follow_up_questions (11-12), examination_points (6-8).\n"
            "Prefer conservative (safety-first) questions when in doubt.\n"
            "--- Output A:\n" + out1 + "\n--- Output B:\n" + out2 + "\n"
        )
        synth = llm(synth_prompt)
        try:
            return json.loads(synth)
        except Exception:
            # If LLM returned text, try to extract JSON-like substring
            return synth

    return exam_tool
