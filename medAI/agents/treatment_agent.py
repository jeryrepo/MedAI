"""
agents/treatment_agent.py
Suggest initial treatment options and check Pakistan availability using DoctorOnDuty, Katzung, and CommonDrugs.
"""
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from retriever.retriever import build_retriever
import json

def create_treatment_agent():
    # Use multiple retrievers (we'll call each to gather complementary info)
    r_katz = build_retriever("data/Katzung.pdf", k=4)
    r_doctor = build_retriever("data/DoctorOnDuty.pdf", k=4)
    r_common = build_retriever("data/CommonDrugsPK.pdf", k=4)

    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)

    qa_k = RetrievalQA.from_chain_type(llm=llm, retriever=r_katz, chain_type="stuff")
    qa_d = RetrievalQA.from_chain_type(llm=llm, retriever=r_doctor, chain_type="stuff")
    qa_c = RetrievalQA.from_chain_type(llm=llm, retriever=r_common, chain_type="stuff")

    def treatment_tool(context: dict):
        """
        context expected: {'diagnosis': {...}, 'history': {...}}
        Returns JSON: {'recommended_treatments':[{'drug_generic', 'dose', 'route','duration','precautions','availability_notes','evidence_source'}]}
        """
        prompt = (
            "You are a clinical pharmacology consultant. Based on the diagnosis and patient context, propose 1-2 first-line treatment options.\n"
            "For each drug include: generic name, typical adult dose, route, duration, common adverse effects, contraindications, and what to check before prescribing.\n"
            "Also verify availability in Pakistan using the common drugs reference.\n"
            f"Context: {context}\n"
            "Use the retrieved guideline passages. Return valid JSON only."
        )
        out_k = qa_k.run(prompt)
        out_d = qa_d.run(prompt)
        out_c = qa_c.run(prompt)

        synth_prompt = (
            "Synthesize the following outputs into a single JSON with key 'recommended_treatments' (array of objects). "
            "Each object should have: drug_generic, dose, route, duration, precautions, availability_notes, evidence_source.\n"
            "--- Katzung output:\n" + out_k + "\n--- DoctorOnDuty output:\n" + out_d + "\n--- CommonDrugs output:\n" + out_c + "\n"
        )
        synth = llm(synth_prompt)
        try:
            return json.loads(synth)
        except Exception:
            return synth

    return treatment_tool
