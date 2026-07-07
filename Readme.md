# MedAI — Multi-Agent Medical Assistant

A modular multi-agent medical assistant that replicates structured clinical reasoning through dedicated agents for history extraction, symptom evaluation, differential diagnosis, and treatment recommendation. It combines LLMs with RAG retrieval over standard medical references to generate step-by-step assessments — highlighting red-flag symptoms and providing actionable follow-up guidance, while aiming to stay interpretable and consistent.

Built for the **IGNITE Hackathon**, led by [Hassan Hashmi](https://github.com/jeryrepo).

> ⚠️ **This is a hackathon prototype, not a medical device.** It does not provide real medical advice and must not be used for actual patient care or clinical decision-making. See [Disclaimer](#disclaimer).

## Status

🚧 **Active development / CLI prototype.** Core agent logic is implemented; a few pieces (noted below) are still in progress. Containerized deployment to Google Cloud Run is planned next, following a similar Docker/Cloud Run pattern to my other project, [Micro-Pockets](https://github.com/jeryrepo).

## How it works

MedAI uses a **ReAct orchestrator** (LangChain `create_react_agent` + `AgentExecutor`) that routes a clinical query to four specialized sub-agents, each backed by retrieval-augmented generation (RAG) over a different medical reference text:

```
Doctor's input (chief complaint)
        │
        ▼
 Orchestrator Agent (ReAct, Groq Llama 3.1 70B)
        │
        ├── History Agent      →  Macleod's Clinical Examination
        ├── Exam Agent         →  Macleod's + Davidson's
        ├── Diagnosis Agent    →  Davidson's Principles of Medicine
        └── Treatment Agent    →  Katzung's Pharmacology + Doctor on Duty
                                   Treatment Guide + Pakistan Drug Reference
        │
        ▼
  Structured JSON output, logged per session ("patient tab")
```

| Agent | Role | Reference source(s) |
|---|---|---|
| **History Agent** | Extracts structured history (onset, duration, symptoms, PMH, medications, allergies, social history) from free text | Macleod's Clinical Examination |
| **Exam Agent** | Generates 11–12 follow-up questions (red flags first) and 6–8 targeted examination points | Macleod's + Davidson's |
| **Diagnosis Agent** | Produces 3–5 ranked differential diagnoses with supporting features and recommended tests | Davidson's Principles of Medicine |
| **Treatment Agent** | Suggests first-line treatment options with dosing, and cross-checks drug availability in Pakistan | Katzung's Pharmacology, Doctor on Duty Treatment Guide, Pakistan Commonly Prescribed Drugs reference |

Each agent builds its own FAISS retriever (`retriever.py`) over its reference PDF using HuggingFace sentence-transformer embeddings (`all-MiniLM-L6-v2`), then queries it with a Groq-hosted LLM.

## Tech stack

- **Orchestration:** LangChain (ReAct agent + `AgentExecutor`)
- **LLM:** Groq (`llama-3.1-70b-versatile`) via `langchain-groq`
- **RAG / retrieval:** FAISS (local vector store), HuggingFace embeddings
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **PDF parsing:** PyPDF2 / LangChain's `PyPDFLoader`

## Project structure

```
MedAI/
├── agents/
│   ├── orchestrator_agent.py   # Top-level ReAct router
│   ├── history_agent.py
│   ├── exam_agent.py
│   ├── diagnosis_agent.py
│   └── treatment_agent.py
├── retriever/
│   └── retriever.py            # Shared FAISS retriever builder
├── utils/
│   └── helper.py                # Logging, patient-tab saving, formatting
├── data/                        # Reference PDFs (not included — see below)
├── main.py                      # CLI entry point
├── requirements.txt
└── .env.example
```

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/jeryrepo/MedAI.git
cd MedAI
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy the example file and fill in your own keys:

```bash
cp .env.example .env
```

```
GROQ_API_KEY=your_groq_api_key_here
INFERENCE_API_KEY=your_huggingface_api_key_here
```

### 3. Add reference PDFs

MedAI relies on RAG over standard medical textbooks. These are **not included in this repo** (they're commercially published, copyrighted texts), so you'll need to supply your own copies and place them in a `data/` folder at the project root:

```
data/
├── Davidson.pdf
├── Macleod.pdf
├── Katzung.pdf
├── DoctorOnDuty.pdf
└── CommonDrugsPK.pdf
```

### 4. Run

```bash
python main.py
```

You'll be prompted to enter a chief complaint or patient summary; the orchestrator routes it through the relevant agents and prints the result, then logs a session record to `logs/`.

## Known limitations / in progress

- `utils/helper.py` is currently a stub — the logging/save functions `main.py` depends on (`pretty_print`, `save_patient_tab`, `simple_log`, `ensure_dir`) still need to be implemented.
- No API layer yet — this is CLI-only for now.
- No Docker support yet — containerization and Google Cloud Run deployment are planned.
- Retrieval indexes are rebuilt from the source PDFs on every run; there's no persisted/cached FAISS index yet.
- An alternate retriever using Pinecone instead of FAISS is being prototyped (`test.py`) but isn't wired into the agents yet.

## Roadmap

- [ ] Implement `utils/helper.py`
- [ ] Persist FAISS indexes to avoid re-embedding on every run
- [ ] Dockerize the application
- [ ] Deploy to Google Cloud Run
- [ ] Add a lightweight API layer (FastAPI)

## Disclaimer

MedAI is a personal/educational project exploring multi-agent LLM architectures and RAG in a clinical-reasoning context. It is **not a certified medical device**, has not been clinically validated, and its output should never be used to diagnose, treat, or make decisions about real patients. Always consult a qualified healthcare professional for medical advice.

## Team

Built by a team for the **IGNITE Hackathon**, led by:

**Hassan Hashmi** — [GitHub](https://github.com/jeryrepo) · [LinkedIn](https://linkedin.com/in/hassan-hashmi-6b9634257/)