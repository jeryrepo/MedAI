"""
retriever/retriever.py
Load PDFs, chunk, embed, build FAISS retriever.
"""
import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

def build_retriever(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200, k: int = 6):
    """
    Build a FAISS retriever for a PDF. Returns retriever object.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    # Lightweight embedding — swap for your preferred embeddings provider
    embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embed_model)
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever
