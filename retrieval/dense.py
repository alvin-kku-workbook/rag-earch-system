from __future__ import annotations

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_project.config import CHROMA_DIR, ensure_dirs
from rag_project.embeddings import get_embeddings


def build_vector_store(chunks: list[Document], collection_name: str = "movie_rag") -> Chroma:
    ensure_dirs()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        client_settings=Settings(anonymized_telemetry=False),
    )
    existing = vectorstore.get()
    if not existing.get("ids"):
        ids = [f"{doc.metadata.get('movie_id', 'doc')}-{i}" for i, doc in enumerate(chunks)]
        vectorstore.add_documents(chunks, ids=ids)
    return vectorstore


def dense_retriever(vectorstore: Chroma, k: int = 5):
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})


def mmr_retriever(vectorstore: Chroma, k: int = 5, lambda_mult: float = 0.5):
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(12, k * 4), "lambda_mult": lambda_mult},
    )
