from __future__ import annotations

import re

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+|[가-힣]+", text.lower())


def sparse_retriever(chunks: list[Document], k: int = 5) -> BM25Retriever:
    retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    retriever.k = k
    return retriever
