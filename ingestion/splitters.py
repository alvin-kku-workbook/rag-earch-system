from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter

from rag_project.embeddings import get_embeddings


@dataclass
class SplitStats:
    name: str
    chunk_count: int
    avg_length: float
    min_length: int
    max_length: int


def recursive_split(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    # 영화 설명은 짧지만 웹 문서는 길기 때문에 500자로 문맥을 유지하고 80자 중복을 둔다.
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def token_split(docs: list[Document], chunk_size: int = 180, chunk_overlap: int = 30) -> list[Document]:
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def semantic_split(docs: list[Document]) -> list[Document]:
    from langchain_experimental.text_splitter import SemanticChunker

    splitter = SemanticChunker(get_embeddings())
    return splitter.split_documents(docs)


def describe_chunks(name: str, chunks: list[Document]) -> SplitStats:
    lengths = [len(doc.page_content) for doc in chunks]
    return SplitStats(
        name=name,
        chunk_count=len(chunks),
        avg_length=sum(lengths) / len(lengths) if lengths else 0,
        min_length=min(lengths) if lengths else 0,
        max_length=max(lengths) if lengths else 0,
    )


def compare_splitters(docs: list[Document]) -> list[SplitStats]:
    recursive = recursive_split(docs)
    token = token_split(docs)
    return [describe_chunks("recursive", recursive), describe_chunks("token", token)]
