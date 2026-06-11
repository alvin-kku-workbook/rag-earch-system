from __future__ import annotations

import csv
import sys
from pathlib import Path

from chains.rag_chains import answer_with_retriever
from ingestion.loaders import load_all_documents
from ingestion.splitters import recursive_split
from rag_project.config import ARTIFACT_DIR
from retrieval.dense import build_vector_store, dense_retriever, mmr_retriever
from retrieval.hybrid import format_docs, hybrid_retriever
from retrieval.sparse import sparse_retriever

QUESTIONS = [
    "Parasite의 감독과 주요 설명은?",
    "Oldboy와 The Handmaiden을 연결하는 감독은?",
    "Christopher Nolan이 감독하고 Leonardo DiCaprio가 출연한 영화는?",
    "기억을 잃은 사람이 단서를 남기는 영화는?",
    "Thanos가 등장하는 Marvel Studios 영화는?",
    "Tom Hanks가 연결하는 영화는?",
    "Warner Bros와 Gotham이 함께 관련된 영화는?",
]


def compare() -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    vectorstore = build_vector_store(chunks)
    dense = dense_retriever(vectorstore)
    sparse = sparse_retriever(chunks)
    hybrid = hybrid_retriever(dense, sparse)
    mmr = mmr_retriever(vectorstore, lambda_mult=0.35)

    path = ARTIFACT_DIR / "retriever_comparison.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "retriever", "rank", "title", "source", "preview"])
        writer.writeheader()
        for question in QUESTIONS:
            for name, retriever in [("dense", dense), ("sparse", sparse), ("hybrid", hybrid), ("mmr", mmr)]:
                rows = format_docs(retriever.invoke(question))
                for row in rows:
                    writer.writerow({"question": question, "retriever": name, **row})
    return path


def demo_answers() -> None:
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    vectorstore = build_vector_store(chunks)
    dense = dense_retriever(vectorstore)
    sparse = sparse_retriever(chunks)
    hybrid = hybrid_retriever(dense, sparse)
    for name, retriever in [("dense", dense), ("sparse", sparse), ("hybrid", hybrid)]:
        result = answer_with_retriever(QUESTIONS[0], retriever)
        print(f"\n[{name}] {result['answer'][:300]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(compare())
    demo_answers()
