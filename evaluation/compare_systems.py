from __future__ import annotations

import csv
from pathlib import Path

from chains.rag_chains import answer_with_retriever
from graph.graph_qa import answer_with_graph
from ingestion.loaders import load_all_documents
from ingestion.splitters import recursive_split
from rag_project.config import ARTIFACT_DIR
from retrieval.dense import build_vector_store, dense_retriever
from retrieval.hybrid import hybrid_retriever
from retrieval.sparse import sparse_retriever

QUESTIONS = [
    "Parasite의 감독은 누구인가?",
    "Oldboy와 The Handmaiden을 연결하는 감독은?",
    "Interstellar의 주요 소재는 무엇인가?",
    "Memento는 어떤 기억 문제를 다루는가?",
    "Christopher Nolan이 감독하고 Leonardo DiCaprio가 출연한 영화는?",
    "Leonardo DiCaprio가 출연했지만 Christopher Nolan이 감독하지 않은 영화는?",
    "Tom Hanks가 연결하는 영화는?",
    "Andrew Stanton이 감독한 Pixar 영화는?",
    "Warner Bros 영화 중 Gotham과 관련된 작품은?",
    "Robert Downey Jr.와 Chris Evans가 함께 출연한 영화는?",
]


def run() -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    vectorstore = build_vector_store(chunks)
    dense = dense_retriever(vectorstore)
    sparse = sparse_retriever(chunks)
    hybrid = hybrid_retriever(dense, sparse)

    path = ARTIFACT_DIR / "vector_hybrid_graph_comparison.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "vector_answer", "hybrid_answer", "graph_answer", "graph_cypher"])
        writer.writeheader()
        for question in QUESTIONS:
            vector_result = answer_with_retriever(question, dense)
            hybrid_result = answer_with_retriever(question, hybrid)
            graph_result = answer_with_graph(question)
            writer.writerow(
                {
                    "question": question,
                    "vector_answer": vector_result["answer"],
                    "hybrid_answer": hybrid_result["answer"],
                    "graph_answer": graph_result["answer"],
                    "graph_cypher": graph_result["cypher"],
                }
            )
    return path


if __name__ == "__main__":
    print(run())
