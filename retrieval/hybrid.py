from __future__ import annotations

from langchain.retrievers import EnsembleRetriever


def hybrid_retriever(dense, sparse, dense_weight: float = 0.35, sparse_weight: float = 0.65):
    # 한국어 영화명/감독명 질의가 많아서 BM25 비중을 높이고, 의미 검색을 보조로 둔다.
    return EnsembleRetriever(retrievers=[dense, sparse], weights=[dense_weight, sparse_weight])


def format_docs(docs) -> list[dict[str, str]]:
    rows = []
    for rank, doc in enumerate(docs, start=1):
        rows.append(
            {
                "rank": str(rank),
                "title": str(doc.metadata.get("title", "")),
                "source": str(doc.metadata.get("source", "")),
                "preview": doc.page_content[:180].replace("\n", " "),
            }
        )
    return rows
