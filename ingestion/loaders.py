from __future__ import annotations

from pathlib import Path

import pandas as pd
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from rag_project.config import DATA_DIR


def load_movie_csv(path: Path = DATA_DIR / "movie_catalog.csv") -> list[Document]:
    df = pd.read_csv(path)
    docs: list[Document] = []
    for _, row in df.iterrows():
        base_metadata = {
            "source": str(path),
            "type": "csv",
            "movie_id": row["movie_id"],
            "title": row["title"],
            "english_title": row.get("english_title", ""),
            "date": str(row["year"]),
            "author": row["director"],
            "country_group": row.get("country_group", "unknown"),
            "wiki_url": row.get("wiki_url", ""),
        }
        english_title = row.get("english_title", "")
        title_label = f"{row['title']} ({english_title})" if english_title and english_title != row["title"] else row["title"]
        sections = [
            (
                "profile",
                f"{title_label} 기본 정보. 개봉 연도: {row['year']}. 감독: {row['director']}. "
                f"국가 구분: {row.get('country_group', 'unknown')}. 영어 제목은 보조 검색어로만 사용한다.",
            ),
            (
                "cast",
                f"{title_label} 출연 배우 관계. 주요 출연: {row['actors']}. "
                f"이 문서는 배우와 영화, 배우와 감독 사이의 관계 질문에 사용한다.",
            ),
            (
                "production",
                f"{title_label} 제작 및 배급 관계. 제작사 또는 배급사: {row['studio']}. "
                f"이 정보는 제작사별 영화 비교와 그래프 집계 질문에 사용한다.",
            ),
            (
                "keywords",
                f"{title_label} 검색 키워드: {row['keywords']}. "
                f"정확한 영화명, 감독명, 배우명 검색은 BM25와 Hybrid 검색에서 중요하다.",
            ),
            (
                "summary",
                f"{title_label} 줄거리와 주요 설명: {row['summary']} "
                f"이 문단은 의미 기반 Dense 검색과 답변 생성에 사용한다.",
            ),
        ]
        for section, text in sections:
            docs.append(Document(page_content=text, metadata={**base_metadata, "section": section}))
    return docs


def load_manual_notes(path: Path = DATA_DIR / "manual_notes.md") -> list[Document]:
    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata.update({"source": str(path), "type": "markdown", "date": "2026", "author": "student"})
    return docs


def load_web_pages(source_file: Path = DATA_DIR / "web_sources.txt") -> list[Document]:
    from langchain_community.document_loaders import WebBaseLoader

    urls = [line.strip() for line in source_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = WebBaseLoader(urls).load()
    for doc in docs:
        doc.metadata.setdefault("type", "web")
        doc.metadata.setdefault("date", "unknown")
        doc.metadata.setdefault("author", "wikipedia")
    return docs


def load_all_documents(include_web: bool = False) -> list[Document]:
    docs = load_movie_csv() + load_manual_notes()
    if include_web:
        docs.extend(load_web_pages())
    return docs


if __name__ == "__main__":
    documents = load_all_documents(include_web=False)
    print(f"loaded_documents={len(documents)}")
    print(documents[0].metadata)
