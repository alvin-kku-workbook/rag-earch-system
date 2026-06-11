from __future__ import annotations

from rag_project.config import load_settings


def expand_query(question: str) -> list[str]:
    settings = load_settings()
    if not settings["openai_api_key"]:
        fallback = {
            "감독": "director",
            "배우": "actor",
            "제작사": "studio",
            "장르": "genre",
            "영화": "movie",
        }
        expanded = [question]
        for korean, english in fallback.items():
            if korean in question:
                expanded.append(question + f" {english}")
        return expanded

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings["chat_model"], temperature=0)
    prompt = f"다음 영화 RAG 질문을 검색용 쿼리 3개로 확장해라. 한 줄에 하나씩만 써라.\n질문: {question}"
    return [line.strip("- ").strip() for line in llm.invoke(prompt).content.splitlines() if line.strip()][:3]

