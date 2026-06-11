from __future__ import annotations

from rag_project.config import load_settings


def get_chat_model():
    settings = load_settings()
    api_key = (settings["openai_api_key"] or "").strip().strip('"').strip("'")
    valid_openai_key = api_key.startswith("sk-") and all(ord(char) < 128 for char in api_key)
    if not valid_openai_key:
        raise ValueError(
            "OPENAI_API_KEY가 없거나 형식이 올바르지 않습니다. "
            ".env에 sk-로 시작하는 ASCII OpenAI API 키를 한 줄로 입력하세요."
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings["chat_model"], temperature=0, api_key=api_key)


def answer_with_retriever(question: str, retriever, k: int = 5) -> dict:
    docs = retriever.invoke(question)[:k]
    llm = get_chat_model()
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = (
        "너는 영화 데이터 기반 RAG 답변기다. 주어진 컨텍스트에 없는 내용은 모른다고 말해라.\n\n"
        f"질문: {question}\n\n컨텍스트:\n{context}\n\n한국어로 간결하게 답변:"
    )
    answer = llm.invoke(prompt).content
    return {"question": question, "answer": answer, "contexts": [doc.page_content for doc in docs], "docs": docs}
