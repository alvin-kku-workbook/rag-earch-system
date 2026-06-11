from __future__ import annotations

from langchain_core.embeddings import Embeddings

from rag_project.config import load_settings


def get_embeddings() -> Embeddings:
    settings = load_settings()
    api_key = (settings["openai_api_key"] or "").strip().strip('"').strip("'")
    valid_openai_key = api_key.startswith("sk-") and all(ord(char) < 128 for char in api_key)
    if not valid_openai_key:
        raise ValueError(
            "OPENAI_API_KEY가 없거나 형식이 올바르지 않습니다. "
            ".env에 sk-로 시작하는 ASCII OpenAI API 키를 한 줄로 입력하세요."
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings["embedding_model"], api_key=api_key)
