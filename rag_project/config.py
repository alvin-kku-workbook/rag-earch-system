from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
CHROMA_DIR = ARTIFACT_DIR / "chroma"
EVAL_DIR = ROOT_DIR / "evaluation"


def load_settings() -> dict[str, str | None]:
    load_dotenv(ROOT_DIR / ".env")
    return {
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "chat_model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        "judge_model": os.getenv("OPENAI_JUDGE_MODEL", "gpt-4o"),
        "embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    }


def ensure_dirs() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
