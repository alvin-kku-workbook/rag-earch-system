from __future__ import annotations

import csv
from pathlib import Path

from ingestion.loaders import load_all_documents
from ingestion.splitters import compare_splitters, recursive_split, token_split
from rag_project.config import ARTIFACT_DIR


def run() -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    docs = load_all_documents(include_web=False)
    stats = compare_splitters(docs)
    path = ARTIFACT_DIR / "splitter_comparison.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "chunk_count", "avg_length", "min_length", "max_length"])
        writer.writeheader()
        for row in stats:
            writer.writerow(row.__dict__)

    examples = ARTIFACT_DIR / "splitter_examples.txt"
    recursive = recursive_split(docs)[:3]
    token = token_split(docs)[:3]
    examples.write_text(
        "[Recursive 예시]\n"
        + "\n---\n".join(doc.page_content for doc in recursive)
        + "\n\n[Token 예시]\n"
        + "\n---\n".join(doc.page_content for doc in token),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    print(run())

