from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset

from chains.rag_chains import answer_with_retriever
from ingestion.loaders import load_all_documents
from ingestion.splitters import recursive_split
from rag_project.config import ARTIFACT_DIR, EVAL_DIR, load_settings
from retrieval.dense import build_vector_store, dense_retriever
from retrieval.hybrid import hybrid_retriever
from retrieval.sparse import sparse_retriever


def configure_gpu(prefer_gpu: bool = True) -> str:
    if not prefer_gpu:
        return "cpu"

    try:
        import torch
    except ImportError:
        return "api"

    if torch.cuda.is_available():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return "cuda"

    return "api"


def load_testset(limit: int | None = None) -> list[dict[str, str]]:
    path = EVAL_DIR / "testset.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit else rows


def build_eval_rows(retriever, config_name: str, limit: int | None = None) -> list[dict]:
    rows = []
    for item in load_testset(limit):
        result = answer_with_retriever(item["question"], retriever)
        rows.append(
            {
                "config": config_name,
                "question": item["question"],
                "answer": result["answer"],
                "contexts": result["contexts"],
                "ground_truth": item["ground_truth"],
            }
        )
    return rows


def run_ragas(limit: int | None = 5, prefer_gpu: bool = True) -> Path:
    configure_gpu(prefer_gpu=prefer_gpu)
    settings = load_settings()
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    vectorstore = build_vector_store(chunks)
    dense = dense_retriever(vectorstore)
    sparse = sparse_retriever(chunks)
    hybrid = hybrid_retriever(dense, sparse)

    rows = build_eval_rows(dense, "dense", limit) + build_eval_rows(hybrid, "hybrid", limit)
    raw_path = ARTIFACT_DIR / "ragas_inputs.csv"
    pd.DataFrame([{**row, "contexts": "\n\n".join(row["contexts"])} for row in rows]).to_csv(raw_path, index=False, encoding="utf-8-sig")

    if not settings["openai_api_key"]:
        print("OPENAI_API_KEY가 없어 Ragas LLM 평가는 건너뛰고 입력 파일만 저장했습니다.")
        return raw_path

    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    dataset = Dataset.from_list([{k: v for k, v in row.items() if k != "config"} for row in rows])
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
    result_df = result.to_pandas()
    result_df["config"] = [row["config"] for row in rows]
    out_path = ARTIFACT_DIR / "ragas_scores.csv"
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ragas 4대 지표 평가 실행")
    parser.add_argument("--limit", type=int, default=5, help="평가 질문 수. 전체 실행은 0 입력")
    parser.add_argument("--cpu", action="store_true", help="GPU 감지 없이 실행")
    args = parser.parse_args()
    limit = None if args.limit == 0 else args.limit
    print(run_ragas(limit=limit, prefer_gpu=not args.cpu))
