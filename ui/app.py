from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chains.rag_chains import answer_with_retriever
from graph.graph_qa import answer_with_graph
from ingestion.loaders import load_all_documents
from ingestion.splitters import recursive_split
from retrieval.dense import build_vector_store, dense_retriever
from retrieval.hybrid import hybrid_retriever
from retrieval.sparse import sparse_retriever


@st.cache_resource
def load_systems():
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    vectorstore = build_vector_store(chunks)
    dense = dense_retriever(vectorstore)
    sparse = sparse_retriever(chunks)
    hybrid = hybrid_retriever(dense, sparse)
    return dense, hybrid


st.set_page_config(page_title="영화 Graph RAG 비교", layout="wide")
st.title("영화 관계 기반 RAG 비교")

question = st.text_input("질문", "Christopher Nolan이 감독하고 Leonardo DiCaprio가 출연한 영화는?")
if st.button("검색"):
    dense, hybrid = load_systems()
    vector_result = answer_with_retriever(question, dense)
    hybrid_result = answer_with_retriever(question, hybrid)
    graph_result = answer_with_graph(question)

    col1, col2, col3 = st.columns(3)
    col1.subheader("Vector RAG")
    col1.write(vector_result["answer"])
    col2.subheader("Hybrid RAG")
    col2.write(hybrid_result["answer"])
    col3.subheader("Graph RAG")
    col3.write(graph_result["answer"])
    col3.caption(str(graph_result["cypher"]))
