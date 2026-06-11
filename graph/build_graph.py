from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
from langchain_core.documents import Document

from rag_project.config import ARTIFACT_DIR, DATA_DIR, load_settings


def build_networkx_graph(csv_path: Path = DATA_DIR / "movie_catalog.csv") -> nx.MultiDiGraph:
    df = pd.read_csv(csv_path)
    graph = nx.MultiDiGraph()
    for _, row in df.iterrows():
        movie = row["title"]
        graph.add_node(movie, label="Movie", year=str(row["year"]), summary=row["summary"])
        for director in str(row["director"]).split(";"):
            director = director.strip()
            graph.add_node(director, label="Director")
            graph.add_edge(director, movie, type="DIRECTED")
        for actor in str(row["actors"]).split(";"):
            actor = actor.strip()
            graph.add_node(actor, label="Actor")
            graph.add_edge(actor, movie, type="ACTED_IN")
        for genre in str(row["genres"]).split(";"):
            genre = genre.strip()
            graph.add_node(genre, label="Genre")
            graph.add_edge(movie, genre, type="BELONGS_TO_GENRE")
        studio = row["studio"]
        graph.add_node(studio, label="Studio")
        graph.add_edge(studio, movie, type="PRODUCED")
    return graph


def extract_with_llm_graph_transformer(docs: list[Document]):
    settings = load_settings()
    if not settings["openai_api_key"]:
        raise RuntimeError("LLMGraphTransformer는 OPENAI_API_KEY가 있을 때 실행할 수 있습니다.")
    from langchain_experimental.graph_transformers import LLMGraphTransformer
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=settings["judge_model"], temperature=0)
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=["Movie", "Person", "Director", "Actor", "Genre", "Studio"],
        allowed_relationships=["DIRECTED", "ACTED_IN", "BELONGS_TO_GENRE", "PRODUCED", "RELATED_TO"],
    )
    return transformer.convert_to_graph_documents(docs)


def save_graphml(graph: nx.MultiDiGraph, path: Path = ARTIFACT_DIR / "movie_graph.graphml") -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    nx.write_graphml(graph, path)
    return path


if __name__ == "__main__":
    g = build_networkx_graph()
    path = save_graphml(g)
    rel_types = sorted({data["type"] for _, _, data in g.edges(data=True)})
    print(f"nodes={g.number_of_nodes()} edges={g.number_of_edges()} relations={rel_types}")
    print(path)
