from __future__ import annotations

from evaluation.compare_retrievers import compare as compare_retrievers
from evaluation.compare_splitters import run as compare_splitters
from evaluation.compare_systems import run as compare_systems
from graph.build_graph import build_networkx_graph, save_graphml
from graph.visualize import render_graph_html
from ingestion.loaders import load_all_documents
from ingestion.splitters import recursive_split


def main() -> None:
    docs = load_all_documents(include_web=False)
    chunks = recursive_split(docs)
    print(f"documents={len(docs)} chunks={len(chunks)}")
    print(compare_splitters())
    print(compare_retrievers())
    print(compare_systems())
    graph = build_networkx_graph()
    print(f"graph_nodes={graph.number_of_nodes()} graph_edges={graph.number_of_edges()}")
    print(save_graphml(graph))
    print(render_graph_html())


if __name__ == "__main__":
    main()

