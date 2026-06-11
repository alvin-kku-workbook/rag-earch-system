from __future__ import annotations

from pathlib import Path

from pyvis.network import Network

from graph.build_graph import build_networkx_graph
from rag_project.config import ARTIFACT_DIR


def render_graph_html(path: Path = ARTIFACT_DIR / "movie_graph.html") -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    graph = build_networkx_graph()
    net = Network(height="720px", width="100%", directed=True, notebook=False)
    for node, data in graph.nodes(data=True):
        net.add_node(str(node), label=str(node), title=str(data), group=data.get("label", "Unknown"))
    for src, dst, data in graph.edges(data=True):
        net.add_edge(str(src), str(dst), label=data["type"])
    net.write_html(str(path), open_browser=False)
    return path


if __name__ == "__main__":
    print(render_graph_html())

