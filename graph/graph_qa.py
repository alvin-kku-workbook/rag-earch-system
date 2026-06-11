from __future__ import annotations

import networkx as nx

from graph.build_graph import build_networkx_graph
def answer_networkx(question: str, graph: nx.MultiDiGraph | None = None) -> dict[str, str]:
    graph = graph or build_networkx_graph()
    q = question.lower()
    matches = []
    for node, data in graph.nodes(data=True):
        if str(node).lower() in q:
            for src, dst, edge in graph.out_edges(node, data=True):
                matches.append(f"{src} -[{edge['type']}]-> {dst}")
            for src, dst, edge in graph.in_edges(node, data=True):
                matches.append(f"{src} -[{edge['type']}]-> {dst}")
    if not matches:
        label_counts: dict[str, int] = {}
        for _, data in graph.nodes(data=True):
            label = data.get("label", "Unknown")
            label_counts[label] = label_counts.get(label, 0) + 1
        answer = "질문에 직접 매칭되는 엔티티를 찾지 못했습니다. 그래프 통계: " + str(label_counts)
    else:
        answer = " / ".join(matches[:12])
    return {"question": question, "cypher": "NetworkX fallback traversal", "answer": answer}


def answer_with_graph(question: str) -> dict[str, str]:
    return answer_networkx(question)
