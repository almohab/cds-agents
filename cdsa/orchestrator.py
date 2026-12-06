"""A minimal, deterministic state-graph executor.

The multi-agent arms are defined as directed graphs of nodes over a shared state
dict, in the style of LangGraph. This executor has no dependencies, so the study
can be rerun without pinning a fast-moving library; `to_langgraph()` builds the
equivalent LangGraph `StateGraph` when that package is installed. Both run the
same node functions in the same order.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

END = "__end__"
State = dict[str, Any]
Node = Callable[[State], State]
Router = Callable[[State], str]


class Graph:
    def __init__(self, name: str):
        self.name = name
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, str] = {}
        self.routers: dict[str, tuple[Router, dict[str, str]]] = {}
        self.entry: Optional[str] = None

    def add_node(self, name: str, fn: Node) -> "Graph":
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "Graph":
        self.edges[src] = dst
        return self

    def add_conditional_edges(self, src: str, router: Router, mapping: dict[str, str]) -> "Graph":
        self.routers[src] = (router, mapping)
        return self

    def set_entry_point(self, name: str) -> "Graph":
        self.entry = name
        return self

    def run(self, state: State, max_steps: int = 50) -> State:
        cur, steps = self.entry, 0
        state.setdefault("_path", [])
        while cur and cur != END:
            if steps >= max_steps:
                raise RuntimeError(f"{self.name}: exceeded {max_steps} steps")
            state["_path"].append(cur)
            state = self.nodes[cur](state)
            if cur in self.routers:
                router, mapping = self.routers[cur]
                cur = mapping[router(state)]
            else:
                cur = self.edges.get(cur, END)
            steps += 1
        return state

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for s, d in self.edges.items():
            lines.append(f"  {s} --> {d if d != END else 'END'}")
        for s, (_, mapping) in self.routers.items():
            for lab, d in mapping.items():
                lines.append(f"  {s} -- {lab} --> {d if d != END else 'END'}")
        return "\n".join(lines)

    def to_langgraph(self):  # pragma: no cover - optional dependency
        from langgraph.graph import END as LG_END, StateGraph
        g = StateGraph(dict)
        for n, fn in self.nodes.items():
            g.add_node(n, fn)
        for s, d in self.edges.items():
            g.add_edge(s, LG_END if d == END else d)
        for s, (router, mapping) in self.routers.items():
            g.add_conditional_edges(s, router, {k: (LG_END if v == END else v) for k, v in mapping.items()})
        g.set_entry_point(self.entry)
        return g.compile()
