"""Top incidence graphs, odd thetas, and incidence cycles.

For a subposet ``H ⊆ P(K)`` of top dimension ``d``, the top incidence graph
``Γ_d(H)`` is the bipartite graph between the ``d``-cells of ``H`` and the
``(d-1)``-cells of ``H``, with an edge for each incidence. An **odd theta** is
a ``d``-cell ``a``, a ``(d-1)``-cell ``b`` and three ``a``–``b`` paths with
pairwise disjoint interiors (in a bipartite graph, paths between the two
sides have odd length). The Morse ensemble cycle correction holds at every
incidence exactly when ``Γ_d(H)`` has no odd theta (formalized in Lean as
``DiscreteMorse.cycleCorrection_iff``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .complex import SimplicialComplex
from .fields import Poset


def incidence_graph(H: Poset | SimplicialComplex, d: int | None = None) -> dict[int, list[int]]:
    """Adjacency lists of ``Γ_d(H)`` (default ``d`` = top dimension of ``H``)."""
    H = Poset.of(H)
    if d is None:
        d = H.top_dimension
    adj: dict[int, list[int]] = {c: [] for c in H.cells if H.dim(c) in (d, d - 1)}
    for s in H.cells_of_dim(d):
        for f, _ in H.faces(s):
            adj[s].append(f)
            adj[f].append(s)
    return adj


def vertex_disjoint_paths(adj: dict[int, list[int]], a: int, b: int, limit: int = 3) -> list[list[int]]:
    """Up to ``limit`` ``a``–``b`` paths with pairwise disjoint interiors
    (Menger), found by unit-capacity augmenting paths on the vertex-split graph."""
    # vertex x != a, b becomes x_in -> x_out (capacity 1); edges go x_out -> y_in.
    # edge list: [head, capacity, reverse index]; graph: node -> list of edge ids
    heads: list = []
    caps: list[int] = []
    graph: dict = {}

    def add(u, v) -> None:
        graph.setdefault(u, []).append(len(heads))
        heads.append(v)
        caps.append(1)
        graph.setdefault(v, []).append(len(heads))
        heads.append(u)
        caps.append(0)

    def vin(x):
        return x if x in (a, b) else (x, "in")

    def vout(x):
        return x if x in (a, b) else (x, "out")

    for x, nbrs in adj.items():
        if x not in (a, b):
            add(vin(x), vout(x))
        if x == b:
            continue
        for y in nbrs:
            if y != a:
                add(vout(x), vin(y))
    flow = 0
    while flow < limit:
        prev: dict = {a: None}
        q = deque([a])
        while q and b not in prev:
            u = q.popleft()
            for e in graph.get(u, []):
                if caps[e] > 0 and heads[e] not in prev:
                    prev[heads[e]] = e
                    q.append(heads[e])
        if b not in prev:
            break
        v = b
        while prev[v] is not None:
            e = prev[v]
            caps[e] -= 1
            caps[e ^ 1] += 1
            v = heads[e ^ 1]
        flow += 1
    # decompose: forward edges (even ids) carrying flow have caps == 0
    carried = {e for e in range(0, len(heads), 2) if caps[e] == 0}
    paths = []
    for _ in range(flow):
        path, u = [a], a
        while u != b:
            e = next(e for e in graph[u] if e % 2 == 0 and e in carried)
            carried.discard(e)
            u = heads[e]
            if isinstance(u, tuple):  # x_in -> x_out
                e2 = next(e for e in graph[u] if e % 2 == 0 and e in carried)
                carried.discard(e2)
                u = heads[e2]
                path.append(u[0])
            else:
                path.append(u)
        paths.append(path)
    return paths


@dataclass(frozen=True)
class OddTheta:
    top: int  # the d-cell a
    facet: int  # the (d-1)-cell b
    arms: tuple[tuple[int, ...], ...]  # three paths from a to b

    def describe(self, K: SimplicialComplex) -> str:
        arms = ["-".join(K.name(x) for x in arm) for arm in self.arms]
        return f"odd theta between {K.name(self.top)} and {K.name(self.facet)}: " + "; ".join(arms)


def find_odd_theta(H: Poset | SimplicialComplex, d: int | None = None) -> OddTheta | None:
    """An odd theta in ``Γ_d(H)``, or ``None``.

    Uses Menger's theorem: an odd theta exists iff some ``d``-cell and some
    ``(d-1)``-cell are joined by three internally disjoint paths. Only cells
    of degree at least three can be the endpoints.
    """
    H = Poset.of(H)
    if d is None:
        d = H.top_dimension
    if d < 1:
        return None
    adj = incidence_graph(H, d)
    tops = [s for s in H.cells_of_dim(d) if len(adj[s]) >= 3]
    facets = [f for f in H.cells_of_dim(d - 1) if len(adj.get(f, ())) >= 3]
    # restrict to the 2-connected pieces: endpoints must share a block; cheap filter
    for a in tops:
        for b in facets:
            paths = vertex_disjoint_paths(adj, a, b, 3)
            if len(paths) == 3:
                return OddTheta(a, b, tuple(tuple(p) for p in paths))
    return None


def has_odd_theta(H: Poset | SimplicialComplex, d: int | None = None) -> bool:
    return find_odd_theta(H, d) is not None


def cycles_through(H: Poset, sigma: int, d: int | None = None) -> list[tuple[int, ...]]:
    """All simple cycles of ``Γ_d(H)`` through the cell ``sigma``, each once,
    as vertex sequences starting at ``sigma``."""
    if d is None:
        d = H.dim(sigma)
    adj = incidence_graph(H, d)
    out = []
    path = [sigma]
    on_path = {sigma}

    def rec(x: int):
        for y in adj[x]:
            if y == sigma and len(path) >= 4:
                if path[1] < path[-1]:  # each cycle in one direction only
                    out.append(tuple(path))
            elif y not in on_path:
                path.append(y)
                on_path.add(y)
                rec(y)
                path.pop()
                on_path.discard(y)

    rec(sigma)
    return out
