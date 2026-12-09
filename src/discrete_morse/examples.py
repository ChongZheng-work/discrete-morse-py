"""A small library of simplicial complexes."""

from __future__ import annotations

import random
from itertools import combinations

from .complex import SimplicialComplex


def simplex(n: int) -> SimplicialComplex:
    """The full ``n``-simplex on vertices ``0..n``."""
    return SimplicialComplex([list(range(n + 1))])


def sphere(n: int) -> SimplicialComplex:
    """The boundary of the ``(n+1)``-simplex, an ``n``-sphere."""
    return SimplicialComplex(combinations(range(n + 2), n + 1))


def edge() -> SimplicialComplex:
    return SimplicialComplex([[0, 1]])


def points(n: int) -> SimplicialComplex:
    return SimplicialComplex([[i] for i in range(n)])


def cycle_graph(n: int) -> SimplicialComplex:
    return SimplicialComplex([[i, (i + 1) % n] for i in range(n)])


def complete_graph(n: int) -> SimplicialComplex:
    return SimplicialComplex(combinations(range(n), 2))


def graph(edges, vertices=()) -> SimplicialComplex:
    return SimplicialComplex([list(e) for e in edges] + [[v] for v in vertices])


def octahedron() -> SimplicialComplex:
    """The boundary of the octahedron (6 vertices, 8 triangles)."""
    return SimplicialComplex([[a, b, c] for a in (0, 1) for b in (2, 3) for c in (4, 5)])


def torus() -> SimplicialComplex:
    """Möbius' 7-vertex triangulation of the torus."""
    return SimplicialComplex(
        [[i, (i + 1) % 7, (i + 3) % 7] for i in range(7)] + [[i, (i + 2) % 7, (i + 3) % 7] for i in range(7)]
    )


def projective_plane() -> SimplicialComplex:
    """The 6-vertex real projective plane."""
    return SimplicialComplex(
        [
            [1, 2, 3],
            [1, 3, 4],
            [1, 4, 5],
            [1, 5, 6],
            [1, 6, 2],
            [2, 3, 5],
            [3, 4, 6],
            [4, 5, 2],
            [5, 6, 3],
            [6, 2, 4],
        ]
    )


def moebius_strip() -> SimplicialComplex:
    """A 5-vertex Möbius strip."""
    return SimplicialComplex([[i, (i + 1) % 5, (i + 2) % 5] for i in range(5)])


def x_theta() -> SimplicialComplex:
    """The complex ``X_Θ``: five triangles ``123, 134, 124, 235, 125``.

    Its top incidence graph contains an odd theta between the edge ``12`` and
    the triangle ``123``; it is the smallest example where the cycle-deletion
    recurrence fails, by 165 out of 104845 gradient fields.
    """
    return SimplicialComplex([[1, 2, 3], [1, 3, 4], [1, 2, 4], [2, 3, 5], [1, 2, 5]])


def dunce_hat(m: int = 3) -> SimplicialComplex:
    """A triangulation of the dunce hat (contractible, not collapsible).

    A disk whose boundary ``3m``-gon is glued along the word ``a a a^{-1}``,
    with ``a`` subdivided into ``m ≥ 3`` edges. The disk is an outer ring of
    triangles joining the boundary to an inner ``3m``-gon, coned off to a
    centre; this keeps the quotient simplicial. Every boundary edge then lies
    in three triangles, so the complex has no free face.
    """
    if m < 3:
        raise ValueError("m must be at least 3")
    N = 3 * m

    def boundary_label(k: int) -> str:
        side, s = divmod(k, m)
        t = s if side < 2 else (m - s) % m  # the third side is read backwards
        return f"a{t % m}"

    facets = []
    for k in range(N):
        b0, b1 = boundary_label(k), boundary_label((k + 1) % N)
        c0, c1 = f"c{k}", f"c{(k + 1) % N}"
        facets += [[b0, b1, c0], [b1, c1, c0], [c0, c1, "o"]]
    return SimplicialComplex(facets)


def fan(k: int = 3) -> SimplicialComplex:
    """``k`` triangles around vertex 0 forming a disk (``k ≥ 3``: closed fan)."""
    return SimplicialComplex([[0, i, i % k + 1] for i in range(1, k + 1)])


def random_complex(n_vertices: int, n_facets: int, dim: int, seed: int | None = None) -> SimplicialComplex:
    """A random complex: ``n_facets`` random ``dim``-simplices on ``n_vertices`` vertices."""
    rng = random.Random(seed)
    facets = [rng.sample(range(n_vertices), dim + 1) for _ in range(n_facets)]
    return SimplicialComplex(facets)


def independence_complex(edges, vertices) -> SimplicialComplex:
    """The independence complex of a graph (independent sets as simplices)."""
    vs = list(vertices)
    adj = {v: set() for v in vs}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    facets: list = []

    def extend(current: list, candidates: list) -> None:
        maximal = True
        for i, v in enumerate(candidates):
            if all(v not in adj[u] for u in current):
                maximal = False
                extend(current + [v], candidates[i + 1 :])
        if maximal and not any(all(w not in adj[u] for u in current) for w in vs if w not in current):
            facets.append(current)

    extend([], vs)
    return SimplicialComplex(facets)


def klein_bottle(n: int = 3) -> SimplicialComplex:
    """The Klein bottle from an ``n × n`` grid (``n ≥ 3``) with sides identified
    by ``(i, 0) ~ (i, n)`` and ``(0, j) ~ (n, n - j)``."""
    if n < 3:
        raise ValueError("n must be at least 3")

    def v(i: int, j: int) -> tuple[int, int]:
        if i == n:
            i, j = 0, (n - j) % n
        return (i % n, j % n)

    facets = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)
            facets += [[a, b, d], [a, d, c]]
    return SimplicialComplex(facets)
