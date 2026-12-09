"""The Morse ensemble polynomial and its recurrences.

For a subposet ``H`` of the face poset of a ``d``-dimensional complex ``K``,

    ME_H(z_0, ..., z_d) = Σ_V  Π_i z_i^{c_i(V)},

summed over all gradient fields ``V`` on ``H``, where ``c_i(V)`` is the number
of critical ``i``-cells. Three ways to compute it are provided:

* :func:`enumerate_ensemble` — exhaustive search with incremental acyclicity
  checks (any ``H``);
* the **grounded Laplacian formula** for posets of dimension ≤ 1 — for a graph
  ``G`` this is ``ME_G = z_1^{m-n} det(z_0 z_1 I + L_G)`` (arXiv:2605.24689),
  and edges with a deleted endpoint are attached to a ground vertex;
* :func:`recursive_ensemble` — the **cycle-deletion recurrence**
  ``ME_H = z_d ME_{H∖σ} + Σ_τ ME_{H∖{σ,τ}} − 2 Σ_{C∋σ} ME_{H∖V(C)}``, valid
  when the top incidence graph has no odd theta (Theorem 2.4 of the Morse
  ensemble recurrences paper; formalized in Lean), with memoization and
  factorization over connected components; it falls back to enumeration on
  components that contain an odd theta.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from .complex import SimplicialComplex
from .fields import Poset, closes_cycle
from .poly import Poly, univariate_det
from .theta import cycles_through, has_odd_theta

Counts = dict[tuple[int, ...], int]


def _nvars(H: Poset) -> int:
    return H.K.dimension + 1


def _z(H: Poset, i: int) -> Poly:
    return Poly.var(i, _nvars(H))


def _one(H: Poset) -> Poly:
    return Poly.const(1, _nvars(H))


# ---------------------------------------------------------------------------
# exhaustive enumeration


def _enumerate(H: Poset, accept: Callable[[dict, dict], bool] | None = None) -> Counts:
    K = H.K
    pairs = H.covering_pairs()
    up: dict[int, int] = {}
    down: dict[int, int] = {}
    crit = [0] * (K.dimension + 1)
    for c in H.cells:
        crit[K.dims[c]] += 1
    counts: Counts = defaultdict(int)
    dims = K.dims

    def rec(start: int) -> None:
        if accept is None or accept(up, down):
            counts[tuple(crit)] += 1
        for i in range(start, len(pairs)):
            f, c = pairs[i]
            if f in up or f in down or c in up or c in down:
                continue
            if closes_cycle(H, up, down, f, c):
                continue
            up[f] = c
            down[c] = f
            df = dims[f]
            crit[df] -= 1
            crit[df + 1] -= 1
            rec(i + 1)
            crit[df] += 1
            crit[df + 1] += 1
            del up[f], down[c]

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10 * len(pairs) + 1000))
    try:
        rec(0)
    finally:
        sys.setrecursionlimit(old)
    return dict(counts)


def enumerate_ensemble(H: SimplicialComplex | Poset) -> Poly:
    """``ME_H`` by exhaustive enumeration of gradient fields."""
    H = Poset.of(H)
    return Poly(_enumerate(H), _nvars(H))


def failed_deaths(H: SimplicialComplex | Poset, sigma, tau) -> Poly:
    """The correction ``F_H(e)`` for the incidence ``e = (τ, σ)``: gradient
    fields on ``H ∖ {σ, τ}`` to which the pair ``(τ, σ)`` cannot be added
    (adding it closes a gradient cycle), counted by critical vector."""
    H = Poset.of(H)
    K = H.K
    s, t = K.id(sigma), K.id(tau)
    if K.incidence(s, t) == 0:
        raise ValueError("tau must be a facet of sigma")
    Q = H.without([s, t])
    return Poly(_enumerate(Q, lambda up, down: closes_cycle(H, up, down, t, s)), _nvars(H))


# ---------------------------------------------------------------------------
# dimension <= 1: grounded Laplacian


def _laplacian_ensemble(H: Poset) -> Poly:
    """``ME_H`` for a poset of top dimension ≤ 1 via the matrix-forest theorem.

    Vertices of ``H`` index the matrix; an edge whose endpoint is missing from
    ``H`` is attached to a ground vertex, and an edge with no endpoints is an
    isolated critical cell. Then ``ME_H = z_1^{m-n} det(q I + L_red)`` with
    ``q = z_0 z_1`` and ``L_red`` the grounded Laplacian.
    """
    K = H.K
    verts = H.cells_of_dim(0)
    edges = H.cells_of_dim(1)
    pos = {v: i for i, v in enumerate(verts)}
    n, m = len(verts), len(edges)
    L = [[0] * n for _ in range(n)]
    for e in edges:
        ends = [f for f, _ in K.faces(e) if f in pos]
        for v in ends:
            L[pos[v]][pos[v]] += 1
        if len(ends) == 2:
            i, j = pos[ends[0]], pos[ends[1]]
            L[i][j] -= 1
            L[j][i] -= 1
    M = [[[L[i][j], 1] if i == j else ([L[i][j]] if L[i][j] else []) for j in range(n)] for i in range(n)]
    det = univariate_det(M)  # coefficients of q^k
    nv = _nvars(H)
    terms = {}
    for k, c in enumerate(det):
        if c:
            e1 = m - n + k
            mono = [0] * nv
            mono[0] = k
            if nv > 1:
                mono[1] = e1
            elif e1:
                raise ValueError("edges present but complex has dimension 0")
            terms[tuple(mono)] = c
    return Poly(terms, nv)


def graph_ensemble(edges, vertices=None) -> Poly:
    """``ME_G(z_0, z_1) = z_1^{m-n} det(z_0 z_1 I + L_G)`` for a graph."""
    vs = list(vertices) if vertices is not None else []
    G = SimplicialComplex([list(e) for e in edges] + [[v] for v in vs])
    return _laplacian_ensemble(Poset(G))


# ---------------------------------------------------------------------------
# the recurrences


def cycle_correction(H: SimplicialComplex | Poset, sigma, tau, ensemble=None) -> Poly:
    """``Σ_{C ∋ e} ME_{H ∖ V(C)}`` over the cycles of ``Γ_d(H)`` through the
    incidence ``e = (τ, σ)`` (the right-hand side of equation (2))."""
    H = Poset.of(H)
    K = H.K
    s, t = K.id(sigma), K.id(tau)
    me = ensemble or recursive_ensemble
    total = Poly.const(0, _nvars(H))
    for cyc in cycles_through(H, s):
        if cyc[1] == t or cyc[-1] == t:
            total = total + me(H.without(cyc))
    return total


@dataclass
class Attachment:
    """The terms of the attachment recurrence (Prop. 2.1) at a maximal cell σ:
    ``ME_H = z_d ME_{H∖σ} + Σ_τ (ME_{H∖{σ,τ}} − F_H(τ,σ))``."""

    sigma: int
    without_sigma: Poly
    candidates: dict[int, Poly] = field(default_factory=dict)
    failed: dict[int, Poly] = field(default_factory=dict)

    def total(self, H: Poset) -> Poly:
        d = H.dim(self.sigma)
        out = _z(H, d) * self.without_sigma
        for t in self.candidates:
            out = out + self.candidates[t] - self.failed[t]
        return out


def attachment(H: SimplicialComplex | Poset, sigma, ensemble=None) -> Attachment:
    """Evaluate every term of the attachment recurrence at the cell ``σ``,
    which must be maximal in ``H`` (no cofaces in ``H``)."""
    H = Poset.of(H)
    K = H.K
    s = K.id(sigma)
    if H.cofaces(s):
        raise ValueError("sigma must be a maximal cell of H")
    me = ensemble or enumerate_ensemble
    A = Attachment(s, me(H.without([s])))
    for t, _ in H.faces(s):
        A.candidates[t] = me(H.without([s, t]))
        A.failed[t] = failed_deaths(H, s, t)
    return A


def cycle_recurrence(H: SimplicialComplex | Poset, sigma, ensemble=None) -> Poly:
    """The right-hand side of the cycle-deletion recurrence (equation (3)) at a
    top-dimensional cell ``σ``:
    ``z_d ME_{H∖σ} + Σ_τ ME_{H∖{σ,τ}} − 2 Σ_{C∋σ} ME_{H∖V(C)}``.

    It equals ``ME_H`` whenever ``Γ_d(H)`` has no odd theta. Without that
    hypothesis it can fail — on the complex ``X_Θ`` it is off by 165.
    """
    H = Poset.of(H)
    K = H.K
    s = K.id(sigma)
    d = H.dim(s)
    if H.top_dimension != d:
        raise ValueError("sigma must have the top dimension of H")
    me = ensemble or recursive_ensemble
    out = _z(H, d) * me(H.without([s]))
    for t, _ in H.faces(s):
        out = out + me(H.without([s, t]))
    for cyc in cycles_through(H, s):
        out = out - 2 * me(H.without(cyc))
    return out


class RecursiveEnsemble:
    """Memoized evaluation of ``ME_H`` by components, the grounded Laplacian
    formula in dimension ≤ 1, and the cycle-deletion recurrence above.

    ``stats`` records how often each rule fired.
    """

    def __init__(self, enumerate_limit: int = 10**9):
        self.memo: dict[Poset, Poly] = {}
        self.stats: dict[str, int] = defaultdict(int)
        self.enumerate_limit = enumerate_limit

    def __call__(self, H: SimplicialComplex | Poset) -> Poly:
        H = Poset.of(H)
        if H in self.memo:
            self.stats["memo"] += 1
            return self.memo[H]
        comps = H.components()
        if len(comps) > 1:
            self.stats["components"] += 1
            out = _one(H)
            for C in comps:
                out = out * self(C)
        else:
            out = self._connected(H)
        self.memo[H] = out
        return out

    def _connected(self, H: Poset) -> Poly:
        if not H.cells:
            return _one(H)
        d = H.top_dimension
        if d <= 1:
            self.stats["laplacian"] += 1
            return _laplacian_ensemble(H)
        if has_odd_theta(H, d):
            self.stats["enumerate"] += 1
            return enumerate_ensemble(H)
        self.stats["cycle_recurrence"] += 1
        tops = H.cells_of_dim(d)
        sigma = min(tops, key=lambda c: (len(H.faces(c)), c))
        return cycle_recurrence(H, sigma, ensemble=self)


def recursive_ensemble(H: SimplicialComplex | Poset) -> Poly:
    """``ME_H`` by the cycle-deletion recurrence (see :class:`RecursiveEnsemble`)."""
    return RecursiveEnsemble()(H)


def morse_ensemble(H: SimplicialComplex | Poset, method: str = "recursive") -> Poly:
    """The Morse ensemble polynomial ``ME_H(z_0, ..., z_d)``.

    ``method`` is ``"recursive"`` (default; exact for every input, see
    :func:`recursive_ensemble`) or ``"enumerate"``.

    >>> from discrete_morse import examples
    >>> morse_ensemble(examples.edge())
    z0^2*z1 + 2*z0
    """
    if method == "enumerate":
        return enumerate_ensemble(H)
    if method == "recursive":
        return recursive_ensemble(H)
    raise ValueError(f"unknown method {method!r}")


def chari_joswig_f_vector(H: SimplicialComplex | Poset, ensemble: Poly | None = None) -> list[int]:
    """Face numbers of the Chari–Joswig complex: ``f[k]`` = number of gradient
    fields with ``k`` pairs (``f[0] = 1`` is the empty field)."""
    H = Poset.of(H)
    me = ensemble if ensemble is not None else morse_ensemble(H)
    n = len(H)
    f: dict[int, int] = defaultdict(int)
    for m, c in me.terms.items():
        f[(n - sum(m)) // 2] += c
    return [f[k] for k in range(max(f) + 1)]


def optimal_morse_vectors(
    H: SimplicialComplex | Poset, ensemble: Poly | None = None
) -> dict[tuple[int, ...], int]:
    """Morse vectors with the minimum number of critical cells, with the
    number of gradient fields realizing each."""
    me = ensemble if ensemble is not None else morse_ensemble(H)
    k = me.min_total_degree()
    return {m: c for m, c in me.items() if sum(m) == k}
