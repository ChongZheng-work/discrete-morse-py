"""Property-based tests on random small complexes.

Several properties are theorems formalized in Lean 4 in
https://github.com/ChongZheng-work/discrete-morse-lean (names in brackets).
"""

from __future__ import annotations

import random

from hypothesis import HealthCheck, assume, event, given, settings
from hypothesis import strategies as st

from discrete_morse import (
    GradientField,
    Poset,
    RecursiveEnsemble,
    SimplicialComplex,
    attachment,
    betti_numbers,
    cycle_correction,
    cycle_recurrence,
    enumerate_ensemble,
    failed_deaths,
    has_odd_theta,
    homology,
    incidence_graph,
    iter_gradient_fields,
    morse_boundary,
    morse_homology,
    random_discrete_morse,
)

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
MORE = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def complexes(draw, max_vertices=5, max_dim=2, max_facets=5):
    n = draw(st.integers(2, max_vertices))
    k = draw(st.integers(1, max_facets))
    facets = []
    for _ in range(k):
        d = draw(st.integers(0, min(max_dim, n - 1)))
        facets.append(draw(st.lists(st.integers(0, n - 1), min_size=d + 1, max_size=d + 1, unique=True)))
    return SimplicialComplex(facets)


@st.composite
def posets(draw, **kw):
    """A complex and a vertex-deleted Hasse diagram ``P(K) ∖ S``."""
    K = draw(complexes(**kw))
    S = draw(st.sets(st.sampled_from(range(len(K))), max_size=max(0, len(K) // 4)))
    return Poset(K, set(range(len(K))) - S)


@st.composite
def triangle_posets(draw):
    """Two-dimensional complexes with several triangles on few vertices, where
    edges in three or more triangles (and hence odd thetas) are common."""
    n = draw(st.integers(4, 6))
    tris = draw(
        st.lists(st.lists(st.integers(0, n - 1), min_size=3, max_size=3, unique=True), min_size=3, max_size=5)
    )
    K = SimplicialComplex(tris)
    S = draw(st.sets(st.sampled_from(range(len(K))), max_size=2))
    return Poset(K, set(range(len(K))) - S)


@st.composite
def theta_seeded_posets(draw):
    """X_Θ with relabelled vertices, possibly an extra triangle, and a few
    deleted cells: odd thetas are frequent but not guaranteed."""
    perm = draw(st.permutations(range(6)))
    tris = [[perm[v] for v in t] for t in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 4], [0, 1, 4])]
    if draw(st.booleans()):
        tris.append(draw(st.lists(st.integers(0, 5), min_size=3, max_size=3, unique=True)))
    K = SimplicialComplex(tris)
    S = draw(st.sets(st.sampled_from(range(len(K))), max_size=2))
    return Poset(K, set(range(len(K))) - S)


mixed_posets = st.one_of(posets(), triangle_posets(), theta_seeded_posets())


def small(H, limit: int = 22) -> bool:
    return len(H) <= limit


# -- gradient fields ----------------------------------------------------------


@SETTINGS
@given(complexes(max_vertices=4, max_facets=3))
def test_enumeration_matches_definition(K):
    assume(len(K) <= 18)
    fields = list(iter_gradient_fields(K))
    assert len({V.pairs for V in fields}) == len(fields)
    for V in fields[:50]:
        assert V.find_cycle() is None
        GradientField.from_pairs(K, V.pairs)  # validates
    me = enumerate_ensemble(K)
    assert me(*[1] * (K.dimension + 1)) == len(fields)


@SETTINGS
@given(complexes())
def test_morse_inequalities_and_euler(K):
    assume(small(K))
    me = enumerate_ensemble(K)
    chi = K.euler_characteristic
    for field_char in ("Q", 2):
        beta = betti_numbers(K, field_char)
        for m in me.terms:
            assert all(c >= b for c, b in zip(m, beta, strict=True))  # weak Morse inequalities
            for k in range(len(m)):  # strong Morse inequalities
                lhs = sum((-1) ** (k - i) * m[i] for i in range(k + 1))
                rhs = sum((-1) ** (k - i) * beta[i] for i in range(k + 1))
                assert lhs >= rhs
    for m in me.terms:
        assert sum((-1) ** i * c for i, c in enumerate(m)) == chi


# -- Morse complex -------------------------------------------------------------


@SETTINGS
@given(complexes(max_vertices=7, max_dim=3, max_facets=8), st.integers(0, 10**6))
def test_morse_homology_equals_simplicial_homology(K, seed):
    """[DiscreteMorse.morseHomologyIso]"""
    V = random_discrete_morse(K, seed)
    assert V.find_cycle() is None
    assert morse_homology(V) == homology(K)
    # d² = 0 on the Morse complex
    bd = morse_boundary(V)
    for row in bd.values():
        sq: dict[int, int] = {}
        for a, c in row.items():
            for b, c2 in bd.get(a, {}).items():
                sq[b] = sq.get(b, 0) + c * c2
        assert all(v == 0 for v in sq.values())


@SETTINGS
@given(complexes(max_vertices=5, max_facets=4), st.integers(0, 10**6))
def test_morse_homology_of_random_enumerated_field(K, seed):
    assume(len(K) <= 20)
    fields = list(iter_gradient_fields(K))
    V = random.Random(seed).choice(fields)
    assert morse_homology(V) == homology(K)


# -- Morse ensemble recurrences ------------------------------------------------


@SETTINGS
@given(mixed_posets)
def test_recursive_equals_enumeration(H):
    assume(small(H, 21))
    R = RecursiveEnsemble()
    assert R(H) == enumerate_ensemble(H)
    event(f"rules used: {sorted(k for k in R.stats if k != 'memo')}")


@SETTINGS
@given(mixed_posets)
def test_attachment_recurrence(H):
    """Prop. 2.1 at maximal cells [DiscreteMorse.attach_recurrence,
    DiscreteMorse.restrictedEnsemble_eq_attach]"""
    assume(small(H))
    me = enumerate_ensemble(H)
    maximal = [s for s in sorted(H.cells) if H.dim(s) > 0 and not H.cofaces(s)]
    assume(maximal)
    for s in (maximal[0], maximal[-1]):
        assert attachment(H, s).total(H) == me


def _is_bridge(adj, u, v) -> bool:
    seen, stack = {u}, [u]
    while stack:
        x = stack.pop()
        for y in adj[x]:
            if {x, y} == {u, v}:
                continue
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return v not in seen


@SETTINGS
@given(mixed_posets)
def test_bridge_criterion(H):
    """A top incidence that is a bridge of Γ_d(H) has no failed deaths
    [DiscreteMorse.failedDeaths_eq_zero_of_isTopBridge]; conversely a
    non-bridge has at least one (checked here, the Lean converse is open)."""
    assume(small(H))
    d = H.top_dimension
    assume(d >= 1)
    adj = incidence_graph(H, d)
    tops = H.cells_of_dim(d)
    for s in (tops[0], tops[-1]):
        for t, _ in H.faces(s):
            F = failed_deaths(H, s, t)
            assert (F == 0) == _is_bridge(adj, s, t)


@MORE
@given(mixed_posets)
def test_cycle_correction_iff_no_odd_theta(H):
    """F_H(e) = Σ_{C∋e} ME_{H∖V(C)} at every top incidence ⟺ no odd theta
    [DiscreteMorse.cycleCorrection_iff]"""
    assume(small(H, 21))
    d = H.top_dimension
    assume(d >= 1)
    ok = all(
        failed_deaths(H, s, t) == cycle_correction(H, s, t, ensemble=enumerate_ensemble)
        for s in H.cells_of_dim(d)
        for t, _ in H.faces(s)
    )
    theta = has_odd_theta(H, d)
    event(f"odd theta: {theta}")
    assert ok == (not theta)


@SETTINGS
@given(mixed_posets)
def test_cycle_deletion_recurrence(H):
    """Equation (3) whenever Γ_d(H) has no odd theta
    [DiscreteMorse.cycle_deletion_recurrence]"""
    assume(small(H))
    d = H.top_dimension
    assume(d >= 1 and not has_odd_theta(H, d))
    me = enumerate_ensemble(H)
    for s in H.cells_of_dim(d):
        assert cycle_recurrence(H, s, ensemble=enumerate_ensemble) == me


# -- dimension one ---------------------------------------------------------------


@SETTINGS
@given(complexes(max_vertices=6, max_dim=1, max_facets=8))
def test_laplacian_formula(G):
    from discrete_morse import graph_ensemble

    assume(G.dimension == 1)
    edges = [G.vertices_of(e) for e in G.cells(1)]
    isolated = [G.vertices_of(v)[0] for v in G.cells(0) if not G.cofaces(v)]
    assert graph_ensemble(edges, isolated) == enumerate_ensemble(G)


@SETTINGS
@given(posets(max_vertices=6, max_dim=1, max_facets=8))
def test_grounded_laplacian_on_vertex_deleted_graphs(H):
    from discrete_morse.ensemble import _laplacian_ensemble

    assert _laplacian_ensemble(H) == enumerate_ensemble(H)


def _brute_force_odd_theta(H, d) -> bool:
    adj = incidence_graph(H, d)

    def paths(a, b):
        out, stack = [], [(a, [a])]
        while stack:
            x, p = stack.pop()
            for y in adj[x]:
                if y == b:
                    out.append(p + [b])
                elif y not in p:
                    stack.append((y, p + [y]))
        return out

    for a in H.cells_of_dim(d):
        for b in H.cells_of_dim(d - 1):
            ps = [frozenset(p[1:-1]) for p in paths(a, b)]
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    if ps[i] & ps[j] or ps[i] == ps[j]:
                        continue
                    for k in range(j + 1, len(ps)):
                        if not (ps[k] & ps[i] or ps[k] & ps[j]) and ps[k] not in (ps[i], ps[j]):
                            return True
    return False


@MORE
@given(mixed_posets)
def test_odd_theta_detection_matches_definition(H):
    """Menger-based detection agrees with the definition [DiscreteMorse.HasOddTheta]."""
    d = H.top_dimension
    assume(1 <= d and len(H) <= 30)
    theta = has_odd_theta(H, d)
    event(f"odd theta: {theta}")
    assert theta == _brute_force_odd_theta(H, d)
