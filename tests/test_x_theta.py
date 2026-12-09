"""Regression tests on X_Θ, the five-triangle complex with an odd theta.

The expected numbers were computed independently by an earlier exhaustive
search (notes accompanying the Morse ensemble recurrences paper); this
library reproduces all of them.
"""

import pytest

from discrete_morse import (
    GradientField,
    Poset,
    SimplicialComplex,
    attachment,
    chari_joswig_f_vector,
    cycle_correction,
    cycle_recurrence,
    enumerate_ensemble,
    examples,
    failed_deaths,
    find_odd_theta,
    graph_ensemble,
    has_odd_theta,
    homology,
    morse_boundary,
    morse_homology,
)


@pytest.fixture(scope="module")
def X():
    return examples.x_theta()


@pytest.fixture(scope="module")
def ME(X):
    return enumerate_ensemble(X)


def test_basic_invariants(X):
    assert X.f_vector == (5, 9, 5)
    assert X.euler_characteristic == 1
    assert [str(h) for h in homology(X)] == ["Z", "0", "0"]


def test_morse_ensemble_numbers(ME):
    assert ME(1, 1, 1) == 104845
    assert len(ME) == 30
    assert ME[(1, 0, 0)] == 370  # perfect gradient fields
    assert ME[(5, 9, 5)] == 1  # the empty field
    assert ME.total_degree_distribution() == {
        1: 370,
        3: 5201,
        5: 20884,
        7: 34403,
        9: 27991,
        11: 12400,
        13: 3119,
        15: 443,
        17: 33,
        19: 1,
    }


def test_chari_joswig_complex(X, ME):
    f = chari_joswig_f_vector(X, ME)
    assert f[0] == 1 and f[1] == 33 and len(f) == 10 and f[-1] == 370
    assert sum(f) == 104845


def test_odd_theta(X):
    theta = find_odd_theta(X)
    assert theta is not None
    assert {X.name(theta.top), X.name(theta.facet)} == {"123", "12"}
    arms = sorted(len(a) - 1 for a in theta.arms)
    assert arms == [1, 5, 5]
    assert not has_odd_theta(X.remove("123"))  # removing σ leaves a tree


def test_attachment_recurrence(X, ME):
    H = Poset(X)
    A = attachment(H, "123")
    assert A.without_sigma(1, 1, 1) == 48098
    got = {X.name(t): (A.candidates[t](1, 1, 1), A.failed[t](1, 1, 1)) for t in A.candidates}
    assert got == {"12": (17336, 1767), "13": (21500, 911), "23": (21500, 911)}
    assert A.total(H) == ME  # Prop 2.1 holds with no hypothesis


def test_cycle_correction_fails_on_x_theta(X, ME):
    H = Poset(X)
    F = failed_deaths(H, "123", "12")
    C = cycle_correction(H, "123", "12")
    assert F(1, 1, 1) == 1767 and C(1, 1, 1) == 1822  # 55 fields close two cycles
    assert cycle_recurrence(H, "123")(1, 1, 1) == 104680  # off by 3 * 55 = 165


def test_morse_complex_of_V0(X):
    V0 = GradientField.from_pairs(X, [("13", "134"), ("14", "124"), ("23", "235"), ("25", "125")])
    assert V0.morse_vector == (5, 5, 1)
    d = morse_boundary(V0)[X.id("123")]
    assert {X.name(a): c for a, c in d.items()} == {"12": -1, "15": 1, "24": -1, "34": 1, "35": -1}
    assert [str(h) for h in morse_homology(V0)] == ["Z", "0", "0"]
    # adding e = (12, 123) closes two gradient cycles at once
    assert not V0.can_add("12", "123")
    with pytest.raises(ValueError, match="not acyclic"):
        V0.add("12", "123")


def test_one_skeleton_laplacian(X):
    edges = [X.vertices_of(e) for e in X.cells(1)]
    me = graph_ensemble(edges)
    assert me(1, 1) == 864
    assert me == enumerate_ensemble(X.skeleton(1))


def test_fan_satisfies_cycle_correction():
    Y = SimplicialComplex([[1, 2, 3], [1, 3, 4], [1, 2, 4]])
    H = Poset(Y)
    assert enumerate_ensemble(H.without([Y.id("123"), Y.id("12")]))(1, 1, 1) == 379
    assert failed_deaths(H, "123", "12")(1, 1, 1) == 16
    assert cycle_correction(H, "123", "12") == failed_deaths(H, "123", "12")
