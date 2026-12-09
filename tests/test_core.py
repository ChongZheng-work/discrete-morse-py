import pytest

from discrete_morse import (
    GradientField,
    Poly,
    Poset,
    SimplicialComplex,
    betti_numbers,
    chari_joswig_f_vector,
    discrete_morse_spectrum,
    enumerate_ensemble,
    examples,
    greedy_gradient_field,
    homology,
    morse_ensemble,
    morse_homology,
    optimal_morse_vectors,
    random_discrete_morse,
)
from discrete_morse.homology import elementary_divisors, invariant_factors
from discrete_morse.poly import univariate_det

# -- complexes -------------------------------------------------------------------


def test_complex_construction_and_labels():
    K = SimplicialComplex([["a", "b", "c"], ["c", "d"]])
    assert K.f_vector == (4, 4, 1)
    assert ("a", "b") in K and ("a", "d") not in K
    abc = K.id(["c", "b", "a"])
    assert K.name(abc) == "abc"
    assert sorted(K.name(f) for f, _ in K.faces(abc)) == ["ab", "ac", "bc"]
    assert [s for _, s in K.faces(abc)] == [1, -1, 1]
    assert K.remove("ab").f_vector == (4, 3)  # ab and abc go
    assert K.add(["b", "d"]).f_vector == (4, 5, 1)
    assert K.skeleton(0).f_vector == (4,)


def test_orientation_squares_to_zero():
    K = examples.sphere(3)
    for c in K.cells(3):
        acc = {}
        for f, s in K.faces(c):
            for g, t in K.faces(f):
                acc[g] = acc.get(g, 0) + s * t
        assert all(v == 0 for v in acc.values())


# -- homology ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, Z, F2",
    [
        ("sphere2", ["Z", "0", "Z"], (1, 0, 1)),
        ("torus", ["Z", "Z^2", "Z"], (1, 2, 1)),
        ("projective_plane", ["Z", "Z/2", "0"], (1, 1, 1)),
        ("klein_bottle", ["Z", "Z + Z/2", "0"], (1, 2, 1)),
        ("dunce_hat", ["Z", "0", "0"], (1, 0, 0)),
        ("moebius_strip", ["Z", "Z", "0"], (1, 1, 0)),
    ],
)
def test_homology_of_examples(name, Z, F2):
    K = examples.sphere(2) if name == "sphere2" else getattr(examples, name)()
    assert [str(h) for h in homology(K)] == Z
    assert betti_numbers(K, 2) == F2


def test_elementary_divisors():
    assert invariant_factors(elementary_divisors({(0, 0): 2, (1, 1): 3})) == [6]
    assert sorted(elementary_divisors({(0, 0): 2, (0, 1): 4, (1, 0): 6, (1, 1): 8})) == [2, 4]
    # det = 2*8 - 4*6 = -8, gcd of entries 2 -> SNF diag(2, 4)
    assert invariant_factors([4, 6]) == [2, 12]


# -- polynomials --------------------------------------------------------------------


def test_poly_arithmetic():
    z0, z1 = Poly.var(0, 2), Poly.var(1, 2)
    p = (z0 + 2 * z1) ** 3
    assert p(1, 1) == 27 and p[(1, 2)] == 12
    assert p - p == 0 and (p * 0) == 0
    assert repr(z0 * z1 - 3) == "z0*z1 - 3"
    assert (z0 + 1) * (z0 - 1) == z0**2 - 1
    assert p.total_degree_distribution() == {3: 27}


def test_univariate_det():
    # det [[q+1, -1], [-1, q+1]] = q^2 + 2q
    assert univariate_det([[[1, 1], [-1]], [[-1], [1, 1]]]) == [0, 2, 1]
    assert univariate_det([[[0, 1], []], [[], [0, 1]]]) == [0, 0, 1]
    assert univariate_det([]) == [1]


# -- gradient fields -------------------------------------------------------------------


def test_gradient_field_validation():
    K = examples.edge()
    V = GradientField.from_pairs(K, [([0], [0, 1])])
    assert V.morse_vector == (1, 0)
    with pytest.raises(ValueError, match="matched twice"):
        GradientField.from_pairs(examples.cycle_graph(3), [([0], [0, 1]), ([0], [0, 2])])
    with pytest.raises(ValueError, match="not a covering pair"):
        GradientField.from_pairs(examples.simplex(2), [([0], [0, 1, 2])])
    with pytest.raises(ValueError, match="not acyclic"):
        GradientField.from_pairs(examples.cycle_graph(3), [([0], [0, 1]), ([1], [1, 2]), ([2], [0, 2])])


def test_lean_examples():
    # DiscreteMorse.Examples: two points, and an edge attached to them
    assert morse_ensemble(examples.points(2)) == Poly.monomial([2])
    z0, z1 = Poly.var(0, 2), Poly.var(1, 2)
    assert morse_ensemble(examples.edge()) == z0**2 * z1 + 2 * z0


def test_triangle_graph_and_sphere():
    z0, z1 = Poly.var(0, 2), Poly.var(1, 2)
    q = z0 * z1
    assert morse_ensemble(examples.cycle_graph(3)) == q**3 + 6 * q**2 + 9 * q
    S = examples.sphere(2)
    assert optimal_morse_vectors(S) == {(1, 0, 1): optimal_morse_vectors(S)[(1, 0, 1)]}
    assert morse_ensemble(S) == enumerate_ensemble(S)


def test_vertex_deleted_poset():
    K = examples.simplex(2)
    H = Poset(K).without([K.id([0])])
    me = morse_ensemble(H)
    assert me == enumerate_ensemble(H)
    assert chari_joswig_f_vector(H, me)[0] == 1


def test_random_and_greedy_fields():
    D = examples.dunce_hat()
    assert set(discrete_morse_spectrum(D, 50, seed=0)) == {(1, 1, 1)}  # never collapsible
    for K in (examples.torus(), examples.klein_bottle(), examples.sphere(3)):
        for V in (
            random_discrete_morse(K, 1),
            greedy_gradient_field(K),
            greedy_gradient_field(K, "random", 3),
        ):
            assert V.find_cycle() is None
            assert morse_homology(V) == homology(K)


def test_independence_complex():
    ind = examples.independence_complex([(0, 1), (1, 2), (2, 3), (3, 0)], range(4))
    assert sorted(ind.facet_labels()) == [(0, 2), (1, 3)]
