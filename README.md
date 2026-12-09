# discrete-morse

[![CI](https://github.com/ChongZheng-work/discrete-morse-py/actions/workflows/ci.yml/badge.svg)](https://github.com/ChongZheng-work/discrete-morse-py/actions/workflows/ci.yml)

**Computational discrete Morse theory in pure Python.** The library covers:

- simplicial complexes and their homology over ℤ, including torsion;
- discrete gradient fields and their Morse complexes;
- the **Morse ensemble polynomial**, which counts all gradient fields of a complex by their critical cells, together with the recurrences proved for it;
- detection of **odd thetas**, the obstruction those recurrences hinge on.

The theorems behind the algorithms are formalized in Lean 4 in [discrete-morse-lean](https://github.com/ChongZheng-work/discrete-morse-lean). The test suite checks the same statements as property-based tests on random complexes.

```python
import discrete_morse as dm
from discrete_morse import examples

X = examples.x_theta()                      # five triangles 123, 134, 124, 235, 125
ME = dm.morse_ensemble(X)
ME(1, 1, 1)                                 # 104845 gradient fields
ME[(1, 0, 0)]                               # 370 of them are perfect
print(dm.find_odd_theta(X).describe(X))     # odd theta between 123 and 12: ...
```

## Features

| | |
|---|---|
| **Complexes** | `SimplicialComplex` from facets with any vertex labels; f-vector, Euler characteristic, skeleta, adding/removing simplices; an example library: spheres, torus, Klein bottle, ℝP², dunce hat, Möbius strip, `X_Θ`, graphs, independence complexes, random complexes |
| **Homology** | over ℤ with torsion (sparse Smith normal form), ℚ, or 𝔽ₚ |
| **Gradient fields** | validation with an explicit closed gradient path when acyclicity fails; critical cells and Morse vectors; elementary deaths (`can_add`) and births; enumeration of all gradient fields |
| **Morse complex** | the boundary as signed sums of gradient paths (Forman), and its homology |
| **Morse ensemble** | `ME_H(z_0,…,z_d)` for a complex or any vertex-deleted Hasse diagram `H = P(K) ∖ S`, computed by enumeration or by the recurrences below; also Chari–Joswig f-vectors and optimal Morse vectors |
| **Recurrences** | the attachment recurrence (Prop. 2.1) with its failed-death correction `F_H(e)`; the cycle formula `F_H(e) = Σ_{C∋e} ME_{H∖V(C)}` (Theorem 2.4); the cycle-deletion recurrence (equation 3) |
| **Odd thetas** | `find_odd_theta` returns a witness with its three arms; detection is polynomial-time by Menger's theorem |
| **Graphs** | the Laplacian formula `ME_G = z₁^{m−n} det(z₀z₁ I + L_G)`, extended to graphs with deleted vertices by grounding (matrix-forest theorem) |
| **Large complexes** | Benedetti–Lutz random discrete Morse theory (`random_discrete_morse`, `discrete_morse_spectrum`) and greedy gradient fields |

The library is pure Python with no dependencies; Python ≥ 3.10.

## The algorithm from the paper

For a vertex-deleted Hasse diagram `H` whose top incidence graph `Γ_d(H)` (top cells vs. their facets) contains no odd theta, the Morse ensemble satisfies

```
ME_H = z_d · ME_{H∖σ} + Σ_{τ≺σ} ME_{H∖{σ,τ}} − 2 Σ_{C∋σ} ME_{H∖V(C)}
```

for every top cell `σ`, where `C` runs over the cycles of `Γ_d(H)` through `σ`. The hypothesis is sharp: the cycle formula for the correction holds at every top incidence **if and only if** there is no odd theta.

`morse_ensemble` turns this into an exact algorithm. It:
- applies the recurrence with memoization;
- factorizes over connected components of the Hasse diagram;
- uses the grounded Laplacian determinant once only vertices and edges are left;
- falls back to enumeration on any component that contains an odd theta, so the result is exact for every input.

| complex | f-vector | gradient fields | enumeration | recurrence | speed-up |
|---|---|---|---|---|---|
| fan of 5 triangles | (6, 10, 5) | 315,754 | 0.32 s | 0.09 s | 4× |
| Möbius strip (5 vertices) | (5, 10, 5) | 204,622 | 0.21 s | 0.08 s | 2× |
| octahedron | (6, 12, 8) | 12,845,921 | 16.1 s | 0.84 s | 19× |
| ℝP² (6 vertices) | (6, 15, 10) | 406,786,626 | 516 s | 9.1 s | 57× |

These are single-threaded timings on a cloud VM with Python 3.13; reproduce them with `python benchmarks/ensemble_benchmark.py [--full]`. Both methods return identical polynomials. The number of gradient fields grows exponentially with the size of the complex, so the 7-vertex torus is still out of reach of both methods. Use the random and greedy fields for large complexes.

### `X_Θ`: where the recurrence breaks

`X_Θ` is the smallest example in the test suite whose top incidence graph contains an odd theta. Its edge `12` lies in three triangles, and three internally disjoint paths lead from `12` to the triangle `123`.

```python
H = dm.Poset(X)
dm.attachment(H, "123").total(H) == ME        # True: Prop. 2.1 needs no hypothesis
dm.failed_deaths(H, "123", "12")(1, 1, 1)     # 1767 failed deaths ...
dm.cycle_correction(H, "123", "12")(1, 1, 1)  # ... but the cycle formula gives 1822
dm.cycle_recurrence(H, "123")(1, 1, 1)        # 104680, off by 165
```

The 55 extra fields contain the matched pairs of two cycles at once: adding `(12, 123)` closes both. In the Morse complex of such a field, the coefficient of `12` in `d(123)` is a sum over the three arms of the theta, with weights `+1, −1, −1`:

```python
V0 = dm.GradientField.from_pairs(X, [("13", "134"), ("14", "124"), ("23", "235"), ("25", "125")])
{X.name(a): c for a, c in dm.morse_boundary(V0)[X.id("123")].items()}
# {'35': -1, '15': 1, '12': -1, '34': 1, '24': -1}
V0.can_add("12", "123")                       # False: the cancellation would close two cycles
```

See [`examples/tour.ipynb`](examples/tour.ipynb) for a walk-through with outputs.

## Verified against the Lean formalization

The property tests in [`tests/test_properties.py`](tests/test_properties.py) generate random complexes and random vertex deletions with Hypothesis. One generator is biased towards odd thetas, so both directions of the "iff" are exercised. Each test checks a statement that is a theorem in the Lean library:

| property test | Lean theorem |
|---|---|
| Morse homology ≅ simplicial homology, and `d² = 0` on the Morse complex | `DiscreteMorse.morseHomologyIso` |
| attachment recurrence (Prop. 2.1) | `DiscreteMorse.attach_recurrence`, `restrictedEnsemble_eq_attach` |
| a top bridge has no failed deaths | `DiscreteMorse.failedDeaths_eq_zero_of_isTopBridge` |
| cycle formula at every top incidence ⟺ no odd theta (Thm. 2.4 + Prop. 2.7) | `DiscreteMorse.cycleCorrection_iff` |
| cycle-deletion recurrence (equation 3) | `DiscreteMorse.cycle_deletion_recurrence` |
| Menger-based detection agrees with the definition of an odd theta | `DiscreteMorse.HasOddTheta` |

Two further checks are not formalized in Lean:
- the converse of the bridge criterion (a non-bridge incidence always has a failed death);
- the weak and strong Morse inequalities and the Euler characteristic for every monomial.

Other tests compare the recurrence with enumeration and the Laplacian formula with enumeration. A regression suite reproduces the numbers computed for `X_Θ`: the critical-cell distribution, the attachment terms 17336/1767, 21500/911 and 21500/911, and the Chari–Joswig f-vector.

## Installation

```bash
pip install git+https://github.com/ChongZheng-work/discrete-morse-py
# development
git clone https://github.com/ChongZheng-work/discrete-morse-py && cd discrete-morse-py
pip install -e ".[dev]"
pytest            # unit, property and doctests
```

## API at a glance

```python
K = dm.SimplicialComplex([[1, 2, 3], [2, 3, 4]])
dm.homology(K)                               # [HomologyGroup(rank=1, torsion=()), ...]; str(h) -> 'Z', 'Z + Z/2', ...
V = dm.GradientField.from_pairs(K, [("2", "23"), ("34", "234")])
V.morse_vector, V.critical_cells(), V.can_add("12", "123")
dm.morse_boundary(V), dm.morse_homology(V)
H = dm.Poset(K).without([K.id("23")])        # a vertex-deleted Hasse diagram P(K) \ S
dm.morse_ensemble(H)                         # recurrence (default) or method="enumerate"
dm.attachment(H, "234"), dm.failed_deaths(K, "123", "12"), dm.cycle_recurrence(K, "234")
dm.find_odd_theta(K), dm.cycles_through(dm.Poset(K), K.id("123"))
dm.graph_ensemble([(1, 2), (2, 3), (3, 1)])  # Laplacian formula
dm.discrete_morse_spectrum(examples.dunce_hat(), runs=1000)
```

## References

- Chong Zheng, *On the Morse ensemble recurrences of a simplicial complex*, revised version of [arXiv:2605.24689](https://arxiv.org/abs/2605.24689): the Morse ensemble polynomial, its Laplacian formula for graphs, the recurrences and the odd-theta criterion.
- R. Forman, *Morse theory for cell complexes*, Adv. Math. 134 (1998).
- M. K. Chari and M. Joswig, *Complexes of discrete Morse functions*, Discrete Math. 302 (2005).
- B. Benedetti and F. H. Lutz, *Random discrete Morse theory and a new library of triangulations*, Exp. Math. 23 (2014).

## License

Apache 2.0.
