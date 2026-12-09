"""Homology over Z (with torsion), Q and prime fields, via sparse Smith normal form."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import gcd

from .complex import SimplicialComplex

SparseMatrix = Mapping[tuple[int, int], int]


def elementary_divisors(entries: SparseMatrix) -> list[int]:
    """Nonzero diagonal entries of a diagonal form of an integer matrix
    (a multiset with the same product structure as the Smith normal form).

    The matrix is given sparsely as ``{(row, col): value}``. Unit pivots are
    eliminated first, which is cheap and covers boundary matrices of
    simplicial complexes almost entirely.
    """
    rows: dict[int, dict[int, int]] = {}
    for (i, j), v in entries.items():
        if v:
            rows.setdefault(i, {})[j] = v
    cols: dict[int, set[int]] = {}
    for i, r in rows.items():
        for j in r:
            cols.setdefault(j, set()).add(i)
    divisors: list[int] = []

    def drop_row(i: int) -> None:
        for j in rows.pop(i):
            cols[j].discard(i)
            if not cols[j]:
                del cols[j]

    def drop_col(j: int) -> None:
        for i in cols.pop(j):
            r = rows[i]
            r.pop(j, None)
            if not r:
                del rows[i]

    def add_row(target: int, source: int, factor: int) -> None:
        """row[target] += factor * row[source]"""
        tr = rows[target]
        for j, v in rows[source].items():
            nv = tr.get(j, 0) + factor * v
            if nv:
                if j not in tr:
                    cols.setdefault(j, set()).add(target)
                tr[j] = nv
            else:
                tr.pop(j, None)
                cols[j].discard(target)
                if not cols[j]:
                    del cols[j]
        if not tr:
            del rows[target]

    while rows:
        # pick a pivot: a unit if possible (cheapest column), else smallest |value|
        best = None
        for i, r in rows.items():
            for j, v in r.items():
                key = (abs(v) != 1, abs(v), len(cols[j]) + len(r))
                if best is None or key < best[0]:
                    best = (key, i, j)
            if best is not None and best[0][0] is False and best[0][2] <= 2:
                break
        _, pi, pj = best  # type: ignore[misc]
        while True:
            p = rows[pi][pj]
            # clear the pivot column by row operations
            changed = False
            for i in list(cols[pj]):
                if i == pi:
                    continue
                q, rem = divmod(rows[i][pj], p)
                add_row(i, pi, -q)
                if rem:
                    changed = True
            if changed:
                # a smaller remainder appeared in the column: make it the pivot
                cand = min((abs(rows[i][pj]), i) for i in cols[pj])
                pi = cand[1]
                continue
            # clear the pivot row by column operations (affect only this row,
            # since the column is now zero elsewhere) unless p does not divide
            r = rows[pi]
            bad = [j for j, v in r.items() if j != pj and v % p]
            if bad:
                j = bad[0]
                # column op: col_j -= q * col_pj; only row pi changes in col_j
                q = r[j] // p
                # apply to every row having entries in column pj (only pi) :
                r[j] -= q * p
                if not r[j]:
                    del r[j]
                    cols[j].discard(pi)
                    if not cols[j]:
                        del cols[j]
                # swap roles: move the pivot to the smaller entry in this row
                if j in r:
                    pj = j
                continue
            divisors.append(abs(p))
            drop_col(pj)
            if pi in rows:
                drop_row(pi)
            break
    return divisors


def invariant_factors(divisors: list[int]) -> list[int]:
    """Normalize a diagonal to Smith form ``d_1 | d_2 | ...`` (units dropped)."""
    ds = sorted(d for d in divisors if d not in (0, 1))
    changed = True
    while changed:
        changed = False
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                g = gcd(ds[i], ds[j])
                if ds[i] % g or ds[j] % ds[i]:
                    a, b = g, ds[i] * ds[j] // g
                    if (a, b) != (ds[i], ds[j]):
                        ds[i], ds[j] = a, b
                        changed = True
        ds = sorted(d for d in ds if d != 1)
    return ds


@dataclass(frozen=True)
class HomologyGroup:
    """``Z^rank ⊕ Z/t_1 ⊕ ... ⊕ Z/t_k`` (or the analogous vector space)."""

    rank: int
    torsion: tuple[int, ...] = ()

    def __str__(self) -> str:
        parts = []
        if self.rank:
            parts.append("Z" if self.rank == 1 else f"Z^{self.rank}")
        parts += [f"Z/{t}" for t in self.torsion]
        return " + ".join(parts) if parts else "0"


def chain_complex_homology(
    sizes: list[int], boundaries: dict[int, SparseMatrix], coefficients: str | int = "Z"
) -> list[HomologyGroup]:
    """Homology of a chain complex ``C_k`` of ranks ``sizes[k]`` with boundary
    maps ``boundaries[k]: C_k -> C_{k-1}`` (sparse, rows = (k-1)-cells).

    ``coefficients`` is ``"Z"`` (ranks and torsion), ``"Q"``, or a prime ``p``.
    """
    divs = {k: elementary_divisors(m) for k, m in boundaries.items()}
    out = []
    for k, n in enumerate(sizes):
        dk, dk1 = divs.get(k, []), divs.get(k + 1, [])
        if coefficients in ("Z", "Q"):
            rank = n - len(dk) - len(dk1)
            tors = tuple(invariant_factors(dk1)) if coefficients == "Z" else ()
            out.append(HomologyGroup(rank, tors))
        else:
            p = int(coefficients)
            rk = sum(1 for d in dk if d % p)
            rk1 = sum(1 for d in dk1 if d % p)
            out.append(HomologyGroup(n - rk - rk1))
    return out


def homology(K: SimplicialComplex, coefficients: str | int = "Z") -> list[HomologyGroup]:
    """Simplicial homology ``H_0, ..., H_d`` of ``K``.

    >>> from discrete_morse import examples
    >>> [str(h) for h in homology(examples.projective_plane())]
    ['Z', 'Z/2', '0']
    """
    sizes = list(K.f_vector)
    bds = {k: K.boundary_matrix(k)[2] for k in range(1, K.dimension + 1)}
    return chain_complex_homology(sizes, bds, coefficients)


def betti_numbers(K: SimplicialComplex, coefficients: str | int = "Q") -> tuple[int, ...]:
    return tuple(h.rank for h in homology(K, coefficients))
