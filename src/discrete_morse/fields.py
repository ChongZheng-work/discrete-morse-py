"""Discrete gradient vector fields (acyclic matchings) on face posets.

Everything here works on a *subposet* ``H`` of the face poset ``P(K)``: a set
of cells of ``K`` with the covering relations between them. The whole face
poset is ``H = P(K)``; deleting cells gives the vertex-deleted Hasse diagrams
``P(K) \\ S`` that appear in the Morse ensemble recurrences.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .complex import SimplicialComplex

Pair = tuple[int, int]  # (face, coface)


class Poset:
    """A subposet ``H ⊆ P(K)``: the cells ``cells`` with their covering pairs."""

    __slots__ = ("K", "cells", "_hash")

    def __init__(self, K: SimplicialComplex, cells: Iterable[int] | None = None):
        self.K = K
        self.cells: frozenset[int] = frozenset(range(len(K)) if cells is None else cells)
        self._hash = hash(self.cells)

    @classmethod
    def of(cls, obj: SimplicialComplex | Poset) -> Poset:
        return obj if isinstance(obj, Poset) else cls(obj)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Poset) and self.K is other.K and self.cells == other.cells

    def __len__(self) -> int:
        return len(self.cells)

    def __contains__(self, c: int) -> bool:
        return c in self.cells

    def __repr__(self) -> str:
        return f"Poset({len(self.cells)} of {len(self.K)} cells)"

    def without(self, removed: Iterable[int]) -> Poset:
        return Poset(self.K, self.cells.difference(removed))

    def dim(self, c: int) -> int:
        return self.K.dims[c]

    @property
    def top_dimension(self) -> int:
        return max((self.K.dims[c] for c in self.cells), default=-1)

    def cells_of_dim(self, d: int) -> list[int]:
        return sorted(c for c in self.cells if self.K.dims[c] == d)

    def faces(self, c: int) -> list[tuple[int, int]]:
        return [(f, s) for f, s in self.K.faces(c) if f in self.cells]

    def cofaces(self, c: int) -> list[tuple[int, int]]:
        return [(f, s) for f, s in self.K.cofaces(c) if f in self.cells]

    def covering_pairs(self) -> list[Pair]:
        return [(f, c) for c in sorted(self.cells) for f, _ in self.faces(c)]

    def components(self) -> list[Poset]:
        """Connected components of the Hasse diagram."""
        seen: set[int] = set()
        out = []
        for start in sorted(self.cells):
            if start in seen:
                continue
            comp, stack = {start}, [start]
            seen.add(start)
            while stack:
                c = stack.pop()
                for n, _ in self.faces(c) + self.cofaces(c):
                    if n not in seen:
                        seen.add(n)
                        comp.add(n)
                        stack.append(n)
            out.append(Poset(self.K, comp))
        return out


def closes_cycle(H: Poset, up: dict[int, int], down: dict[int, int], face: int, coface: int) -> bool:
    """Whether adding the pair ``(face, coface)`` to the matching given by
    ``up`` (face -> coface) and ``down`` (coface -> face) closes a directed
    cycle, i.e. whether there is a gradient path from ``coface`` to ``face``
    that does not use the incidence ``coface -> face`` itself."""
    K = H.K
    cells = H.cells
    stack = [coface]
    seen = {coface}
    while stack:
        s = stack.pop()
        partner = down.get(s)
        for f, _ in K.faces(s):
            if f == partner or f not in cells or (s == coface and f == face):
                continue
            if f == face:
                return True
            nxt = up.get(f)
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return False


@dataclass(frozen=True)
class GradientField:
    """A discrete gradient vector field: an acyclic matching on ``H``.

    Construct with :meth:`from_pairs`, which validates the input. Pairs are
    ``(face, coface)`` given as cell ids or as vertex-label sequences.
    """

    H: Poset
    pairs: frozenset[Pair]
    up: dict[int, int] = field(compare=False, repr=False, hash=False)
    down: dict[int, int] = field(compare=False, repr=False, hash=False)

    @classmethod
    def from_pairs(cls, H: SimplicialComplex | Poset, pairs: Iterable[tuple]) -> GradientField:
        H = Poset.of(H)
        K = H.K
        up: dict[int, int] = {}
        down: dict[int, int] = {}
        clean: set[Pair] = set()
        for a, b in pairs:
            f, c = K.id(a), K.id(b)
            if f not in H or c not in H:
                raise ValueError(f"pair ({K.name(f)}, {K.name(c)}) is not in the poset")
            if K.incidence(c, f) == 0:
                raise ValueError(f"({K.name(f)}, {K.name(c)}) is not a covering pair")
            for x in (f, c):
                if x in up or x in down:
                    raise ValueError(f"cell {K.name(x)} is matched twice")
            up[f], down[c] = c, f
            clean.add((f, c))
        gf = cls(H, frozenset(clean), up, down)
        cyc = gf.find_cycle()
        if cyc is not None:
            raise ValueError("not acyclic: closed gradient path " + " -> ".join(K.name(x) for x in cyc))
        return gf

    @classmethod
    def empty(cls, H: SimplicialComplex | Poset) -> GradientField:
        return cls(Poset.of(H), frozenset(), {}, {})

    # -- structure --------------------------------------------------------------
    @property
    def K(self) -> SimplicialComplex:
        return self.H.K

    def is_critical(self, c: int) -> bool:
        return c not in self.up and c not in self.down

    def critical_cells(self, dim: int | None = None) -> list[int]:
        return sorted(
            c for c in self.H.cells if self.is_critical(c) and (dim is None or self.K.dims[c] == dim)
        )

    @property
    def morse_vector(self) -> tuple[int, ...]:
        """Numbers of critical cells in dimensions ``0, ..., dim K``."""
        v = [0] * (self.K.dimension + 1)
        for c in self.critical_cells():
            v[self.K.dims[c]] += 1
        return tuple(v)

    def find_cycle(self) -> list[int] | None:
        """A closed gradient path, if the matching is not acyclic."""
        K, cells = self.K, self.H.cells
        # directed graph on cells: s -> f (face, unless matched), f -> up[f]
        color: dict[int, int] = {}
        parent: dict[int, int] = {}

        def succ(x: int) -> list[int]:
            out = []
            if x in self.up:
                out.append(self.up[x])
            for f, _ in K.faces(x):
                if f in cells and self.down.get(x) != f:
                    out.append(f)
            return out

        for start in sorted(cells):
            if start in color:
                continue
            stack = [(start, iter(succ(start)))]
            color[start] = 1
            while stack:
                x, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    color[x] = 2
                    stack.pop()
                elif color.get(nxt) == 1:
                    cyc = [nxt]
                    y = x
                    while y != nxt:
                        cyc.append(y)
                        y = parent[y]
                    cyc.append(nxt)
                    return cyc[::-1]
                elif nxt not in color:
                    color[nxt] = 1
                    parent[nxt] = x
                    stack.append((nxt, iter(succ(nxt))))
        return None

    def can_add(self, face: int, coface: int) -> bool:
        """Whether adding ``(face, coface)`` is an elementary death: both cells
        critical, a covering pair, and the result still acyclic."""
        K = self.K
        f, c = K.id(face), K.id(coface)
        if not (self.is_critical(f) and self.is_critical(c)) or K.incidence(c, f) == 0:
            return False
        if f not in self.H or c not in self.H:
            return False
        return not closes_cycle(self.H, self.up, self.down, f, c)

    def add(self, face, coface) -> GradientField:
        return GradientField.from_pairs(self.H, list(self.pairs) + [(face, coface)])

    def remove(self, face, coface) -> GradientField:
        K = self.K
        p = (K.id(face), K.id(coface))
        return GradientField.from_pairs(self.H, [q for q in self.pairs if q != p])

    def describe(self) -> str:
        K = self.K
        ps = ", ".join(f"{K.name(a)}->{K.name(b)}" for a, b in sorted(self.pairs))
        return f"GradientField(morse_vector={self.morse_vector}, pairs=[{ps}])"


def iter_gradient_fields(H: SimplicialComplex | Poset):
    """Yield every gradient field on ``H`` (exponentially many in general)."""
    H = Poset.of(H)
    pairs = H.covering_pairs()
    up: dict[int, int] = {}
    down: dict[int, int] = {}

    def rec(start: int):
        yield GradientField(H, frozenset((f, c) for f, c in up.items()), dict(up), dict(down))
        for i in range(start, len(pairs)):
            f, c = pairs[i]
            if f in up or f in down or c in up or c in down:
                continue
            if closes_cycle(H, up, down, f, c):
                continue
            up[f], down[c] = c, f
            yield from rec(i + 1)
            del up[f], down[c]

    yield from rec(0)
