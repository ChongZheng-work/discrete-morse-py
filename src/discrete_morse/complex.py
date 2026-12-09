"""Finite abstract simplicial complexes and their face posets."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from itertools import combinations

Simplex = tuple[int, ...]


def _sort_labels(labels: Iterable[Hashable]) -> list[Hashable]:
    labels = list(dict.fromkeys(labels))
    try:
        return sorted(labels)  # type: ignore[type-var]
    except TypeError:
        return sorted(labels, key=repr)


class SimplicialComplex:
    """A finite abstract simplicial complex, given by its facets.

    Vertices may be any hashable labels; internally they are numbered
    ``0, ..., n-1`` in sorted label order and a simplex is a sorted tuple of
    vertex numbers. Every simplex gets an integer id; ids are ordered by
    dimension, then lexicographically, so faces always come before cofaces.

    Orientation: a simplex ``(v_0 < ... < v_k)`` is oriented by its vertex
    order, and the incidence number of its ``i``-th facet (``v_i`` removed)
    is ``(-1)**i``.

    >>> K = SimplicialComplex([[1, 2, 3], [3, 4]])
    >>> K.f_vector
    (4, 4, 1)
    >>> K.euler_characteristic
    1
    """

    def __init__(self, facets: Iterable[Iterable[Hashable]]):
        facet_list = [list(dict.fromkeys(f)) for f in facets]
        facet_list = [f for f in facet_list if f]
        self.labels: list[Hashable] = _sort_labels(v for f in facet_list for v in f)
        self._vertex_index = {v: i for i, v in enumerate(self.labels)}
        simplices: set[Simplex] = set()
        for f in facet_list:
            idx = tuple(sorted(self._vertex_index[v] for v in f))
            for k in range(1, len(idx) + 1):
                simplices.update(combinations(idx, k))
        self.simplices: list[Simplex] = sorted(simplices, key=lambda s: (len(s), s))
        self.index: dict[Simplex, int] = {s: i for i, s in enumerate(self.simplices)}
        self.dims: list[int] = [len(s) - 1 for s in self.simplices]
        n = len(self.simplices)
        self._faces: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        self._cofaces: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for c, s in enumerate(self.simplices):
            if len(s) == 1:
                continue
            for i in range(len(s)):
                f = self.index[s[:i] + s[i + 1 :]]
                sign = -1 if i % 2 else 1
                self._faces[c].append((f, sign))
                self._cofaces[f].append((c, sign))

    # -- basic data -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.simplices)

    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self.simplices)))

    def __contains__(self, simplex: Iterable[Hashable]) -> bool:
        try:
            self.id(simplex)
        except KeyError:
            return False
        return True

    def __repr__(self) -> str:
        return f"SimplicialComplex(f_vector={self.f_vector})"

    @property
    def dimension(self) -> int:
        return max(self.dims) if self.dims else -1

    @property
    def f_vector(self) -> tuple[int, ...]:
        f = [0] * (self.dimension + 1)
        for d in self.dims:
            f[d] += 1
        return tuple(f)

    @property
    def euler_characteristic(self) -> int:
        return sum((-1) ** d * n for d, n in enumerate(self.f_vector))

    @property
    def facets(self) -> list[int]:
        return [c for c in self if not self._cofaces[c]]

    def cells(self, dim: int | None = None) -> list[int]:
        """Ids of all simplices, or of those of the given dimension."""
        if dim is None:
            return list(range(len(self.simplices)))
        return [c for c, d in enumerate(self.dims) if d == dim]

    def faces(self, cell: int) -> list[tuple[int, int]]:
        """Codimension-one faces of a cell as ``(face_id, incidence)``."""
        return self._faces[cell]

    def cofaces(self, cell: int) -> list[tuple[int, int]]:
        """Codimension-one cofaces of a cell as ``(coface_id, incidence)``."""
        return self._cofaces[cell]

    def incidence(self, cell: int, face: int) -> int:
        for f, s in self._faces[cell]:
            if f == face:
                return s
        return 0

    def covering_pairs(self) -> list[tuple[int, int]]:
        """All pairs ``(face, coface)`` of the Hasse diagram."""
        return [(f, c) for c in self for f, _ in self._faces[c]]

    # -- labels -----------------------------------------------------------------
    def id(self, simplex: Iterable[Hashable] | int) -> int:
        """The id of a simplex given by its vertex labels (or an id)."""
        if isinstance(simplex, int) and not isinstance(simplex, bool):
            if 0 <= simplex < len(self.simplices):
                return simplex
            raise KeyError(simplex)
        if isinstance(simplex, str) and all(len(str(v)) == 1 for v in self.labels):
            simplex = [self._label_from_char(ch) for ch in simplex]
        key = tuple(sorted(self._vertex_index[v] for v in simplex))  # type: ignore[union-attr]
        return self.index[key]

    def _label_from_char(self, ch: str) -> Hashable:
        for v in self.labels:
            if str(v) == ch:
                return v
        raise KeyError(ch)

    def vertices_of(self, cell: int) -> tuple[Hashable, ...]:
        return tuple(self.labels[i] for i in self.simplices[cell])

    def name(self, cell: int) -> str:
        """Compact name: ``"123"`` for single-character labels, else ``"(a,b,c)"``."""
        vs = [str(v) for v in self.vertices_of(cell)]
        if all(len(v) == 1 for v in vs):
            return "".join(vs)
        return "(" + ",".join(vs) + ")"

    # -- constructions ----------------------------------------------------------
    def facet_labels(self) -> list[tuple[Hashable, ...]]:
        return [self.vertices_of(c) for c in self.facets]

    def add(self, *simplices: Iterable[Hashable]) -> SimplicialComplex:
        """A new complex with the given simplices (and their faces) added."""
        return SimplicialComplex(self.facet_labels() + [tuple(s) for s in simplices])

    def remove(self, *simplices: Iterable[Hashable] | int) -> SimplicialComplex:
        """A new complex without the given simplices and all their cofaces."""
        drop = {self.id(s) for s in simplices}
        stack = list(drop)
        while stack:
            c = stack.pop()
            for co, _ in self._cofaces[c]:
                if co not in drop:
                    drop.add(co)
                    stack.append(co)
        keep = [self.vertices_of(c) for c in self if c not in drop]
        # keep every remaining simplex explicitly, so faces of removed cells survive
        return SimplicialComplex(keep)

    def skeleton(self, k: int) -> SimplicialComplex:
        return SimplicialComplex([self.vertices_of(c) for c in self if self.dims[c] <= k])

    def boundary_matrix(self, k: int) -> tuple[list[int], list[int], dict[tuple[int, int], int]]:
        """The boundary map ``C_k -> C_{k-1}`` as ``(rows, cols, entries)``:
        rows are the ``(k-1)``-cells, columns the ``k``-cells, and ``entries`` a
        sparse dict ``{(row_position, col_position): incidence}``."""
        rows, cols = self.cells(k - 1), self.cells(k)
        rpos = {c: i for i, c in enumerate(rows)}
        entries = {}
        for j, c in enumerate(cols):
            for f, s in self._faces[c]:
                entries[(rpos[f], j)] = s
        return rows, cols, entries
