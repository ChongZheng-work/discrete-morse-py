"""A small exact multivariate polynomial type with integer coefficients."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

Monomial = tuple[int, ...]


class Poly:
    """A polynomial in ``z_0, ..., z_{n-1}`` with integer coefficients.

    >>> z0, z1 = Poly.var(0, 2), Poly.var(1, 2)
    >>> p = (z0 * z1 + 2) ** 2
    >>> p
    z0^2*z1^2 + 4*z0*z1 + 4
    >>> p(1, 1)
    9
    """

    __slots__ = ("nvars", "terms")

    def __init__(self, terms: Mapping[Monomial, int] | None = None, nvars: int = 1):
        self.nvars = nvars
        self.terms: dict[Monomial, int] = {}
        for m, c in (terms or {}).items():
            if c:
                m = tuple(m) + (0,) * (nvars - len(m))
                if len(m) != nvars:
                    raise ValueError(f"monomial {m} has more than {nvars} variables")
                self.terms[m] = self.terms.get(m, 0) + c
        self.terms = {m: c for m, c in self.terms.items() if c}

    # -- constructors -----------------------------------------------------------
    @classmethod
    def const(cls, c: int, nvars: int) -> Poly:
        return cls({(0,) * nvars: c}, nvars)

    @classmethod
    def var(cls, i: int, nvars: int) -> Poly:
        return cls({tuple(1 if j == i else 0 for j in range(nvars)): 1}, nvars)

    @classmethod
    def monomial(cls, exponents: Sequence[int], coeff: int = 1) -> Poly:
        return cls({tuple(exponents): coeff}, len(exponents))

    @classmethod
    def from_counts(cls, counts: Mapping[Monomial, int], nvars: int) -> Poly:
        return cls(counts, nvars)

    # -- arithmetic -------------------------------------------------------------
    def _coerce(self, other) -> Poly:
        if isinstance(other, Poly):
            if other.nvars != self.nvars:
                n = max(self.nvars, other.nvars)
                return other.extend(n)
            return other
        if isinstance(other, int):
            return Poly.const(other, self.nvars)
        return NotImplemented  # type: ignore[return-value]

    def extend(self, nvars: int) -> Poly:
        return Poly({m + (0,) * (nvars - self.nvars): c for m, c in self.terms.items()}, nvars)

    def __add__(self, other) -> Poly:
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        a = self.extend(o.nvars) if o.nvars > self.nvars else self
        out = dict(a.terms)
        for m, c in o.terms.items():
            out[m] = out.get(m, 0) + c
        return Poly(out, a.nvars)

    __radd__ = __add__

    def __neg__(self) -> Poly:
        return Poly({m: -c for m, c in self.terms.items()}, self.nvars)

    def __sub__(self, other) -> Poly:
        return self + (-self._coerce(other))

    def __rsub__(self, other) -> Poly:
        return (-self) + other

    def __mul__(self, other) -> Poly:
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        a = self.extend(o.nvars) if o.nvars > self.nvars else self
        out: dict[Monomial, int] = defaultdict(int)
        for m1, c1 in a.terms.items():
            for m2, c2 in o.terms.items():
                out[tuple(x + y for x, y in zip(m1, m2, strict=True))] += c1 * c2
        return Poly(out, a.nvars)

    __rmul__ = __mul__

    def __pow__(self, k: int) -> Poly:
        out = Poly.const(1, self.nvars)
        base = self
        while k:
            if k & 1:
                out = out * base
            base = base * base
            k >>= 1
        return out

    def __eq__(self, other) -> bool:
        o = self._coerce(other)
        if o is NotImplemented:
            return NotImplemented
        n = max(self.nvars, o.nvars)
        return self.extend(n).terms == o.extend(n).terms

    def __hash__(self) -> int:
        return hash(frozenset(self.terms.items()))

    # -- evaluation and inspection ----------------------------------------------
    def __call__(self, *values):
        if len(values) == 1 and isinstance(values[0], (list, tuple)):
            values = tuple(values[0])
        if len(values) != self.nvars:
            raise ValueError(f"expected {self.nvars} values")
        total = 0
        for m, c in self.terms.items():
            t = c
            for v, e in zip(values, m, strict=True):
                if e:
                    t = t * v**e
            total = total + t
        return total

    def coefficient(self, exponents: Iterable[int]) -> int:
        m = tuple(exponents)
        return self.terms.get(m + (0,) * (self.nvars - len(m)), 0)

    def __getitem__(self, exponents: Iterable[int]) -> int:
        return self.coefficient(exponents)

    def __len__(self) -> int:
        return len(self.terms)

    def total_degree_distribution(self) -> dict[int, int]:
        """``{k: sum of coefficients of monomials of total degree k}``."""
        out: dict[int, int] = defaultdict(int)
        for m, c in self.terms.items():
            out[sum(m)] += c
        return dict(sorted(out.items()))

    def min_total_degree(self) -> int | None:
        return min((sum(m) for m in self.terms), default=None)

    def is_nonnegative(self) -> bool:
        return all(c > 0 for c in self.terms.values())

    def items(self):
        return sorted(self.terms.items(), key=lambda mc: (-sum(mc[0]), [-e for e in mc[0]]))

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for m, c in self.items():
            mono = "*".join((f"z{i}" if e == 1 else f"z{i}^{e}") for i, e in enumerate(m) if e)
            if not mono:
                s = str(abs(c))
            elif abs(c) == 1:
                s = mono
            else:
                s = f"{abs(c)}*{mono}"
            parts.append(("- " if c < 0 else "+ ") + s)
        out = " ".join(parts)
        return out[2:] if out.startswith("+ ") else "-" + out[1:]

    def to_sympy(self):  # pragma: no cover - optional dependency
        import sympy

        zs = sympy.symbols(f"z0:{self.nvars}")
        return sum(c * sympy.Mul(*[z**e for z, e in zip(zs, m, strict=True)]) for m, c in self.terms.items())


def univariate_det(matrix: list[list[list[int]]]) -> list[int]:
    """Determinant of a square matrix whose entries are univariate integer
    polynomials (coefficient lists, lowest degree first), by fraction-free
    Bareiss elimination."""
    n = len(matrix)
    if n == 0:
        return [1]
    A = [[list(e) for e in row] for row in matrix]

    def trim(p: list[int]) -> list[int]:
        while p and p[-1] == 0:
            p.pop()
        return p

    def mul(p: list[int], q: list[int]) -> list[int]:
        if not p or not q:
            return []
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if a:
                for j, b in enumerate(q):
                    out[i + j] += a * b
        return trim(out)

    def sub(p: list[int], q: list[int]) -> list[int]:
        out = [0] * max(len(p), len(q))
        for i, a in enumerate(p):
            out[i] += a
        for i, b in enumerate(q):
            out[i] -= b
        return trim(out)

    def exact_div(p: list[int], q: list[int]) -> list[int]:
        p = list(p)
        q = trim(list(q))
        if not p:
            return []
        out = [0] * (len(p) - len(q) + 1)
        for i in range(len(out) - 1, -1, -1):
            c, r = divmod(p[i + len(q) - 1], q[-1])
            if r:
                raise ArithmeticError("non-exact polynomial division")
            out[i] = c
            for j, b in enumerate(q):
                p[i + j] -= c * b
        if any(p):
            raise ArithmeticError("non-exact polynomial division")
        return trim(out)

    for row in A:
        for j in range(n):
            row[j] = trim(row[j])
    sign = 1
    prev = [1]
    for k in range(n - 1):
        if not A[k][k]:
            swap = next((i for i in range(k + 1, n) if A[i][k]), None)
            if swap is None:
                return []
            A[k], A[swap] = A[swap], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = exact_div(sub(mul(A[i][j], A[k][k]), mul(A[i][k], A[k][j])), prev)
        prev = A[k][k]
    det = A[n - 1][n - 1]
    return [sign * c for c in det]
