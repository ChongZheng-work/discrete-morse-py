"""The Morse complex of a gradient field and its homology."""

from __future__ import annotations

from collections import defaultdict

from .fields import GradientField
from .homology import HomologyGroup, chain_complex_homology


def morse_boundary(V: GradientField) -> dict[int, dict[int, int]]:
    """The Morse boundary ``d_V`` over ``Z``: for each critical cell ``σ``, the
    coefficients of ``d_V σ`` on the critical cells one dimension lower.

    The coefficient of ``α`` is the signed number of gradient paths
    ``σ = σ_0 → β_0 ↗ σ_1 → β_1 ↗ ... → α``. A downward step ``σ → β`` has
    weight ``[σ:β]`` and an upward step along a pair ``(β, τ)`` has weight
    ``-[τ:β]^{-1} = -[τ:β]``; a path's weight is the product (Forman's
    formula). Paths are summed by dynamic programming over the matched cells.
    """
    K, H = V.K, V.H
    memo: dict[int, dict[int, int]] = {}

    def flow(tau: int) -> dict[int, int]:
        if tau in memo:
            return memo[tau]
        out: dict[int, int] = defaultdict(int)
        partner = V.down.get(tau)
        for beta, s in K.faces(tau):
            if beta not in H or beta == partner:
                continue
            if V.is_critical(beta):
                out[beta] += s
            elif beta in V.up:  # matched upward with another cell of tau's dimension
                nxt = V.up[beta]
                w = -s * K.incidence(nxt, beta)  # s * (-[nxt:beta]); [.:.] = ±1
                for a, c in flow(nxt).items():
                    out[a] += w * c
            # beta matched downward: the path stops
        memo[tau] = {a: c for a, c in out.items() if c}
        return memo[tau]

    return {s: flow(s) for s in V.critical_cells() if K.dims[s] > 0} | {
        s: {} for s in V.critical_cells() if K.dims[s] == 0
    }


def morse_homology(V: GradientField, coefficients: str | int = "Z") -> list[HomologyGroup]:
    """Homology of the Morse complex of ``V`` (equal to that of ``K`` when
    ``V`` is a gradient field on the whole face poset)."""
    K = V.K
    d = K.dimension
    crit = {k: V.critical_cells(k) for k in range(d + 1)}
    pos = {c: i for k in crit for i, c in enumerate(crit[k])}
    bd = morse_boundary(V)
    mats: dict[int, dict[tuple[int, int], int]] = {}
    for k in range(1, d + 1):
        m: dict[tuple[int, int], int] = {}
        for s in crit[k]:
            for a, c in bd[s].items():
                m[(pos[a], pos[s])] = c
        mats[k] = m
    return chain_complex_homology([len(crit[k]) for k in range(d + 1)], mats, coefficients)
