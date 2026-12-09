"""Random discrete Morse theory (Benedetti–Lutz) and greedy gradient fields.

These scale to complexes far beyond the reach of exact Morse ensemble
computations and give upper bounds on optimal Morse vectors.
"""

from __future__ import annotations

import random
from collections import Counter

from .complex import SimplicialComplex
from .fields import GradientField, Poset, closes_cycle


def random_discrete_morse(K: SimplicialComplex, seed: int | random.Random | None = None) -> GradientField:
    """One run of the Benedetti–Lutz random discrete Morse algorithm.

    Repeatedly perform a uniformly random elementary collapse (a free face
    together with its unique coface); when no collapse is possible, remove a
    uniformly random facet of top dimension, which becomes critical. The
    collapses form an acyclic matching whose critical cells are the removed
    facets.
    """
    rng = seed if isinstance(seed, random.Random) else random.Random(seed)
    alive = set(range(len(K)))
    n_cofaces = [len(K.cofaces(c)) for c in range(len(K))]
    pairs: list[tuple[int, int]] = []

    def free_pairs() -> list[tuple[int, int]]:
        out = []
        for c in alive:
            if n_cofaces[c] == 1:
                (co,) = [x for x, _ in K.cofaces(c) if x in alive]
                if n_cofaces[co] == 0:
                    out.append((c, co))
        return out

    def kill(c: int) -> None:
        alive.discard(c)
        for f, _ in K.faces(c):
            n_cofaces[f] -= 1

    free = free_pairs()
    while alive:
        free = [
            (f, c) for f, c in free if f in alive and c in alive and n_cofaces[f] == 1 and n_cofaces[c] == 0
        ]
        if not free:
            free = free_pairs()
        if free:
            f, c = free.pop(rng.randrange(len(free)))
            pairs.append((f, c))
            kill(c)
            kill(f)
            # faces of f and c may have become free
            for x, _ in K.faces(f) + K.faces(c):
                if x in alive and n_cofaces[x] == 1:
                    (co,) = [y for y, _ in K.cofaces(x) if y in alive]
                    if n_cofaces[co] == 0:
                        free.append((x, co))
        else:
            top = max(K.dims[c] for c in alive)
            candidates = [c for c in alive if K.dims[c] == top and n_cofaces[c] == 0]
            c = candidates[rng.randrange(len(candidates))]
            kill(c)
            for x, _ in K.faces(c):
                if x in alive and n_cofaces[x] == 1:
                    (co,) = [y for y, _ in K.cofaces(x) if y in alive]
                    if n_cofaces[co] == 0:
                        free.append((x, co))
    up = {f: c for f, c in pairs}
    down = {c: f for f, c in pairs}
    return GradientField(Poset(K), frozenset(pairs), up, down)


def discrete_morse_spectrum(K: SimplicialComplex, runs: int = 1000, seed: int | None = None) -> Counter:
    """How often each Morse vector occurs in ``runs`` random runs."""
    rng = random.Random(seed)
    return Counter(random_discrete_morse(K, rng).morse_vector for _ in range(runs))


def greedy_gradient_field(K: SimplicialComplex, order: str = "lex", seed: int | None = None) -> GradientField:
    """A greedy acyclic matching: scan covering pairs (top dimension first) and
    add each pair whose cells are free and which keeps the matching acyclic."""
    H = Poset(K)
    pairs = H.covering_pairs()
    if order == "random":
        random.Random(seed).shuffle(pairs)
    pairs.sort(key=lambda p: -K.dims[p[1]])
    up: dict[int, int] = {}
    down: dict[int, int] = {}
    for f, c in pairs:
        if f in up or f in down or c in up or c in down:
            continue
        if not closes_cycle(H, up, down, f, c):
            up[f], down[c] = c, f
    return GradientField(H, frozenset(up.items()), up, down)
