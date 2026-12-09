"""Exhaustive enumeration vs the cycle-deletion recurrence.

python benchmarks/ensemble_benchmark.py          # quick cases
python benchmarks/ensemble_benchmark.py --full   # adds RP^2 enumeration (~10 min)
"""

from __future__ import annotations

import argparse
import platform
import time

from discrete_morse import RecursiveEnsemble, enumerate_ensemble, examples


def run(name, K, enumerate_too=True):
    t = time.perf_counter()
    R = RecursiveEnsemble()
    me = R(K)
    t_rec = time.perf_counter() - t
    t_enum = None
    if enumerate_too:
        t = time.perf_counter()
        assert enumerate_ensemble(K) == me
        t_enum = time.perf_counter() - t
    n = me(*[1] * (K.dimension + 1))
    enum = f"{t_enum:.2f} s" if t_enum is not None else "–"
    speed = f"{t_enum / t_rec:.0f}×" if t_enum is not None else "–"
    print(f"| {name} | {K.f_vector} | {n:,} | {enum} | {t_rec:.2f} s | {speed} |", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    print(f"Python {platform.python_version()} on {platform.machine()}\n")
    print("| complex | f-vector | gradient fields | enumeration | recurrence | speed-up |")
    print("|---|---|---|---|---|---|")
    run("fan of 5 triangles", examples.fan(5))
    run("Möbius strip (5 vertices)", examples.moebius_strip())
    run("2-sphere (tetrahedron)", examples.sphere(2))
    run("octahedron", examples.octahedron())
    run("RP² (6 vertices)", examples.projective_plane(), enumerate_too=args.full)


if __name__ == "__main__":
    main()
