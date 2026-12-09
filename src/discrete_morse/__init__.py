"""discrete_morse: computational discrete Morse theory."""

from . import examples
from .complex import SimplicialComplex
from .ensemble import (
    RecursiveEnsemble,
    attachment,
    chari_joswig_f_vector,
    cycle_correction,
    cycle_recurrence,
    enumerate_ensemble,
    failed_deaths,
    graph_ensemble,
    morse_ensemble,
    optimal_morse_vectors,
    recursive_ensemble,
)
from .fields import GradientField, Poset, iter_gradient_fields
from .homology import HomologyGroup, betti_numbers, homology
from .morse_complex import morse_boundary, morse_homology
from .poly import Poly
from .random_morse import discrete_morse_spectrum, greedy_gradient_field, random_discrete_morse
from .theta import OddTheta, cycles_through, find_odd_theta, has_odd_theta, incidence_graph

__version__ = "0.1.0"

__all__ = [
    "RecursiveEnsemble",
    "attachment",
    "chari_joswig_f_vector",
    "cycle_correction",
    "cycle_recurrence",
    "discrete_morse_spectrum",
    "enumerate_ensemble",
    "examples",
    "failed_deaths",
    "graph_ensemble",
    "greedy_gradient_field",
    "morse_ensemble",
    "optimal_morse_vectors",
    "random_discrete_morse",
    "recursive_ensemble",
    "GradientField",
    "HomologyGroup",
    "OddTheta",
    "Poly",
    "Poset",
    "SimplicialComplex",
    "betti_numbers",
    "cycles_through",
    "find_odd_theta",
    "has_odd_theta",
    "homology",
    "incidence_graph",
    "iter_gradient_fields",
    "morse_boundary",
    "morse_homology",
]
