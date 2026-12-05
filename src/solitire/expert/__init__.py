"""Expert guidance, trajectory optimisation and reference library.

The package re-exports the shared types, the classical ZEM/ZEV guidance, the
PDG optimiser and the on-disk trajectory library.  Optional solver dependencies
(CasADi / acados) stay lazy inside :func:`solve_pdg`, so importing this package
works on the default dependency set.
"""

from __future__ import annotations

from .library import ExpertLibrary, ExpertReference, LibraryCondition, generate_library
from .pdg import PDGConfig, PDGResult, solve_pdg
from .types import ExpertSample, ExpertTrajectory, GuidanceCommand, GuidancePolicy
from .zemzev import ZEMZEVConfig, ZEMZEVGuidance

__all__ = [
    "ExpertLibrary",
    "ExpertReference",
    "ExpertSample",
    "ExpertTrajectory",
    "GuidanceCommand",
    "GuidancePolicy",
    "LibraryCondition",
    "PDGConfig",
    "PDGResult",
    "ZEMZEVConfig",
    "ZEMZEVGuidance",
    "generate_library",
    "solve_pdg",
]
