"""
bse_recon
=========

Backscattered-electron (BSE) based surface reconstruction and detector-geometry
utilities for EB-PBF systems.

This package provides:
- Detector geometry handling and transformation
- Surface plate representations
- Physics-based BSE intensity and gradient calculations
- Surface reconstruction solvers
- Visualization helpers
"""

from .geometry import (
    Node,
    Element,
    DetectorPlate,
    detector_from_inp,
)

from .plotting import (
    apply_science_style,
    ContourPlotter,
    plot_plate_variable,
    plot_grads,
    plot_schematic,
    plot_detector_3d,
    plot_detector_2d,
    plot_detector_centroids,
    plot_detector_electrons,
)

from .physics import (
    ElectronSource,
    Alloy
)

__all__ = [
    # Geometry
    "Node",
    "Element",
    "DetectorPlate",
    "detector_from_inp",

    # Plotting
    "apply_science_style",
    "ContourPlotter",
    "plot_plate_variable",
    "plot_grads",
    "plot_schematic",
    "plot_detector_3d",
    "plot_detector_2d",
    "plot_detector_centroids",
    "plot_detector_electrons",

    # Physics
    "ElectronSource",
    "Alloy",
]