from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from typing import Iterable, Optional, Sequence, Tuple

from .geometry import DetectorPlate


# --- Optional style helper (does not hard-require scienceplots) ---
def apply_science_style() -> None:
    """
    Apply a nicer plotting style if `scienceplots` is installed.

    Safe to call even if scienceplots isn't installed.
    """
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science"])
    except Exception:
        # Fallback: keep matplotlib defaults
        pass


# ---------------------------
# Generic contour plotting
# ---------------------------
class ContourPlotter:
    """
    Helper to create a grid of contour plots.

    Notes
    -----
    - This class is matplotlib-only; it doesn't assume any backend.
    - Use `apply_science_style()` in your script if you want the science style.
    """

    def __init__(self, rows: int, cols: int, *, sharex: bool = True, sharey: bool = True):
        self.rows = rows
        self.cols = cols
        self.fig, self.axes = plt.subplots(rows, cols, sharex="all" if sharex else False, sharey="all" if sharey else False)

        # Normalize axes shape so subplot indexing is predictable
        if rows == 1 and cols == 1:
            self.axes = np.array([[self.axes]])
        elif rows == 1:
            self.axes = np.array([self.axes])
        elif cols == 1:
            self.axes = np.array([[ax] for ax in self.axes])

    def plot(
        self,
        x: np.ndarray,
        y: np.ndarray,
        data: np.ndarray,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        subplot: Tuple[int, int] = (1, 1),
        cbar_min: Optional[float] = None,
        cbar_max: Optional[float] = None,
        levels: int = 10,
        cmap: str = "viridis",
    ) -> None:
        ax = self.axes[subplot[0] - 1, subplot[1] - 1]
        X, Y = np.meshgrid(x, y)
        contours_filled = ax.contourf(X, Y, data, levels=levels, cmap=cmap, vmin=cbar_min, vmax=cbar_max)
        cbar = plt.colorbar(contours_filled, ax=ax)
        cbar.set_label("Value")
        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_aspect("equal")

    def show(self) -> None:
        self.fig.tight_layout()
        plt.show()


# ---------------------------
# Surface plate plots
# ---------------------------
def plot_plate_variable(surface_plate) -> None:
    """
    Plot surface node electron counts and heights (requires surface_plate fields used in your code).

    Expects:
      surface_plate.x_min, x_max, y_min, y_max
      surface_plate.num_nodes_x, num_nodes_y
      surface_plate.nodes (2D) with node.num_electrons and node.height
      surface_plate.heights acceptable too (but this matches your original logic)
    """
    plotter = ContourPlotter(2, 2)

    x = np.linspace(surface_plate.x_min, surface_plate.x_max, surface_plate.num_nodes_x)
    y = np.linspace(surface_plate.y_min, surface_plate.y_max, surface_plate.num_nodes_y)

    ne = []
    h = []
    for row in surface_plate.nodes:
        for node in row:
            ne.append(node.num_electrons)
            h.append(node.height)

    ne = np.reshape(np.array(ne, dtype=float), (surface_plate.num_nodes_y, surface_plate.num_nodes_x))
    h = np.reshape(np.array(h, dtype=float), (surface_plate.num_nodes_y, surface_plate.num_nodes_x))

    plotter.plot(x, y, ne, x_label="x (mm)", y_label="y (mm)", title="Number of electrons", subplot=(1, 1))
    plotter.plot(x, y, h, x_label="x (mm)", y_label="y (mm)", title="Surface profile", subplot=(1, 2))
    plotter.show()


def plot_grads(surface_plate) -> None:
    """
    Plot grad_x, grad_y and nsx, nsy.

    Expects:
      surface_plate.gradient_x, gradient_y, nsx, nsy
      surface_plate.x_min, x_max, y_min, y_max
      surface_plate.num_nodes_x, num_nodes_y
    """
    grad_x = np.array(surface_plate.gradient_x, dtype=float)
    grad_y = np.array(surface_plate.gradient_y, dtype=float)
    nsx = np.array(surface_plate.nsx, dtype=float)
    nsy = np.array(surface_plate.nsy, dtype=float)

    grad_x = grad_x.reshape((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
    grad_y = grad_y.reshape((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
    nsx = nsx.reshape((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
    nsy = nsy.reshape((surface_plate.num_nodes_y, surface_plate.num_nodes_x))

    x = np.linspace(surface_plate.x_min, surface_plate.x_max, surface_plate.num_nodes_x)
    y = np.linspace(surface_plate.y_min, surface_plate.y_max, surface_plate.num_nodes_y)

    plotter = ContourPlotter(2, 2)

    plotter.plot(x, y, grad_x, title="grad_x", x_label="x (mm)", y_label="y (mm)", subplot=(1, 1))
    plotter.plot(x, y, grad_y, title="grad_y", x_label="x (mm)", y_label="y (mm)", subplot=(1, 2))
    plotter.plot(x, y, nsx, title="nsx", x_label="x (mm)", y_label="y (mm)", subplot=(2, 1))
    plotter.plot(x, y, nsy, title="nsy", x_label="x (mm)", y_label="y (mm)", subplot=(2, 2))

    plotter.show()


def plot_schematic(surface_plate, detector_plates: Sequence[DetectorPlate], electron_source) -> None:
    """
    Plot a 3D schematic: surface + multiple detector plates + electron source.

    Expects:
      surface_plate.x_min/x_max/y_min/y_max/num_nodes_x/num_nodes_y/heights
      electron_source.position (3,)
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Surface
    x = np.linspace(surface_plate.x_min, surface_plate.x_max, surface_plate.num_nodes_x)
    y = np.linspace(surface_plate.y_min, surface_plate.y_max, surface_plate.num_nodes_y)
    grid_x, grid_y = np.meshgrid(x, y)

    z = np.array(surface_plate.heights, dtype=float).reshape((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
    ax.plot_surface(grid_x, grid_y, z, zorder=0)

    ax.view_init(elev=45, azim=-45)

    element_colors = ["r", "b", "g", "y"]
    for idx, plate in enumerate(detector_plates):
        color = element_colors[idx % len(element_colors)]
        for element in plate.elements:
            xs = [element.node1.x, element.node2.x, element.node3.x]
            ys = [element.node1.y, element.node2.y, element.node3.y]
            zs = [element.node1.z, element.node2.z, element.node3.z]
            ax.plot_trisurf(xs, ys, zs, color=color, zorder=10, alpha=0.9)

    # Electron source
    ax.scatter(
        electron_source.position[0],
        electron_source.position[1],
        electron_source.position[2],
        color="k",
        s=40,
        label="Electron source",
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Schematic of the system")
    ax.set_box_aspect([1, 1, 1])

    fig.tight_layout()
    plt.show()


# ---------------------------
# Detector plate plots (the ones you asked to add)
# ---------------------------
def plot_detector_3d(detector_plate: DetectorPlate, *, show: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a detector plate mesh in 3D.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    for element in detector_plate.elements:
        xs = [node.x for node in element.nodes]
        ys = [node.y for node in element.nodes]
        zs = [node.z for node in element.nodes]
        ax.plot_trisurf(xs, ys, zs, alpha=0.9)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Detector plate (3D)")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_detector_2d(detector_plate: DetectorPlate, *, show: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot detector nodes/elements in the XY plane.
    """
    fig, ax = plt.subplots()

    # Nodes
    for node in detector_plate.nodes:
        ax.scatter(node.x, node.y, s=8)

    # Element edges
    for element in detector_plate.elements:
        xs = [node.x for node in element.nodes] + [element.nodes[0].x]
        ys = [node.y for node in element.nodes] + [element.nodes[0].y]
        ax.plot(xs, ys, linewidth=0.8)

    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Detector plate (2D)")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_detector_centroids(detector_plate: DetectorPlate, *, show: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot element centroids in 3D.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    C = np.array([e.centroid for e in detector_plate.elements], dtype=float)
    ax.scatter(C[:, 0], C[:, 1], C[:, 2], s=10)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Detector element centroids")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_detector_electrons(detector_plate: DetectorPlate, *, show: bool = True) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot detector elements colored by element.num_electrons.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    num_e = np.array([element.num_electrons for element in detector_plate.elements], dtype=float)
    if num_e.size == 0:
        raise ValueError("Detector plate has no elements.")

    norm = plt.Normalize(num_e.min(), num_e.max())
    colors = cm.viridis(norm(num_e))

    for element, color in zip(detector_plate.elements, colors):
        xs = [node.x for node in element.nodes]
        ys = [node.y for node in element.nodes]
        zs = [node.z for node in element.nodes]
        ax.plot_trisurf(xs, ys, zs, color=color, zorder=10)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Number of electrons on the detector plate")

    sm = cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Number of electrons")

    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
