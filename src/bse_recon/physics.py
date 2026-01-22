from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Sequence
import numpy as np
import numpy as np
from numpy.linalg import norm as norm
from functools import lru_cache
import scipy
import pylops

# Define constants
E_CHARGE = 1.60217662e-19  # electron charge in Coulombs
B = 0.89  # Constant for back scatter coefficient calculation


@dataclass(frozen=True)
class Alloy:
    """
    Alloy composition defined by atomic numbers and mass (or atomic) fractions.

    Parameters
    ----------
    elements : list of (int, float)
        List of (atomic_number, fraction) tuples.
        Fractions should sum to ~1.0.

    Example
    -------
    # >>> Ti64 = Alloy(elements=[(22, 0.90), (13, 0.06), (4, 0.04)])  # Ti-6Al-4V
    """
    elements: List[Tuple[int, float]]

    def atomic_numbers(self) -> np.ndarray:
        """Return atomic numbers as a NumPy array."""
        return np.array([Z for Z, _ in self.elements], dtype=int)

    def fractions(self) -> np.ndarray:
        """Return element fractions as a NumPy array."""
        return np.array([f for _, f in self.elements], dtype=float)

    def validate(self, *, tol: float = 1e-6) -> None:
        """
        Validate that fractions sum to unity within tolerance.
        """
        s = self.fractions().sum()
        if not np.isclose(s, 1.0, atol=tol):
            raise ValueError(f"Alloy fractions must sum to 1.0 (got {s})")

TI64 = Alloy([
    (22, 0.90),  # Ti
    (13, 0.06),  # Al
    (23, 0.04),  # V
])

@dataclass
class ElectronSource:
    """
    Electron beam source definition.

    Parameters
    ----------
    position : (3,) sequence of float
        Electron source position [x, y, z] in the same length units as the geometry.
    voltage : float
        Accelerating voltage [V].
    current : float
        Beam current [A].
    dwell_time : float
        Dwell time per pixel [s].
    transimpedance : float
        Detector transimpedance gain [V/A].
    """
    position: Sequence[float]
    voltage: float
    current: float
    dwell_time: float
    transimpedance: float

    def __post_init__(self):
        # Ensure position is a NumPy array of shape (3,)
        self.position = np.asarray(self.position, dtype=float)
        if self.position.shape != (3,):
            raise ValueError("ElectronSource.position must be a 3-element vector")

    @property
    def N0(self) -> float:
        """
        Number of primary electrons per dwell.

        Returns
        -------
        float
            N0 = (current × dwell_time) / e
        """
        return (self.current * self.dwell_time) / E_CHARGE


# Define grid for plate being measured
class SurfacePlateGrid:
    def __init__(self, num_x, num_y, x_min, x_max, y_min, y_max):
        """
        Initialize a surface plate grid with specified dimensions and extents.
        Args:
            num_x: Number of nodes in the x-direction.
            num_y: Number of nodes in the y-direction.
            x_min: Minimum x-coordinate of the grid.
            x_max: Maximum x-coordinate of the grid.
            y_min: Minimum y-coordinate of the grid.
            y_max: Maximum y-coordinate of the grid.
        """
        self.keyence = np.zeros((num_y, num_x))
        self.num_nodes_x = num_x
        self.num_nodes_y = num_y
        self.spacing_x = (x_max - x_min) / num_x
        self.spacing_y = (y_max - y_min) / num_y
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        # Grid and gradients
        self.heights = np.zeros((num_y, num_x))
        # Create a grid of nodes
        self.x_grid, self.y_grid = np.meshgrid(np.linspace(x_min, x_max, num_x), np.linspace(y_min, y_max, num_y))
        self.gradient_x = np.zeros((num_y, num_x))
        self.gradient_y = np.zeros((num_y, num_x))
        self.surface_normal = np.zeros((num_y, num_x, 3))
        # Angles wrt to detectors and electron source
        self.theta = []
        self.alpha = []
        self.beta = []
        self.dot_product = []
        # Simulated Gradients
        self.Mx = np.zeros((num_y, num_x))
        self.My = np.zeros((num_y, num_x))
        self.nsx = np.zeros((num_y, num_x))
        self.nsy = np.zeros((num_y, num_x))

    # Set height of nodes using a function
    def set_heights(self, magnitude, frequency=2):
        """
        Set the heights of the nodes in the grid using a function (e.g., a paraboloid).

        Args:
            magnitude: Scalar value to scale the function height by.
            frequency: Frequency of the sine wave.
        """
        if magnitude > 0:
            self.heights = magnitude/2 * (np.sin(self.x_grid*frequency + np.pi/2) + np.sin(self.y_grid*frequency + np.pi/2))
            # create a triangular wave function
            # A = magnitude
            # P = 4
            # self.heights = (A/P) * (P - abs(self.x_grid % (2 * P) - P)) - (A / 2)
            # reduce heights to zero over 5 pixels from the edge smoothly
            ntap = int(0.15 * self.num_nodes_x)
            nt = self.num_nodes_y
            nmask = self.num_nodes_x
            taper = pylops.utils.tapers.taper2d(nt, nmask, ntap, tapertype='cosine')
            self.heights *= (taper * taper.T)

        else:
            self.heights = np.zeros((self.num_nodes_y, self.num_nodes_x))

    # Function to calculate surface normal at a node on the surface plate
    def calc_surface_normal(self):
        """
            Calculate the gradients of the node heights in a regular grid using finite differences.

            Args:
                grid: A SurfacePlateGrid object with nodes arranged in a regular grid.
            """
        num_x = self.num_nodes_x
        num_y = self.num_nodes_y
        dx = self.spacing_x
        dy = self.spacing_y

        # Calculate the gradients of the node heights in the x and y directions
        for i in range(num_y):
            for j in range(num_x):
                # Calculate the x-gradient
                if j == 0:
                    self.gradient_x[i, j] = (self.heights[i, j + 1] - self.heights[i, j]) / dx
                elif j == num_x - 1:
                    self.gradient_x[i, j] = (self.heights[i, j] - self.heights[i, j - 1]) / dx
                else:
                    self.gradient_x[i, j] = (self.heights[i, j + 1] - self.heights[i, j - 1]) / (2 * dx)

                # Calculate the y-gradient
                if i == 0:
                    self.gradient_y[i, j] = (self.heights[i + 1, j] - self.heights[i, j]) / dy
                elif i == num_y - 1:
                    self.gradient_y[i, j] = (self.heights[i, j] - self.heights[i - 1, j]) / dy
                else:
                    self.gradient_y[i, j] = (self.heights[i + 1, j] - self.heights[i - 1, j]) / (2 * dy)
                # Save the surface normal as a unit vector

                self.surface_normal[i, j] = np.array([self.gradient_x[i, j], self.gradient_y[i, j], 1])


@lru_cache(maxsize=128)
# Back scatter coefficient as a function of theta and atomic number
def back_scatter_coefficient(Z: int) -> float:
    """
    Empirical normal-incidence backscatter coefficient for atomic number Z.
    """
    return (
        -0.0254
        + 0.016 * Z
        - 1.86e-4 * Z**2
        + 8.3e-7 * Z**3
    )


def alloy_backscatter_eta0(alloy: Alloy = TI64) -> float:
    """
    Effective normal-incidence backscatter coefficient for an alloy.
    """
    Z = alloy.atomic_numbers()
    f = alloy.fractions()
    eta0 = np.sum([back_scatter_coefficient(z) for z in Z] * f)
    return float(eta0)


# Averaged back scatter coefficient as for an alloy - Ti6Al4V
def averaged_back_scatter_coefficient(cos_theta: np.ndarray, alloy: Alloy = TI64) -> np.ndarray:
    """
    Angle-dependent averaged backscatter coefficient for an alloy.

    Parameters
    ----------
    cos_theta : ndarray
        Cosine of incidence angle.
    alloy : Alloy
        Material composition.

    Returns
    -------
    ndarray
        Backscatter coefficient.
    """
    theta = np.arccos(cos_theta)
    eta0 = alloy_backscatter_eta0(alloy)
    return B * (eta0 / B) ** theta


def cosine_between(v1, v2, axis=-1):
    """
    Calculate the dot product (cosine of angle) between two sets of vectors v1 and v2.
    """
    dot = np.einsum('...i,...i->...', v1, v2)
    norm1 = np.linalg.norm(v1, axis=axis)
    norm2 = np.linalg.norm(v2, axis=axis)
    cos_angle = np.clip(dot / (norm1 * norm2), -1.0, 1.0)
    return cos_angle  # in radians # Clip to avoid numerical errors


def np_calc_angles(electron_source, detector_plate, surface_plate):
    """
    Calculate angles theta, alpha, beta, and dot product for all nodes and detector elements.
    :param electron_source:
    :param detector_plate:
    :param surface_plate:
    :return:
    theta, alpha, beta, dot_product: ndarrays of shape (num_y, num_x, num_elements)
    """
    num_elements = len(detector_plate.elements)
    num_x, num_y = surface_plate.num_nodes_x, surface_plate.num_nodes_y

    # Initialize arrays to store results
    theta = np.zeros((num_y, num_x, num_elements), dtype=np.float32)
    alpha = np.zeros((num_y, num_x, num_elements), dtype=np.float32)
    beta = np.zeros((num_y, num_x, num_elements), dtype=np.float32)
    dot_product = np.zeros((num_y, num_x, num_elements), dtype=np.float32)

    # Extract surface data
    x_grid, y_grid, heights = surface_plate.x_grid, surface_plate.y_grid, surface_plate.heights
    surface_normals = surface_plate.surface_normal
    node_positions = np.stack([x_grid, y_grid, heights], axis=-1)

    # Vector from electron source to node
    vector_pe = node_positions - electron_source.position

    for idx, element in enumerate(detector_plate.elements):
        # Vector from node to detector centroid
        vector_d = element.centroid - node_positions
        vector_d = vector_d / vector_d[..., 2, np.newaxis]  # Normalize by z-component
        # Angle between source vector and surface normal
        theta[:, :, idx] = cosine_between(vector_pe, surface_normals)

        # Angle between detector vector and surface normal
        alpha[:, :, idx] = cosine_between(vector_d, surface_normals)

        # Reflection vector of source
        dot_ns_pe = np.einsum('ijk,ijk->ij', vector_pe, surface_normals)
        vector_pe_reflected = vector_pe - 2 * dot_ns_pe[..., np.newaxis] * surface_normals

        # Angle between reflected vector and detector vector
        beta[:, :, idx] = cosine_between(vector_pe_reflected, vector_d)

        # Dot product (cosine-weighted)
        norm_ns = np.linalg.norm(surface_normals, axis=-1)
        dot_product[:, :, idx] = np.einsum('ijk,ijk->ij', vector_d, surface_normals)
    return theta, alpha, beta, dot_product


# Scattering function
def scattering_function(theta, alpha, beta):
    # Calculate the scattering function
    averaged_bsc_theta = averaged_back_scatter_coefficient(theta).astype(np.float64)
    averaged_bsc_0 = averaged_back_scatter_coefficient(np.array([0])).astype(np.float64)
    # calibration function
    theta = np.arccos(theta)
    k = theta / np.deg2rad(13)
    C_theta = 1.01 - 4.06 * theta + 1.36e-5 * theta ** 2 - 1.71e-6 * theta ** 3
    cos_beta = beta
    # remove negative values from cos_beta
    cos_beta = np.where(cos_beta < 0, 0, cos_beta)
    # cos_alpha = np.where(cos_alpha < 0, 0, cos_alpha)
    cos_alpha = alpha
    # print(cos_alpha.shape, averaged_bsc_theta.shape)
    # calculate term2
    term1 = averaged_bsc_0 * cos_alpha
    term2 = (((averaged_bsc_theta - averaged_bsc_0) * (k + 1) * np.sign(cos_beta) * (np.abs(cos_beta)) ** k) / (C_theta * 2))

    term1 = np.where(term1 < 0, 0, term1)
    g_BSE = (1 / np.pi) * (term1).astype(np.float64)
    # return magnitude of g_BSE
    return g_BSE


def solid_angle(detector_plate, surface_plate):
    # Solid angle subtended by the detector plate at the node
    num_elements = len(detector_plate.elements)
    num_x, num_y = surface_plate.num_nodes_x, surface_plate.num_nodes_y

    # Initialize solid angles array
    solid_angles = np.zeros((num_y, num_x, num_elements), dtype=np.float16)

    # Precompute node positions
    node_positions = np.stack([surface_plate.x_grid, surface_plate.y_grid, surface_plate.heights], axis=-1, dtype=np.float64)

    # Prepare detector element vertex arrays
    # detector_positions: shape (num_elements, 3, 3) — 3 vertices per triangle
    detector_positions = np.zeros((num_elements, 3, 3), dtype=np.float16)
    for i, elem in enumerate(detector_plate.elements):
        detector_positions[i, 0, :] = elem.node1.position
        detector_positions[i, 1, :] = elem.node2.position
        detector_positions[i, 2, :] = elem.node3.position

    # Broadcast node_positions to match detector shape
    # node_positions: (num_y, num_x, 1, 3)
    node_positions = node_positions[:, :, None, :]

    # v1 = d1 - p, etc. → shape: (num_y, num_x, num_elements, 3)
    v1 = detector_positions[None, None, :, 0, :] - node_positions
    v2 = detector_positions[None, None, :, 1, :] - node_positions
    v3 = detector_positions[None, None, :, 2, :] - node_positions

    # Norms
    norm1 = np.linalg.norm(v1, axis=-1)
    norm2 = np.linalg.norm(v2, axis=-1)
    norm3 = np.linalg.norm(v3, axis=-1)

    # Cross product: v2 × v3
    cross_v2v3 = np.cross(v2, v3, axis=-1)

    # Numerator: v1 · (v2 × v3)
    numerator = np.einsum('...i,...i->...', v1, cross_v2v3)

    # Dot products
    dot12 = np.einsum('...i,...i->...', v1, v2)
    dot13 = np.einsum('...i,...i->...', v1, v3)
    dot23 = np.einsum('...i,...i->...', v2, v3)

    # Denominator
    denominator = (
            norm1 * norm2 * norm3 +
            dot12 * norm3 +
            dot13 * norm2 +
            dot23 * norm1
    )

    # Solid angles
    solid_angles = 2 * np.arctan2(numerator, denominator)

    # Absolute value of solid angles
    solid_angles = np.abs(solid_angles)  # Ensure non-negative solid angles
    return solid_angles


# Number of electrons arriving at detector a detector plate element after scattering
def calculate_num_electrons(electron_source, detector_plate, surface_plate):
    theta, alpha, beta, dot_product = np_calc_angles(electron_source, detector_plate, surface_plate)
    sa = solid_angle(detector_plate, surface_plate)
    num_electrons = scattering_function(theta, alpha, beta) * sa
    return np.where(num_electrons > 0, num_electrons, 0)
    # return sa[5, 5, :]


def element_intensity(detector, corrector, plate, electron_source):
    set_intensity = 0
    angle_plot = 0
    solid_angle_approach = True
    theta, alpha, beta, dot_product = np_calc_angles(electron_source, detector, plate)
    # plot the angles for debugging
    num_element = 50  # Change this to visualize different elements


    theta_0, alpha_0, beta_0, dot_product_0 = np_calc_angles(electron_source, detector, corrector)


    if solid_angle_approach:
        # solid angle approach
        surface_plate_eta = (scattering_function(theta, alpha, beta) * solid_angle(detector, plate))
        corrector_plate_eta = (scattering_function(theta_0, alpha_0, beta_0) * solid_angle(detector, corrector))
        # intensity = np.sum(surface_plate_eta/corrector_plate_eta, axis=-1)
        intensity = np.sum(surface_plate_eta, axis=2) / np.sum(corrector_plate_eta, axis=2)
        # intensity = np.sum(surface_plate_eta, axis=2)
    else:
        # vector based approach
        eta_ratio = averaged_back_scatter_coefficient(theta) / averaged_back_scatter_coefficient(theta_0)
        intensity = dot_product * eta_ratio
        intensity = np.sum(intensity, axis=2)  # sum the intensities for all elements

    # sum the intensities for all elements that are greater than 0 along axis 2

    return intensity


def compute_gradients(
    electron_source,
    surface_plate,
    corrector_plate,
    detector_plates,
    dw,
    dh,
    *,
    return_images=False,
    horizontal_rotation=False,
    update_surface_plate=True,
):
    """
    Compute 4-detector intensities and convert to Mx/My and normalized slopes nsx/nsy.

    Parameters
    ----------
    dw, dh : float
        Geometry calibration terms used in the normalization formula.

    return_images : bool
        If True, also returns the four intensity images.

    horizontal_rotation : bool
        If True, rotate (Mx, My) into (Mx_45, My_135).

    update_surface_plate : bool
        If True, writes Mx/My/nsx/nsy into the `surface_plate` object.

    Returns
    -------
    Mx, My, nsx, nsy : (Ny, Nx) arrays
    (optional) intensity1..4 : (Ny, Nx) arrays
    """
    eps = 1e-8

    intensity1 = element_intensity(detector_plates[0], corrector_plate, surface_plate, electron_source)
    intensity2 = element_intensity(detector_plates[1], corrector_plate, surface_plate, electron_source)
    intensity3 = element_intensity(detector_plates[2], corrector_plate, surface_plate, electron_source)
    intensity4 = element_intensity(detector_plates[3], corrector_plate, surface_plate, electron_source)

    Mx = (intensity3 - intensity1) / (intensity1 + intensity3 + eps)
    My = (intensity2 - intensity4) / (intensity4 + intensity2 + eps)

    if horizontal_rotation:
        Mx, My = (
            (Mx + My) / np.sqrt(2.0),
            (-Mx + My) / np.sqrt(2.0),
        )

    denom = (dw + surface_plate.x_grid * Mx + surface_plate.y_grid * My)
    nsx = (Mx * dh) / denom
    nsy = (My * dh) / denom

    if update_surface_plate:
        surface_plate.Mx = Mx
        surface_plate.My = My
        surface_plate.nsx = nsx
        surface_plate.nsy = nsy

    if return_images:
        return Mx, My, nsx, nsy, intensity1, intensity2, intensity3, intensity4
    return Mx, My, nsx, nsy

def element_intensity_no_correction(detector, corrector, plate, electron_source):
    set_intensity = 0
    angle_plot = 0
    solid_angle_approach = True
    theta, alpha, beta, dot_product = np_calc_angles(electron_source, detector, plate)
    # plot the angles for debugging
    num_element = 50  # Change this to visualize different elements


    theta_0, alpha_0, beta_0, dot_product_0 = np_calc_angles(electron_source, detector, corrector)


    if solid_angle_approach:
        # solid angle approach
        surface_plate_eta = (scattering_function(theta, alpha, beta) * solid_angle(detector, plate))
        # intensity = np.sum(surface_plate_eta/corrector_plate_eta, axis=-1)
        intensity = np.sum(surface_plate_eta, axis=2)
    else:
        # vector based approach
        eta_ratio = averaged_back_scatter_coefficient(theta)
        intensity = dot_product * eta_ratio
        intensity = np.sum(intensity, axis=2)  # sum the intensities for all elements

    # sum the intensities for all elements that are greater than 0 along axis 2
    intensity[intensity <= 0] = 0

    return intensity