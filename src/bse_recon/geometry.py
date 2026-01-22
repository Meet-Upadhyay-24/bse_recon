from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass
class Node:
    """A node in 3D space (typically from an Abaqus .inp mesh)."""

    node_number: int
    x: float
    y: float
    z: float

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    def __str__(self) -> str:
        return f"Node {self.node_number} - ({self.x}, {self.y}, {self.z})"


@dataclass
class Element:
    """A triangular element defined by three nodes."""

    element_number: int
    node1: Node
    node2: Node
    node3: Node
    num_electrons: int = 0

    @property
    def nodes(self) -> List[Node]:
        return [self.node1, self.node2, self.node3]

    @property
    def centroid(self) -> np.ndarray:
        pts = np.array([n.position for n in self.nodes], dtype=float)
        return pts.mean(axis=0)

    def __str__(self) -> str:
        ids = ", ".join(str(n.node_number) for n in self.nodes)
        return f"Element {self.element_number} - Nodes: [{ids}]"


@dataclass
class DetectorPlate:
    """Triangulated detector plate geometry."""

    nodes: List[Node] = field(default_factory=list)
    elements: List[Element] = field(default_factory=list)
    _node_index: Dict[int, Node] = field(default_factory=dict, init=False, repr=False)

    def add_node(self, node_number: int, x: float, y: float, z: float) -> Node:
        node = Node(node_number, x, y, z)
        self.nodes.append(node)
        self._node_index[node_number] = node
        return node

    def add_element(self, element_number: int, node1: Node, node2: Node, node3: Node) -> Element:
        element = Element(element_number, node1, node2, node3)
        self.elements.append(element)
        return element

    def find_node_by_number(self, node_number: int) -> Node:
        try:
            return self._node_index[node_number]
        except KeyError as e:
            raise ValueError(f"Node with number {node_number} not found in the detector plate.") from e

    def translate_nodes(self, dx: float, dy: float, dz: float) -> None:
        """Translate all nodes by (dx, dy, dz) in the same units as the mesh."""
        for i, n in enumerate(self.nodes):
            self.nodes[i] = Node(n.node_number, n.x + dx, n.y + dy, n.z + dz)
        self._rebuild_index()
        self._rebuild_elements()

    def rotate_nodes(self, angle_deg: float, axis: str = "x", *, around_center: bool = False) -> None:
        """Rotate all nodes by angle_deg about an axis ('x','y','z')."""
        axis = axis.lower()
        theta = np.deg2rad(angle_deg)
        c, s = np.cos(theta), np.sin(theta)

        if axis == "x":
            R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
        elif axis == "y":
            R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
        elif axis == "z":
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
        else:
            raise ValueError("axis must be one of: 'x', 'y', 'z'")

        if around_center:
            center = np.mean([n.position for n in self.nodes], axis=0)
        else:
            center = np.zeros(3, dtype=float)

        new_nodes: List[Node] = []
        for n in self.nodes:
            p = n.position - center
            pr = R @ p + center
            new_nodes.append(Node(n.node_number, float(pr[0]), float(pr[1]), float(pr[2])))

        self.nodes = new_nodes
        self._rebuild_index()
        self._rebuild_elements()

    def scale_to_diameter(self, diameter: float) -> None:
        """
        Scale the plate so its XY extent matches `diameter`.
        Assumes geometry is roughly circular/elliptical in XY.
        """
        xs = np.array([n.x for n in self.nodes], dtype=float)
        ys = np.array([n.y for n in self.nodes], dtype=float)

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        # scale based on the larger span so diameter means “max span”
        span = max((x_max - x_min), (y_max - y_min))
        if span <= 0:
            raise ValueError("Cannot scale: detector plate has zero XY span.")

        factor = diameter / span

        new_nodes: List[Node] = []
        for n in self.nodes:
            x = cx + (n.x - cx) * factor
            y = cy + (n.y - cy) * factor
            new_nodes.append(Node(n.node_number, float(x), float(y), n.z))

        self.nodes = new_nodes
        self._rebuild_index()
        self._rebuild_elements()

    def _rebuild_index(self) -> None:
        self._node_index = {n.node_number: n for n in self.nodes}

    def _rebuild_elements(self) -> None:
        # Elements store node objects; after node replacement we rebind them by node_number
        new_elements: List[Element] = []
        for e in self.elements:
            n1 = self.find_node_by_number(e.node1.node_number)
            n2 = self.find_node_by_number(e.node2.node_number)
            n3 = self.find_node_by_number(e.node3.node_number)
            new_elements.append(Element(e.element_number, n1, n2, n3, num_electrons=e.num_electrons))
        self.elements = new_elements

    def __str__(self) -> str:
        return f"DetectorPlate(nodes={len(self.nodes)}, elements={len(self.elements)})"


def detector_from_inp(file_path: str | Path) -> DetectorPlate:
    """
    Load a triangular detector mesh from an Abaqus .inp file.

    Expects sections beginning with '*Node' and '*Element'. Element lines must contain 3 node IDs.

    Parameters
    ----------
    file_path:
        Path to Abaqus .inp file.

    Returns
    -------
    DetectorPlate
        A detector plate with nodes and triangular elements.
    """
    path = Path(file_path)
    plate = DetectorPlate()

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.lower().startswith("*node"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = [p.strip() for p in lines[i].split(",") if p.strip() != ""]
                if len(parts) >= 3:
                    node_num = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3]) if len(parts) >= 4 else 0.0
                    plate.add_node(node_num, x, y, z)
                i += 1
            continue

        if line.lower().startswith("*element"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = [p.strip() for p in lines[i].split(",") if p.strip() != ""]
                # Abaqus element line: elem_id, n1, n2, n3, ...
                if len(parts) >= 4:
                    elem_num = int(parts[0])
                    n1_id = int(parts[1])
                    n2_id = int(parts[2])
                    n3_id = int(parts[3])
                    n1 = plate.find_node_by_number(n1_id)
                    n2 = plate.find_node_by_number(n2_id)
                    n3 = plate.find_node_by_number(n3_id)
                    plate.add_element(elem_num, n1, n2, n3)
                i += 1
            continue

        i += 1

    return plate


def detector_setup(vra, dia, translate, height):
    """
    vra: vertical rotation angle in degrees
    dia: detector diameter in mm
    translate: translation in mm
    height: height in mm
    returns list of 4 detector plates [left, top, right, bottom]
    """
    # create a detector plate from the file Job-1.inp
    detector_plate = detector_from_inp(r'D:\Users\Meet\Documents\PycharmProjects\BSD\detector_geometry.inp')
    # scale detector plates to diameter
    diameter = dia
    detector_plate.scale_to_diameter(diameter)

    # create 4 detector plates by deep copying the original detector plate
    detector_plate_l = deepcopy(detector_plate)
    detector_plate_r = deepcopy(detector_plate)
    detector_plate_t = deepcopy(detector_plate)
    detector_plate_b = deepcopy(detector_plate)

    # rotate detector plates
    vertical_rotation_angle = vra
    detector_plate_l.rotate_nodes(-vertical_rotation_angle, 'y')
    detector_plate_r.rotate_nodes(vertical_rotation_angle, 'y')
    detector_plate_t.rotate_nodes(-vertical_rotation_angle, 'x')
    detector_plate_b.rotate_nodes(vertical_rotation_angle, 'x')

    # translate detector plates
    height_change = height
    detector_plate_l.translate_nodes(-translate, 0, height_change)
    detector_plate_r.translate_nodes(translate, 0, height_change)
    detector_plate_t.translate_nodes(0, translate, height_change)
    detector_plate_b.translate_nodes(0, -translate, height_change)

    # rotate detector plates about z axis
    horizontal_rotation_angle = 0
    detector_plate_t.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_b.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_l.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_r.rotate_nodes(horizontal_rotation_angle, 'z')

    detectors = [detector_plate_l, detector_plate_t, detector_plate_r, detector_plate_b]
    return detectors
