#!/usr/bin/env python3
"""Converts a plain list of nodes and elements of a vascular network to the VTK
file that is read by ExaDG (read_network_vtk() in network_graph.h).

    network_list_to_vtk.py network.txt network.vtk

Format of the list, SI units, nodes are counted from 0:

    # nodes
    0     0 0  port=2           <- x y z, port=<boundary ID of the 3D outlet>
    0.086 0 0
    0.1   0 0  pressure=0       <- end of the network with prescribed pressure
    # 1D element order 3
    # element type = 1D
    0 1 0.0086  wall_thickness=1e-3 youngs_modulus=5e5 n_elements=4
    # element type = 0D         <- start node, end node, radius
    1 2 0.006   resistance=3e9 inductance=0 compliance_start=0 compliance_end=0

Nodes without prescribed pressure can have an initial_pressure (0 if not given).
Further values of the elements: length, radius_end, wall_thickness_end,
reference_pressure, degree.
Values that are not given are computed from the geometry by ExaDG, except for
wall_thickness and youngs_modulus. '//' starts a comment. ExaDG checks the
network when it reads the VTK file.
"""

import re
import sys

# name, type, value if it is not given
CELL_ARRAYS = [
    ("element_type", "int", None),
    ("degree", "int", None),
    ("n_elements", "int", None),
    ("radius", "double", None),
    ("radius_end", "double", "-1"),
    ("length", "double", "-1"),
    ("wall_thickness", "double", "0"),
    ("wall_thickness_end", "double", "-1"),
    ("youngs_modulus", "double", "0"),
    ("reference_pressure", "double", "0"),
    ("resistance", "double", "-1"),
    ("inductance", "double", "-1"),
    ("compliance_start", "double", "-1"),
    ("compliance_end", "double", "-1"),
]
OPTIONS = [name for name, _, _ in CELL_ARRAYS[1:] if name != "radius"]


def read_list(filename):
    nodes, elements = [], []
    section, element_type, order = None, None, "3"

    with open(filename) as file:
        for number, line in enumerate(file, 1):

            def stop(message):
                sys.exit(f"{filename}, line {number}: {message}")

            line = line.split("//")[0].strip()
            if not line:
                continue

            if line.startswith("#"):
                title = line.lstrip("# ").lower()
                match_type = re.fullmatch(r"element type\s*=\s*([01])d", title)
                match_order = re.fullmatch(r"1d element order\s*=?\s*(\d+)", title)
                if title == "nodes":
                    section = "nodes"
                elif title == "elements":
                    section = "elements"
                elif match_type:
                    section, element_type = "elements", match_type.group(1)
                elif match_order:
                    order = match_order.group(1)
                else:
                    stop(f"unknown title '{line}'")
                continue

            words = line.split()
            values = [word for word in words if "=" not in word]
            options = dict(word.split("=", 1) for word in words if "=" in word)
            try:
                for value in values + list(options.values()):
                    float(value)
            except ValueError:
                stop(f"'{value}' is not a number (no spaces around '=')")

            if section == "nodes":
                known = {"port", "pressure", "initial_pressure"}
                if len(values) != 3 or set(options) - known or {"port", "pressure"} <= set(options):
                    stop("expected: x y z [port=<boundary ID> or pressure=<value>] "
                         "[initial_pressure=<value>]")
                nodes.append((values, options))
            elif section == "elements" and element_type is not None:
                if len(values) != 3:
                    stop("expected: start node, end node, radius")
                unknown = set(options) - set(OPTIONS)
                if unknown:
                    stop(f"unknown: {', '.join(sorted(unknown))}. Known: {', '.join(OPTIONS)}")
                is_1d = element_type == "1"
                data = {name: default for name, _, default in CELL_ARRAYS}
                data.update(degree=order if is_1d else "0", n_elements="1" if is_1d else "0")
                data.update(options, element_type=element_type, radius=values[2])
                elements.append((values[:2], data))
            else:
                stop("a title '# nodes' or '# element type = 0D' (or 1D) is missing before")

    return nodes, elements


def write_vtk(filename, nodes, elements):
    n, m = len(nodes), len(elements)
    lines = ["# vtk DataFile Version 3.0", "network, SI units", "ASCII"]
    lines += ["DATASET UNSTRUCTURED_GRID", f"POINTS {n} double"]
    lines += [" ".join(position) for position, _ in nodes]
    lines += [f"CELLS {m} {3 * m}"] + [f"2 {start} {end}" for (start, end), _ in elements]
    lines += [f"CELL_TYPES {m}", " ".join(["3"] * m)]

    lines += [f"CELL_DATA {m}", f"FIELD network {len(CELL_ARRAYS)}"]
    for name, data_type, _ in CELL_ARRAYS:
        lines += [f"{name} 1 {m} {data_type}", " ".join(data[name] for _, data in elements)]

    def node_type(options):
        return "1" if "port" in options else "2" if "pressure" in options else "0"

    lines += [f"POINT_DATA {n}", "FIELD network_nodes 3"]
    lines += [f"node_type 1 {n} int", " ".join(node_type(options) for _, options in nodes)]
    lines += [f"port_boundary_id 1 {n} int"]
    lines += [" ".join(options.get("port", "-1") for _, options in nodes)]
    lines += [f"pressure 1 {n} double"]
    pressures = [options.get("pressure", options.get("initial_pressure", "0")) for _, options in nodes]
    lines += [" ".join(pressures)]

    with open(filename, "w") as file:
        file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    network = read_list(sys.argv[1])
    write_vtk(sys.argv[2], *network)
    print(f"{sys.argv[2]}: {len(network[0])} nodes, {len(network[1])} elements")
