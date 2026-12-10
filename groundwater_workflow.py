"""Reproducible borehole-RBF groundwater inversion workflow.

The borehole spreadsheet stores *interval labels*: the lithology written next
to a bottom elevation applies from the previous elevation down to that bottom.
Consequently, rows are not correlated by ordinal layer number.  This module
constructs a 3-D categorical RBF field from interval samples and enforces the
observed labels in the nearest grid column of every borehole.  The domain base
is the horizontal plane at the minimum absolute bottom elevation observed in
the spreadsheet.

The functions are intentionally notebook-friendly but also runnable in batch
mode.  Every stochastic component uses a fixed seed and every figure is saved
as both high-resolution PNG and vector PDF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import itertools
import math
import os
import shutil
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sequence

import gmsh
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree
from scipy.stats import qmc


SEED = 20260828
BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "钻孔数据.xlsx"
MESH_DIR = BASE_DIR / "out"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
SIMULATION_DIR = BASE_DIR / "simulations"
DATASET_DIR = RESULTS_DIR / "simulation_dataset"

MESH_PREFIX = "borehole_rbf_geo"
MSH_FILE = MESH_DIR / f"{MESH_PREFIX}.msh"

# The horizontal and vertical resolutions are deliberately moderate: the mesh
# resolves the site-scale lithology while keeping repeated OGS runs tractable.
NX = 24
NY = 14
NZ = 32
PADDING_RATIO = 0.02
RBF_INTERVAL_STEP = 1.0
RBF_NEIGHBORS = 72
RBF_SMOOTHING = 0.03
RBF_KERNEL = "thin_plate_spline"

SECONDS_PER_DAY = 86400.0
# A logarithmically expanding schedule resolves the early transient while the
# long tail is used to demonstrate that the final response is stationary.  A
# separate stability report below verifies the final-time choice instead of
# assuming that the former 0.20 d pilot duration was sufficient.
STABILITY_TIME_POINTS_DAYS = np.asarray(
    [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0,
     10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0,
     5000.0, 10000.0],
    dtype=float,
)
MAIN_TIME_POINTS_DAYS = np.asarray(
    [0.0, 0.01, 0.05, 0.20, 1.0, 5.0, 10.0, 20.0, 50.0],
    dtype=float,
)
T_END_DAYS = float(MAIN_TIME_POINTS_DAYS[-1])
T_END = T_END_DAYS * SECONDS_PER_DAY
DT_DAYS = float(MAIN_TIME_POINTS_DAYS[1])
DT = DT_DAYS * SECONDS_PER_DAY

# OGS LIQUID_FLOW uses pressure storage beta_s [1/Pa].  The pilot
# hydrogeological specific storage S_s=1e-4 1/m is therefore converted with
# beta_s = S_s/(rho*g), rather than being written into the pressure equation
# unchanged.
FLUID_DENSITY = 1000.0
FLUID_COMPRESSIBILITY = 4.4e-10
DENSITY_PRESSURE_SLOPE = FLUID_DENSITY * FLUID_COMPRESSIBILITY
GRAVITY_MAGNITUDE = 9.81
DEFAULT_SPECIFIC_STORAGE = 1.0e-4
DEFAULT_PRESSURE_STORAGE = DEFAULT_SPECIFIC_STORAGE / (
    FLUID_DENSITY * GRAVITY_MAGNITUDE
)

MATERIAL_COLORS = {
    "人工填土": "#D9A441",
    "粉砂": "#E8D28B",
    "碎石": "#8F8F8F",
    "英安质含砾晶玻屑熔结凝灰岩": "#7B61A8",
    "火山角砾岩": "#C65D3B",
    "火山集块岩": "#4E7C59",
    "辉绿岩脉": "#2A6F97",
}
MATERIAL_LABELS_EN = {
    "人工填土": "Artificial fill",
    "火山角砾岩": "Volcanic breccia",
    "火山集块岩": "Volcanic agglomerate",
    "碎石": "Gravel",
    "粉砂": "Silt",
    "英安质含砾晶玻屑熔结凝灰岩": "Dacitic gravel-bearing welded tuff",
    "辉绿岩脉": "Diabase dike",
}

DEFAULT_PERMEABILITIES = {
    "人工填土": 1.0e-11,
    "火山角砾岩": 1.0e-13,
    "火山集块岩": 5.0e-14,
    "碎石": 1.0e-10,
    "粉砂": 1.0e-14,
    "英安质含砾晶玻屑熔结凝灰岩": 1.0e-15,
    "辉绿岩脉": 1.0e-16,
}

# Synthetic truth and physically admissible inversion intervals.  For a rigid
# matrix and slightly compressible water the pressure-storage coefficient is
# beta_s = phi*beta_f.  Computing storage from each candidate porosity makes
# phi identifiable from the transient while retaining OGS's robust linear
# volume-balance form; no independent storage parameter is fitted.
DEFAULT_POROSITIES = {
    "人工填土": 0.35,
    "火山角砾岩": 0.18,
    "火山集块岩": 0.12,
    "碎石": 0.30,
    "粉砂": 0.42,
    "英安质含砾晶玻屑熔结凝灰岩": 0.08,
    "辉绿岩脉": 0.04,
}

POROSITY_BOUNDS_BY_MATERIAL = {
    "人工填土": (0.20, 0.50),
    "火山角砾岩": (0.05, 0.30),
    "火山集块岩": (0.03, 0.25),
    "碎石": (0.15, 0.45),
    "粉砂": (0.25, 0.55),
    "英安质含砾晶玻屑熔结凝灰岩": (0.02, 0.18),
    "辉绿岩脉": (0.01, 0.12),
}

# Every observed lithology is inverted.  Bounds are symmetric in log10 space
# around the synthetic-truth pilot value so that rare units are not silently
# held fixed while their representative observations are analysed.
OPTIMIZED_MATERIALS = [
    "人工填土",
    "火山角砾岩",
    "火山集块岩",
    "碎石",
    "粉砂",
    "英安质含砾晶玻屑熔结凝灰岩",
    "辉绿岩脉",
]
LOGK_PARAMETER_BOUNDS = [
    (
        math.log10(DEFAULT_PERMEABILITIES[name]) - 1.5,
        math.log10(DEFAULT_PERMEABILITIES[name]) + 1.5,
    )
    for name in OPTIMIZED_MATERIALS
]
POROSITY_PARAMETER_BOUNDS = [
    POROSITY_BOUNDS_BY_MATERIAL[name] for name in OPTIMIZED_MATERIALS
]
PARAMETER_BOUNDS = LOGK_PARAMETER_BOUNDS + POROSITY_PARAMETER_BOUNDS
LOGK_PARAMETER_NAMES = [f"log10K_{name}" for name in OPTIMIZED_MATERIALS]
POROSITY_PARAMETER_NAMES = [f"phi_{name}" for name in OPTIMIZED_MATERIALS]
PARAMETER_NAMES = LOGK_PARAMETER_NAMES + POROSITY_PARAMETER_NAMES
PARAMETER_COUNT = len(PARAMETER_NAMES)
TRUE_PARAMETER_VECTOR = np.asarray(
    [math.log10(DEFAULT_PERMEABILITIES[name]) for name in OPTIMIZED_MATERIALS]
    + [DEFAULT_POROSITIES[name] for name in OPTIMIZED_MATERIALS],
    dtype=float,
)
PARAMETERIZATION_VERSION = "K7_phi7_rigid_storage_v2"


@dataclass(frozen=True)
class Interval:
    top: float
    bottom: float
    name: str


@dataclass(frozen=True)
class Borehole:
    borehole_id: str
    x: float
    y: float
    top: float
    intervals: tuple[Interval, ...]

    @property
    def bottom(self) -> float:
        return min(interval.bottom for interval in self.intervals)


def ensure_directories() -> None:
    for directory in (MESH_DIR, RESULTS_DIR, FIGURES_DIR, SIMULATION_DIR, DATASET_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_scientific_style() -> None:
    """Apply a restrained journal-style Matplotlib theme."""
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": ["Times New Roman", "Noto Serif SC", "SimSun", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "lines.linewidth": 1.4,
            "grid.alpha": 0.20,
            "grid.linewidth": 0.5,
        }
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> tuple[Path, Path]:
    ensure_directories()
    png = FIGURES_DIR / f"{stem}.png"
    pdf = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    return png, pdf


def run_two_layer_analytical_benchmark(force: bool = False) -> dict:
    """Verify OGS against the exact 1-D steady Darcy solution in two layers."""
    import ogstools as ot
    import pyvista as pv

    ensure_directories()
    summary_file = RESULTS_DIR / "two_layer_benchmark_summary.json"
    profile_file = RESULTS_DIR / "two_layer_benchmark_profile.csv"
    model_figure = FIGURES_DIR / "00a_two_layer_3d_model_pressure.png"
    steady_result_file = RESULTS_DIR / "two_layer_benchmark_steady.vtu"
    if (
        summary_file.exists()
        and profile_file.exists()
        and model_figure.exists()
        and steady_result_file.exists()
        and json.loads(summary_file.read_text(encoding="utf-8")).get("result_dimension_verified") == 3
        and not force
    ):
        return {
            "summary": json.loads(summary_file.read_text(encoding="utf-8")),
            "profile": pd.read_csv(profile_file),
        }

    length = 10.0
    width = 2.0
    height = 1.0
    interface = 5.0
    element_count_x = 100
    element_count_y = 4
    element_count_z = 2
    viscosity = 1.0e-3
    permeability = (1.0e-12, 1.0e-13)
    p_left = 1.0e5
    p_right = 0.0
    x_nodes = np.linspace(0.0, length, element_count_x + 1)
    y_nodes = np.linspace(0.0, width, element_count_y + 1)
    z_nodes = np.linspace(0.0, height, element_count_z + 1)
    nx = len(x_nodes)
    ny = len(y_nodes)

    def node_id(k: int, j: int, i: int) -> int:
        return k * nx * ny + j * nx + i + 1

    msh_file = MESH_DIR / "two_layer_benchmark.msh"
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.add("TwoLayerDarcyBenchmark")
    try:
        layer_entities = [gmsh.model.addDiscreteEntity(3) for _ in range(2)]
        boundary_entities = {
            "Left": gmsh.model.addDiscreteEntity(2),
            "Right": gmsh.model.addDiscreteEntity(2),
        }
        node_tags: list[int] = []
        coordinates: list[float] = []
        for k, z_value in enumerate(z_nodes):
            for j, y_value in enumerate(y_nodes):
                for i, x_value in enumerate(x_nodes):
                    node_tags.append(node_id(k, j, i))
                    coordinates.extend([float(x_value), float(y_value), float(z_value)])
        gmsh.model.mesh.addNodes(3, layer_entities[0], node_tags, coordinates)

        connectivity: list[list[int]] = [[], []]
        for k in range(element_count_z):
            for j in range(element_count_y):
                for i in range(element_count_x):
                    material_id = 0 if 0.5 * (x_nodes[i] + x_nodes[i + 1]) <= interface else 1
                    connectivity[material_id].extend(
                        [
                            node_id(k, j, i),
                            node_id(k, j, i + 1),
                            node_id(k, j + 1, i + 1),
                            node_id(k, j + 1, i),
                            node_id(k + 1, j, i),
                            node_id(k + 1, j, i + 1),
                            node_id(k + 1, j + 1, i + 1),
                            node_id(k + 1, j + 1, i),
                        ]
                    )
        for material_id, values in enumerate(connectivity):
            gmsh.model.mesh.addElementsByType(layer_entities[material_id], 5, [], values)
        left_faces: list[int] = []
        right_faces: list[int] = []
        for k in range(element_count_z):
            for j in range(element_count_y):
                left_faces.extend(
                    [
                        node_id(k, j, 0),
                        node_id(k, j + 1, 0),
                        node_id(k + 1, j + 1, 0),
                        node_id(k + 1, j, 0),
                    ]
                )
                right_faces.extend(
                    [
                        node_id(k, j, nx - 1),
                        node_id(k + 1, j, nx - 1),
                        node_id(k + 1, j + 1, nx - 1),
                        node_id(k, j + 1, nx - 1),
                    ]
                )
        gmsh.model.mesh.addElementsByType(boundary_entities["Left"], 3, [], left_faces)
        gmsh.model.mesh.addElementsByType(boundary_entities["Right"], 3, [], right_faces)
        for material_id, entity in enumerate(layer_entities):
            group = gmsh.model.addPhysicalGroup(3, [entity])
            gmsh.model.setPhysicalName(3, group, f"Layer{material_id + 1}")
        for name, entity in boundary_entities.items():
            group = gmsh.model.addPhysicalGroup(2, [entity])
            gmsh.model.setPhysicalName(2, group, name)
        gmsh.write(str(msh_file))
    finally:
        gmsh.finalize()

    executable = shutil.which("msh2vtu")
    if executable is None and sys.platform == "win32":
        candidates = [
            Path(sys.executable).parent / "Scripts" / "msh2vtu.exe",
            Path(sys.executable).parent / "msh2vtu.exe",
        ]
        executable = next((str(path) for path in candidates if path.exists()), None)
    if executable is None:
        raise FileNotFoundError("未在 OGS_env 中找到 msh2vtu")
    benchmark_mesh_dir = MESH_DIR / "two_layer_benchmark"
    benchmark_mesh_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [executable, str(msh_file), "-o", str(benchmark_mesh_dir), "-r"],
        check=True,
        cwd=BASE_DIR,
    )
    domain_file = benchmark_mesh_dir / "two_layer_benchmark_domain.vtu"
    left_file = benchmark_mesh_dir / "two_layer_benchmark_Left.vtu"
    right_file = benchmark_mesh_dir / "two_layer_benchmark_Right.vtu"
    for path in (domain_file, left_file, right_file):
        if not path.exists():
            raise FileNotFoundError(f"双层基准网格缺少 {path}")

    run_directory = _safe_run_directory("two_layer_benchmark")
    project_file = run_directory / "two_layer_benchmark.prj"
    project_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenGeoSysProject>
  <meshes>
    <mesh>{domain_file.as_posix()}</mesh>
    <mesh>{left_file.as_posix()}</mesh>
    <mesh>{right_file.as_posix()}</mesh>
  </meshes>
  <processes>
    <process>
      <name>flow</name><type>LIQUID_FLOW</type><integration_order>2</integration_order>
      <process_variables><process_variable>pressure</process_variable></process_variables>
      <secondary_variables><secondary_variable name="darcy_velocity"/></secondary_variables>
      <specific_body_force>0 0 0</specific_body_force>
    </process>
  </processes>
  <time_loop>
    <processes><process ref="flow">
      <nonlinear_solver>picard</nonlinear_solver>
      <convergence_criterion><type>DeltaX</type><norm_type>NORM2</norm_type><abstol>1e-12</abstol></convergence_criterion>
      <time_discretization><type>BackwardEuler</type></time_discretization>
      <time_stepping><type>FixedTimeStepping</type><t_initial>0</t_initial><t_end>1</t_end>
        <timesteps><pair><repeat>1</repeat><delta_t>1</delta_t></pair></timesteps>
      </time_stepping>
    </process></processes>
    <output><type>VTK</type><prefix>two_layer</prefix>
      <timesteps><pair><repeat>1</repeat><each_steps>1</each_steps></pair></timesteps>
      <variables><variable>pressure</variable><variable>darcy_velocity</variable></variables>
    </output>
  </time_loop>
  <media>
    <medium id="0"><phases><phase><type>AqueousLiquid</type><properties>
      <property><name>viscosity</name><type>Constant</type><value>{viscosity}</value></property>
      <property><name>density</name><type>Constant</type><value>1000</value></property>
      <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
    </properties></phase></phases><properties>
      <property><name>permeability</name><type>Constant</type><value>{permeability[0]}</value></property>
      <property><name>porosity</name><type>Constant</type><value>0.3</value></property>
      <property><name>storage</name><type>Constant</type><value>0</value></property>
      <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
    </properties></medium>
    <medium id="1"><phases><phase><type>AqueousLiquid</type><properties>
      <property><name>viscosity</name><type>Constant</type><value>{viscosity}</value></property>
      <property><name>density</name><type>Constant</type><value>1000</value></property>
      <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
    </properties></phase></phases><properties>
      <property><name>permeability</name><type>Constant</type><value>{permeability[1]}</value></property>
      <property><name>porosity</name><type>Constant</type><value>0.3</value></property>
      <property><name>storage</name><type>Constant</type><value>0</value></property>
      <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
    </properties></medium>
  </media>
  <parameters>
    <parameter><name>p0</name><type>Constant</type><value>0</value></parameter>
    <parameter><name>p_left</name><type>Constant</type><value>{p_left}</value></parameter>
    <parameter><name>p_right</name><type>Constant</type><value>{p_right}</value></parameter>
  </parameters>
  <process_variables><process_variable>
    <name>pressure</name><components>1</components><order>1</order><initial_condition>p0</initial_condition>
    <boundary_conditions>
      <boundary_condition><mesh>{left_file.stem}</mesh><type>Dirichlet</type><parameter>p_left</parameter></boundary_condition>
      <boundary_condition><mesh>{right_file.stem}</mesh><type>Dirichlet</type><parameter>p_right</parameter></boundary_condition>
    </boundary_conditions>
  </process_variable></process_variables>
  <nonlinear_solvers><nonlinear_solver><name>picard</name><type>Picard</type><max_iter>10</max_iter><linear_solver>linear</linear_solver></nonlinear_solver></nonlinear_solvers>
  <linear_solvers><linear_solver><name>linear</name><eigen>
    <solver_type>BiCGSTAB</solver_type><precon_type>ILUT</precon_type>
    <max_iteration_step>2000</max_iteration_step><error_tolerance>1e-14</error_tolerance>
  </eigen></linear_solver></linear_solvers>
</OpenGeoSysProject>
"""
    project_file.write_text(project_xml, encoding="utf-8")
    started = time.perf_counter()
    # ogstools' convenience wrapper waits without a timeout.  A rare Sobol
    # point can make the iterative linear solver stall indefinitely, which
    # would make a full notebook run impossible to audit.  Run the same OGS
    # executable directly with a bounded wait; on timeout retry once with the
    # more robust BiCGSTAB solver and record both attempts in the log.
    ogs_executable = shutil.which("ogs") or shutil.which("ogs.exe")
    if ogs_executable is None:
        raise FileNotFoundError("未在 OGS_env 中找到 ogs.exe")
    timeout_seconds = float(os.environ.get("OGS_SOLVER_TIMEOUT_SECONDS", "600"))
    log_path = run_directory / "ogs.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run([ogs_executable, "-o", str(run_directory), str(project_file)],
                           cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        # Do not silently accept a timed-out result.  Preserve the first
        # attempt and retry the same physical parameter with another linear
        # solver; if that also fails, the caller receives a hard error.
        fallback = project_file.with_name("groundwater_rbf_fallback.prj")
        fallback_xml = project_file.read_text(encoding="utf-8").replace(
            "<solver_type>CG</solver_type>", "<solver_type>BICGSTAB</solver_type>")
        fallback.write_text(fallback_xml, encoding="utf-8")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\nTIMEOUT after {timeout_seconds:g}s; retrying BICGSTAB\n")
            subprocess.run([ogs_executable, "-o", str(run_directory), str(fallback)],
                           cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout_seconds)
    elapsed = time.perf_counter() - started
    pvd_file = run_directory / "two_layer.pvd"
    reader = pv.PVDReader(pvd_file)
    reader.set_active_time_value(float(reader.time_values[-1]))
    result_mesh = reader.read()
    if isinstance(result_mesh, pv.MultiBlock):
        result_mesh = result_mesh.combine()
    if "pressure" not in result_mesh.point_data:
        result_mesh = result_mesh.cell_data_to_point_data()
    expected_elements=element_count_x*element_count_y*element_count_z
    if (result_mesh.n_cells != expected_elements
        or not np.all(result_mesh.celltypes == 12)
        or not np.allclose(result_mesh.bounds,[0,length,0,width,0,height],rtol=0,atol=1e-10)):
        raise RuntimeError("Two-layer benchmark output is not the configured 3-D hexahedral mesh")
    result_mesh.save(steady_result_file)
    coordinates = np.asarray(result_mesh.points, dtype=float)
    pressure_values = np.asarray(result_mesh.point_data["pressure"], dtype=float)
    velocity_values = np.asarray(result_mesh.point_data["darcy_velocity"], dtype=float)
    unique_x = np.unique(np.round(coordinates[:, 0], 10))
    numerical_pressure = np.array(
        [np.mean(pressure_values[np.isclose(coordinates[:, 0], value)]) for value in unique_x]
    )
    numerical_flux = np.array(
        [np.mean(velocity_values[np.isclose(coordinates[:, 0], value), 0]) for value in unique_x]
    )
    exact_flux = (p_left - p_right) / (
        viscosity
        * (interface / permeability[0] + (length - interface) / permeability[1])
    )
    interface_pressure = p_left - exact_flux * viscosity * interface / permeability[0]
    exact_pressure = np.where(
        unique_x <= interface,
        p_left - exact_flux * viscosity * unique_x / permeability[0],
        interface_pressure
        - exact_flux * viscosity * (unique_x - interface) / permeability[1],
    )
    pressure_error = numerical_pressure - exact_pressure
    pressure_nrmse = float(np.sqrt(np.mean(pressure_error**2)) / (p_left - p_right))
    pressure_max_relative_error = float(np.max(np.abs(pressure_error)) / (p_left - p_right))
    interior = (unique_x > 0.0) & (unique_x < length)
    numerical_flux_median = float(np.median(numerical_flux[interior]))
    flux_relative_error = float(abs(numerical_flux_median - exact_flux) / abs(exact_flux))
    profile = pd.DataFrame(
        {
            "x_m": unique_x,
            "analytical_pressure_pa": exact_pressure,
            "ogs_pressure_pa": numerical_pressure,
            "pressure_error_pa": pressure_error,
            "analytical_darcy_flux_m_s": exact_flux,
            "ogs_darcy_flux_m_s": numerical_flux,
        }
    )
    profile.to_csv(profile_file, index=False, encoding="utf-8-sig")
    summary = {
        "case": "steady one-dimensional two-layer Darcy flow",
        "result_dimension_verified": 3,
        "three_dimensional_domain_m": [length, width, height],
        "hexahedron_count": int(element_count_x * element_count_y * element_count_z),
        "layer_lengths_m": [interface, length - interface],
        "intrinsic_permeabilities_m2": list(permeability),
        "viscosity_pa_s": viscosity,
        "boundary_pressures_pa": [p_left, p_right],
        "analytical_interface_pressure_pa": float(interface_pressure),
        "analytical_darcy_flux_m_s": float(exact_flux),
        "ogs_median_darcy_flux_m_s": numerical_flux_median,
        "pressure_nrmse": pressure_nrmse,
        "pressure_max_relative_error": pressure_max_relative_error,
        "flux_relative_error": flux_relative_error,
        "acceptance_threshold": 1.0e-3,
        "passed": bool(
            max(pressure_nrmse, pressure_max_relative_error, flux_relative_error)
            < 1.0e-3
        ),
        "elapsed_seconds": elapsed,
        "steady_result_file": steady_result_file.name,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), constrained_layout=True)
    for axis in axes:
        axis.axvspan(0.0, interface, color="#4C78A8", alpha=0.09)
        axis.axvspan(interface, length, color="#F58518", alpha=0.09)
        axis.axvline(interface, color="#555555", linestyle="--", linewidth=0.8)
        axis.set_xlabel("Distance x (m)")
        axis.grid(True)
    axes[0].plot(unique_x, exact_pressure / 1.0e3, color="#111111", label="Analytical")
    axes[0].plot(unique_x[::5], numerical_pressure[::5] / 1.0e3, "o", mfc="white", mec="#B22222", ms=3.2, label="OGS")
    axes[0].set_ylabel("Pressure (kPa)")
    axes[0].set_title("(a) Piecewise analytical pressure")
    axes[0].legend()
    flux_ratio = numerical_flux / exact_flux
    flux_profile_error = np.clip(np.abs(flux_ratio - 1.0), 1.0e-16, None)
    axes[1].axhline(1.0e-3, color="#111111", linestyle="--", label=r"Acceptance $10^{-3}$")
    axes[1].semilogy(unique_x, flux_profile_error, "o", mfc="white", mec="#2A6F97", ms=2.6, label="OGS")
    axes[1].set_ylabel(r"Pointwise relative flux error $|v_x/v_{x,\mathrm{exact}}-1|$")
    axes[1].set_ylim(1.0e-16, 3.0e-3)
    axes[1].set_title("(b) Flux-continuity error")
    axes[1].legend()
    axes[1].text(
        0.03,
        0.05,
        f"pressure NRMSE = {pressure_nrmse:.2e}\nflux relative error = {flux_relative_error:.2e}",
        transform=axes[1].transAxes,
        fontsize=7.5,
        va="bottom",
    )
    save_figure(fig, "00_two_layer_analytical_validation")

    fig = plt.figure(figsize=(8.2, 3.45), constrained_layout=True)
    ax_model = fig.add_subplot(1, 2, 1, projection="3d")
    ax_pressure = fig.add_subplot(1, 2, 2, projection="3d")
    ax_model.bar3d(
        [0.0, interface], [0.0, 0.0], [0.0, 0.0],
        [interface, length - interface], [width, width], [height, height],
        color=["#4C78A8", "#F58518"], alpha=0.62, shade=True,
        edgecolor="#333333", linewidth=0.35,
    )
    yy, zz = np.meshgrid(np.linspace(0.0, width, 2), np.linspace(0.0, height, 2))
    ax_model.plot_surface(
        np.full_like(yy, interface), yy, zz,
        color="#F2F2F2", alpha=0.45, edgecolor="#333333", linewidth=0.4,
    )
    ax_model.text(2.5, 1.0, height + 0.12, r"Layer 1  $k=10^{-12}$ m$^2$", ha="center", fontsize=7)
    ax_model.text(7.5, 1.0, height + 0.12, r"Layer 2  $k=10^{-13}$ m$^2$", ha="center", fontsize=7)
    ax_model.set_title("(a) Three-dimensional two-layer model")

    pressure_kpa = numerical_pressure / 1.0e3
    pressure_norm = mpl.colors.Normalize(vmin=float(pressure_kpa.min()), vmax=float(pressure_kpa.max()))
    pressure_cmap = mpl.colormaps["viridis"]
    top_x, top_y = np.meshgrid(unique_x, np.array([0.0, width]))
    top_pressure = np.tile(pressure_kpa, (2, 1))
    ax_pressure.plot_surface(
        top_x,
        top_y,
        np.full_like(top_x, height),
        facecolors=pressure_cmap(pressure_norm(top_pressure)),
        shade=False,
        edgecolor="#444444",
        linewidth=0.12,
        antialiased=True,
    )
    side_x, side_z = np.meshgrid(unique_x, np.array([0.0, height]))
    side_pressure = np.tile(pressure_kpa, (2, 1))
    ax_pressure.plot_surface(
        side_x,
        np.zeros_like(side_x),
        side_z,
        facecolors=pressure_cmap(pressure_norm(side_pressure)),
        shade=False,
        edgecolor="#444444",
        linewidth=0.12,
        antialiased=True,
    )
    ax_pressure.plot_surface(
        np.full_like(yy, interface), yy, zz,
        color="none", edgecolor="#222222", linewidth=0.5, alpha=0.25,
    )
    ax_pressure.set_title("(b) OGS steady-state pressure")
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=pressure_norm, cmap=pressure_cmap),
        ax=ax_pressure,
        shrink=0.68,
        pad=0.10,
    )
    colorbar.set_label("Pressure (kPa)")
    for axis in (ax_model, ax_pressure):
        axis.set_xlabel("x (m)", labelpad=3)
        axis.set_ylabel("y (m)", labelpad=3)
        axis.set_zlabel("z (m)", labelpad=2)
        axis.set_xticks([0.0, interface, length])
        axis.set_yticks([0.0, width])
        axis.set_zticks([0.0, height])
        axis.tick_params(labelsize=7, pad=0)
        axis.set_box_aspect((length, width, 2.0 * height))
        axis.view_init(elev=22, azim=-58)
        axis.grid(False)
    ax_pressure.set_ylabel("")
    ax_pressure.set_zlabel("")
    save_figure(fig, "00a_two_layer_3d_model_pressure")
    return {"summary": summary, "profile": profile}


def read_boreholes(path: Path = EXCEL_PATH, sheet_name: str = "Sheet1") -> list[Borehole]:
    """Read the spreadsheet as explicit top-to-bottom lithologic intervals."""
    frame = pd.read_excel(path, sheet_name=sheet_name)
    required = ["钻孔编号", "座标（N）", "座标（E）", "孔口标高（m）"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Excel 缺少字段: {missing}")

    frame = frame.dropna(subset=required).copy()
    bottom_columns = [column for column in frame.columns if "底部标高" in str(column)]
    if not bottom_columns:
        raise ValueError("Excel 中未找到任何底部标高列")

    paired_columns: list[tuple[str, str]] = []
    for bottom_column in bottom_columns:
        column_index = frame.columns.get_loc(bottom_column)
        if column_index + 1 >= len(frame.columns):
            raise ValueError(f"{bottom_column} 后缺少岩性列")
        paired_columns.append((bottom_column, frame.columns[column_index + 1]))

    boreholes: list[Borehole] = []
    for _, row in frame.iterrows():
        previous = float(row["孔口标高（m）"])
        intervals: list[Interval] = []
        for bottom_column, lithology_column in paired_columns:
            bottom_value = row[bottom_column]
            lithology_value = row[lithology_column]
            if pd.isna(bottom_value) or pd.isna(lithology_value):
                continue
            bottom = float(bottom_value)
            name = str(lithology_value).strip()
            if bottom >= previous:
                raise ValueError(
                    f"钻孔 {row['钻孔编号']} 的界面未按深度递减: {previous} -> {bottom}"
                )
            intervals.append(Interval(top=previous, bottom=bottom, name=name))
            previous = bottom
        if intervals:
            boreholes.append(
                Borehole(
                    borehole_id=str(row["钻孔编号"]).strip(),
                    x=float(row["座标（E）"]),
                    y=float(row["座标（N）"]),
                    top=float(row["孔口标高（m）"]),
                    intervals=tuple(intervals),
                )
            )

    if not boreholes:
        raise ValueError("Excel 中没有有效钻孔区间")
    return boreholes


def material_names_from_boreholes(boreholes: Sequence[Borehole]) -> list[str]:
    return sorted({interval.name for borehole in boreholes for interval in borehole.intervals})


def lithology_at(borehole: Borehole, elevation: float) -> str | None:
    """Return the observed lithology at an absolute elevation in one borehole."""
    for interval in borehole.intervals:
        if interval.bottom <= elevation <= interval.top:
            return interval.name
    return None


def _scaled_coordinates(points: np.ndarray, origin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=float) - origin) / scale


def _fit_top_surface(
    boreholes: Sequence[Borehole], query_xy: np.ndarray
) -> np.ndarray:
    sample_xy = np.array([[borehole.x, borehole.y] for borehole in boreholes], dtype=float)
    sample_top = np.array([borehole.top for borehole in boreholes], dtype=float)
    xy_origin = sample_xy.min(axis=0)
    xy_scale = np.maximum(np.ptp(sample_xy, axis=0), 1.0)
    model = RBFInterpolator(
        _scaled_coordinates(sample_xy, xy_origin, xy_scale),
        sample_top,
        kernel=RBF_KERNEL,
        smoothing=RBF_SMOOTHING,
        neighbors=min(RBF_NEIGHBORS, len(sample_xy)),
    )
    top = model(_scaled_coordinates(query_xy, xy_origin, xy_scale))
    # Restrained clipping protects the small padded rim from unstable RBF
    # extrapolation without altering the values at borehole controls.
    return np.clip(top, sample_top.min() - 2.0, sample_top.max() + 2.0)


def _categorical_training_samples(
    boreholes: Sequence[Borehole], material_names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    name_to_id = {name: index for index, name in enumerate(material_names)}
    points: list[list[float]] = []
    labels: list[int] = []
    for borehole in boreholes:
        for interval in borehole.intervals:
            thickness = interval.top - interval.bottom
            segment_count = max(2, int(math.ceil(thickness / RBF_INTERVAL_STEP)))
            edges = np.linspace(interval.bottom, interval.top, segment_count + 1)
            elevations = 0.5 * (edges[:-1] + edges[1:])
            for elevation in elevations:
                points.append([borehole.x, borehole.y, float(elevation)])
                labels.append(name_to_id[interval.name])
    point_array = np.asarray(points, dtype=float)
    label_array = np.asarray(labels, dtype=int)
    one_hot = np.eye(len(material_names), dtype=float)[label_array]
    return point_array, label_array, one_hot


def construct_rbf_grid(
    boreholes: Sequence[Borehole], nx: int = NX, ny: int = NY, nz: int = NZ
) -> dict:
    """Construct terrain-following nodes and categorical RBF cell labels."""
    xs = np.array([borehole.x for borehole in boreholes])
    ys = np.array([borehole.y for borehole in boreholes])
    padding = PADDING_RATIO * max(np.ptp(xs), np.ptp(ys))
    gx = np.linspace(xs.min() - padding, xs.max() + padding, nx)
    gy = np.linspace(ys.min() - padding, ys.max() + padding, ny)
    xx, yy = np.meshgrid(gx, gy, indexing="xy")
    top = _fit_top_surface(boreholes, np.column_stack([xx.ravel(), yy.ravel()])).reshape(ny, nx)
    global_bottom = min(borehole.bottom for borehole in boreholes)
    if np.any(top <= global_bottom):
        raise ValueError("RBF 地表低于或等于模型底面")

    # k=0 is the RBF ground surface; k=nz is the global horizontal base.
    sigma = np.linspace(1.0, 0.0, nz + 1)[:, None, None]
    surfaces = global_bottom + sigma * (top[None, :, :] - global_bottom)

    cell_centers: list[list[float]] = []
    cell_indices: list[tuple[int, int, int]] = []
    for k in range(nz):
        for j in range(ny - 1):
            for i in range(nx - 1):
                x_center = 0.5 * (gx[i] + gx[i + 1])
                y_center = 0.5 * (gy[j] + gy[j + 1])
                z_center = 0.125 * (
                    surfaces[k, j, i]
                    + surfaces[k, j, i + 1]
                    + surfaces[k, j + 1, i]
                    + surfaces[k, j + 1, i + 1]
                    + surfaces[k + 1, j, i]
                    + surfaces[k + 1, j, i + 1]
                    + surfaces[k + 1, j + 1, i]
                    + surfaces[k + 1, j + 1, i + 1]
                )
                cell_centers.append([x_center, y_center, float(z_center)])
                cell_indices.append((k, j, i))
    cell_centers_array = np.asarray(cell_centers, dtype=float)

    material_names = material_names_from_boreholes(boreholes)
    training_points, training_labels, one_hot = _categorical_training_samples(
        boreholes, material_names
    )
    coordinate_origin = training_points.min(axis=0)
    coordinate_scale = np.maximum(np.ptp(training_points, axis=0), 1.0)
    # A modest vertical anisotropy gives thin intervals enough influence while
    # retaining smooth lateral correlation.
    coordinate_scale[2] *= 0.75
    rbf = RBFInterpolator(
        _scaled_coordinates(training_points, coordinate_origin, coordinate_scale),
        one_hot,
        kernel=RBF_KERNEL,
        smoothing=RBF_SMOOTHING,
        neighbors=min(RBF_NEIGHBORS, len(training_points)),
    )
    scores = rbf(_scaled_coordinates(cell_centers_array, coordinate_origin, coordinate_scale))
    labels = np.argmax(scores, axis=1).astype(int)

    # Hard conditioning: the nearest structured column to each borehole honors
    # the spreadsheet interval labels exactly wherever that borehole was logged.
    x_centers = 0.5 * (gx[:-1] + gx[1:])
    y_centers = 0.5 * (gy[:-1] + gy[1:])
    controlled_columns: dict[tuple[int, int], Borehole] = {}
    for borehole in boreholes:
        i = int(np.argmin(np.abs(x_centers - borehole.x)))
        j = int(np.argmin(np.abs(y_centers - borehole.y)))
        key = (j, i)
        existing = controlled_columns.get(key)
        if existing is None:
            controlled_columns[key] = borehole
        else:
            cell_xy = np.array([x_centers[i], y_centers[j]])
            old_distance = np.linalg.norm(cell_xy - np.array([existing.x, existing.y]))
            new_distance = np.linalg.norm(cell_xy - np.array([borehole.x, borehole.y]))
            if new_distance < old_distance:
                controlled_columns[key] = borehole

    name_to_id = {name: index for index, name in enumerate(material_names)}
    flat_lookup = {index_tuple: flat for flat, index_tuple in enumerate(cell_indices)}
    for (j, i), borehole in controlled_columns.items():
        for k in range(nz):
            flat = flat_lookup[(k, j, i)]
            observed_name = lithology_at(borehole, cell_centers_array[flat, 2])
            if observed_name is not None:
                labels[flat] = name_to_id[observed_name]

    # Guarantee representation of every observed unit.  This only activates for
    # very thin/rare units that fall between structured cell centers.
    represented = set(labels.tolist())
    cell_tree = cKDTree(
        _scaled_coordinates(cell_centers_array, coordinate_origin, coordinate_scale)
    )
    for material_id in range(len(material_names)):
        if material_id not in represented:
            class_points = training_points[training_labels == material_id]
            representative = class_points[len(class_points) // 2]
            _, nearest_cell = cell_tree.query(
                _scaled_coordinates(representative[None, :], coordinate_origin, coordinate_scale)[0]
            )
            labels[int(nearest_cell)] = material_id

    label_grid = labels.reshape(nz, ny - 1, nx - 1)
    return {
        "gx": gx,
        "gy": gy,
        "surfaces": surfaces,
        "global_bottom": float(global_bottom),
        "material_names": material_names,
        "cell_centers": cell_centers_array,
        "cell_indices": cell_indices,
        "labels": labels,
        "label_grid": label_grid,
        "training_points": training_points,
        "training_labels": training_labels,
    }


def _node_id(k: int, j: int, i: int, nx: int, ny: int) -> int:
    return k * nx * ny + j * nx + i + 1


def build_gmsh_mesh(grid: dict) -> Path:
    """Write the RBF-classified structured hexahedral mesh and boundaries."""
    ensure_directories()
    gx = grid["gx"]
    gy = grid["gy"]
    surfaces = grid["surfaces"]
    material_names = grid["material_names"]
    label_grid = grid["label_grid"]
    nz = surfaces.shape[0] - 1
    ny = len(gy)
    nx = len(gx)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.add("Borehole_RBF_Strata")
    try:
        volume_entities = {name: gmsh.model.addDiscreteEntity(3) for name in material_names}
        boundary_names = ["Left", "Right", "Front", "Back", "Bottom", "Top"]
        surface_entities = {name: gmsh.model.addDiscreteEntity(2) for name in boundary_names}

        node_tags: list[int] = []
        coordinates: list[float] = []
        for k in range(nz + 1):
            for j, y_value in enumerate(gy):
                for i, x_value in enumerate(gx):
                    node_tags.append(_node_id(k, j, i, nx, ny))
                    coordinates.extend([float(x_value), float(y_value), float(surfaces[k, j, i])])
        gmsh.model.mesh.addNodes(3, next(iter(volume_entities.values())), node_tags, coordinates)

        hex_by_material: dict[str, list[int]] = {name: [] for name in material_names}
        for k in range(nz):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    name = material_names[int(label_grid[k, j, i])]
                    hex_by_material[name].extend(
                        [
                            _node_id(k + 1, j, i, nx, ny),
                            _node_id(k + 1, j, i + 1, nx, ny),
                            _node_id(k + 1, j + 1, i + 1, nx, ny),
                            _node_id(k + 1, j + 1, i, nx, ny),
                            _node_id(k, j, i, nx, ny),
                            _node_id(k, j, i + 1, nx, ny),
                            _node_id(k, j + 1, i + 1, nx, ny),
                            _node_id(k, j + 1, i, nx, ny),
                        ]
                    )
        for name, connectivity in hex_by_material.items():
            if not connectivity:
                raise RuntimeError(f"RBF 网格未包含已观测岩性: {name}")
            gmsh.model.mesh.addElementsByType(volume_entities[name], 5, [], connectivity)

        faces: dict[str, list[int]] = {name: [] for name in boundary_names}
        for k in range(nz):
            for j in range(ny - 1):
                faces["Left"].extend(
                    [
                        _node_id(k + 1, j, 0, nx, ny),
                        _node_id(k, j, 0, nx, ny),
                        _node_id(k, j + 1, 0, nx, ny),
                        _node_id(k + 1, j + 1, 0, nx, ny),
                    ]
                )
                faces["Right"].extend(
                    [
                        _node_id(k + 1, j, nx - 1, nx, ny),
                        _node_id(k + 1, j + 1, nx - 1, nx, ny),
                        _node_id(k, j + 1, nx - 1, nx, ny),
                        _node_id(k, j, nx - 1, nx, ny),
                    ]
                )
            for i in range(nx - 1):
                faces["Front"].extend(
                    [
                        _node_id(k + 1, 0, i, nx, ny),
                        _node_id(k + 1, 0, i + 1, nx, ny),
                        _node_id(k, 0, i + 1, nx, ny),
                        _node_id(k, 0, i, nx, ny),
                    ]
                )
                faces["Back"].extend(
                    [
                        _node_id(k + 1, ny - 1, i, nx, ny),
                        _node_id(k, ny - 1, i, nx, ny),
                        _node_id(k, ny - 1, i + 1, nx, ny),
                        _node_id(k + 1, ny - 1, i + 1, nx, ny),
                    ]
                )
        for j in range(ny - 1):
            for i in range(nx - 1):
                faces["Top"].extend(
                    [
                        _node_id(0, j, i, nx, ny),
                        _node_id(0, j, i + 1, nx, ny),
                        _node_id(0, j + 1, i + 1, nx, ny),
                        _node_id(0, j + 1, i, nx, ny),
                    ]
                )
                faces["Bottom"].extend(
                    [
                        _node_id(nz, j, i, nx, ny),
                        _node_id(nz, j + 1, i, nx, ny),
                        _node_id(nz, j + 1, i + 1, nx, ny),
                        _node_id(nz, j, i + 1, nx, ny),
                    ]
                )
        for name, connectivity in faces.items():
            gmsh.model.mesh.addElementsByType(surface_entities[name], 3, [], connectivity)

        for name, entity in volume_entities.items():
            physical_group = gmsh.model.addPhysicalGroup(3, [entity])
            gmsh.model.setPhysicalName(3, physical_group, name)
        for name, entity in surface_entities.items():
            physical_group = gmsh.model.addPhysicalGroup(2, [entity])
            gmsh.model.setPhysicalName(2, physical_group, name)

        gmsh.write(str(MSH_FILE))
    finally:
        gmsh.finalize()
    return MSH_FILE


def convert_mesh_to_vtu(msh_file: Path = MSH_FILE) -> Path:
    executable = shutil.which("msh2vtu")
    if executable is None and sys.platform == "win32":
        candidates = [
            Path(sys.executable).parent / "Scripts" / "msh2vtu.exe",
            Path(sys.executable).parent / "msh2vtu.exe",
        ]
        executable = next((str(path) for path in candidates if path.exists()), None)
    if executable is None:
        raise FileNotFoundError("未在 OGS_env 中找到 msh2vtu")
    subprocess.run(
        [executable, str(msh_file), "-o", str(MESH_DIR), "-r"],
        check=True,
        cwd=BASE_DIR,
    )
    domain_file = MESH_DIR / f"{MESH_PREFIX}_domain.vtu"
    if not domain_file.exists():
        raise FileNotFoundError(f"msh2vtu 未生成 {domain_file}")
    return domain_file


def select_material_test_points(grid: dict) -> pd.DataFrame:
    """Select a geometric medoid cell centroid for every lithology."""
    records: list[dict] = []
    centers = grid["cell_centers"]
    labels = grid["labels"]
    for material_id, name in enumerate(grid["material_names"]):
        candidates = centers[labels == material_id]
        centroid = np.median(candidates, axis=0)
        selected = candidates[np.argmin(np.linalg.norm(candidates - centroid, axis=1))]
        records.append(
            {
                "material_id": material_id,
                "lithology": name,
                "x": selected[0],
                "y": selected[1],
                "z": selected[2],
                "cell_count": len(candidates),
            }
        )
    result = pd.DataFrame(records)
    result.to_csv(RESULTS_DIR / "material_test_points.csv", index=False, encoding="utf-8-sig")
    return result


def _farthest_point_subset(points: np.ndarray, count: int) -> np.ndarray:
    """Return deterministic, space-filling indices in normalized coordinates."""
    if len(points) <= count:
        return np.arange(len(points), dtype=int)
    span = np.ptp(points, axis=0)
    span[span == 0.0] = 1.0
    scaled = (points - np.min(points, axis=0)) / span
    centroid = np.median(scaled, axis=0)
    selected = [int(np.argmin(np.linalg.norm(scaled - centroid, axis=1)))]
    minimum_distance = np.linalg.norm(scaled - scaled[selected[0]], axis=1)
    while len(selected) < count:
        next_index = int(np.argmax(minimum_distance))
        selected.append(next_index)
        minimum_distance = np.minimum(
            minimum_distance,
            np.linalg.norm(scaled - scaled[next_index], axis=1),
        )
    return np.asarray(selected, dtype=int)


def select_sensitivity_test_points(
    geometry: dict,
    candidates_per_material: int = 12,
    perturbation_log10: float = 0.25,
    perturbation_porosity: float = 0.02,
    force: bool = False,
) -> pd.DataFrame:
    """Choose at least one monitoring point per lithology by local sensitivity.

    Candidates are first distributed through each material with deterministic
    farthest-point sampling.  A base OGS run and one log-permeability
    perturbation per material then provide normalized pressure and log-velocity
    sensitivities for both permeability and porosity.  Within each material,
    the candidate with the largest combined local sensitivity is selected.
    """
    ensure_directories()
    output_file = RESULTS_DIR / "material_test_points.csv"
    summary_file = RESULTS_DIR / "sensitivity_point_selection.json"
    candidates_file = RESULTS_DIR / "sensitivity_point_candidates.csv"
    if output_file.exists() and summary_file.exists() and not force:
        cached_summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if cached_summary.get("parameterization_version") != PARAMETERIZATION_VERSION:
            force = True
        else:
            selected_frame = pd.DataFrame(cached_summary["selected_points"])
            selected_frame.to_csv(output_file, index=False, encoding="utf-8-sig")
            plot_geological_model(
                geometry["grid"], geometry["boreholes"], selected_frame
            )
            return selected_frame

    grid = geometry["grid"]
    centers = np.asarray(grid["cell_centers"], dtype=float)
    labels = np.asarray(grid["labels"], dtype=int)
    material_names = list(grid["material_names"])
    candidate_records: list[dict] = []
    candidate_points: list[np.ndarray] = []
    for material_id, name in enumerate(material_names):
        material_points = centers[labels == material_id]
        subset = _farthest_point_subset(material_points, candidates_per_material)
        for local_index in subset:
            point = material_points[int(local_index)]
            candidate_points.append(point)
            candidate_records.append(
                {
                    "candidate_id": len(candidate_records),
                    "material_id": material_id,
                    "lithology": name,
                    "x": point[0],
                    "y": point[1],
                    "z": point[2],
                    "cell_count": int(len(material_points)),
                }
            )
    targets = np.asarray(candidate_points, dtype=float)
    true_parameters = TRUE_PARAMETER_VECTOR.copy()
    base_permeability, base_porosity = material_properties_from_parameters(true_parameters)
    base = run_groundwater_borehole_model(
        "sensor_selection_base",
        permeabilities=base_permeability,
        porosities=base_porosity,
        targets=targets,
        keep_raw=False,
    )
    pressure_scale = np.maximum(np.abs(base["pressure"]), 1.0e4)
    permeability_scores = np.empty((len(targets), len(OPTIMIZED_MATERIALS)), dtype=float)
    porosity_scores = np.empty_like(permeability_scores)
    for parameter_index, name in enumerate(OPTIMIZED_MATERIALS):
        perturbed = true_parameters.copy()
        perturbed[parameter_index] += perturbation_log10
        permeability_map, porosity_map = material_properties_from_parameters(perturbed)
        simulation = run_groundwater_borehole_model(
            f"sensor_selection_logk_{parameter_index:02d}",
            permeabilities=permeability_map,
            porosities=porosity_map,
            targets=targets,
            keep_raw=False,
        )
        pressure_sensitivity = (
            (simulation["pressure"] - base["pressure"])
            / pressure_scale
            / perturbation_log10
        )
        velocity_sensitivity = (
            np.log10(np.clip(simulation["velocity"], 1.0e-30, None))
            - np.log10(np.clip(base["velocity"], 1.0e-30, None))
        ) / perturbation_log10
        permeability_scores[:, parameter_index] = np.sqrt(
            np.mean(pressure_sensitivity**2 + velocity_sensitivity**2, axis=1)
        )

        perturbed = true_parameters.copy()
        phi_index = len(OPTIMIZED_MATERIALS) + parameter_index
        delta_phi = min(
            perturbation_porosity,
            PARAMETER_BOUNDS[phi_index][1] - perturbed[phi_index],
        )
        perturbed[phi_index] += delta_phi
        permeability_map, porosity_map = material_properties_from_parameters(perturbed)
        simulation = run_groundwater_borehole_model(
            f"sensor_selection_phi_{parameter_index:02d}",
            permeabilities=permeability_map,
            porosities=porosity_map,
            targets=targets,
            keep_raw=False,
        )
        pressure_sensitivity = (
            (simulation["pressure"] - base["pressure"]) / pressure_scale / delta_phi
        )
        velocity_sensitivity = (
            np.log10(np.clip(simulation["velocity"], 1.0e-30, None))
            - np.log10(np.clip(base["velocity"], 1.0e-30, None))
        ) / delta_phi
        porosity_scores[:, parameter_index] = np.sqrt(
            np.mean(pressure_sensitivity**2 + velocity_sensitivity**2, axis=1)
        )

    candidate_frame = pd.DataFrame(candidate_records)
    for parameter_index, name in enumerate(OPTIMIZED_MATERIALS):
        candidate_frame[f"sensitivity_log10K_{name}"] = permeability_scores[:, parameter_index]
        candidate_frame[f"sensitivity_phi_{name}"] = porosity_scores[:, parameter_index]
    candidate_frame.to_csv(candidates_file, index=False, encoding="utf-8-sig")

    selected_records: list[dict] = []
    for material_id, name in enumerate(material_names):
        mask = candidate_frame["material_id"].to_numpy(dtype=int) == material_id
        parameter_index = OPTIMIZED_MATERIALS.index(name)
        eligible_indices = np.flatnonzero(mask)
        own_k = permeability_scores[eligible_indices, parameter_index]
        own_phi = porosity_scores[eligible_indices, parameter_index]
        k_scale = max(float(np.max(own_k)), 1.0e-15)
        phi_scale = max(float(np.max(own_phi)), 1.0e-15)
        combined = np.sqrt((own_k / k_scale) ** 2 + (own_phi / phi_scale) ** 2)
        selected_index = eligible_indices[int(np.argmax(combined))]
        selected = candidate_frame.iloc[int(selected_index)]
        selected_records.append(
            {
                "material_id": material_id,
                "lithology": name,
                "x": float(selected["x"]),
                "y": float(selected["y"]),
                "z": float(selected["z"]),
                "cell_count": int(selected["cell_count"]),
                "candidate_count": int(np.sum(mask)),
                "sensitivity_log10K": float(permeability_scores[selected_index, parameter_index]),
                "sensitivity_porosity": float(porosity_scores[selected_index, parameter_index]),
                "sensitivity_score": float(np.max(combined)),
                "selection_method": "within-layer max combined K-porosity local sensitivity",
            }
        )
    selected_frame = pd.DataFrame(selected_records)
    selected_frame.to_csv(output_file, index=False, encoding="utf-8-sig")
    selection_summary = {
        "parameterization_version": PARAMETERIZATION_VERSION,
        "method": "stratified farthest-point candidates followed by within-layer maximum combined K-porosity sensitivity",
        "candidate_count": int(len(candidate_frame)),
        "candidates_per_material_maximum": int(candidates_per_material),
        "log10_permeability_perturbation": float(perturbation_log10),
        "porosity_perturbation": float(perturbation_porosity),
        "selected_points": selected_records,
    }
    summary_file.write_text(
        json.dumps(selection_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_geological_model(grid, geometry["boreholes"], selected_frame)
    return selected_frame


def plot_geological_model(
    grid: dict, boreholes: Sequence[Borehole], test_points: pd.DataFrame
) -> tuple[Path, Path]:
    set_scientific_style()
    names = grid["material_names"]
    colors = [MATERIAL_COLORS.get(name, "#777777") for name in names]
    cmap = ListedColormap(colors)
    fig = plt.figure(figsize=(7.2, 6.2), constrained_layout=True)
    layout = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    ax_plan = fig.add_subplot(layout[0, 0])
    ax_cross = fig.add_subplot(layout[0, 1])
    ax_3d = fig.add_subplot(layout[1, :], projection="3d")

    ax_plan.scatter(
        [borehole.x for borehole in boreholes],
        [borehole.y for borehole in boreholes],
        s=14,
        c="#222222",
        marker="+",
        linewidth=0.7,
        label="Boreholes",
    )
    ax_plan.scatter(test_points["x"], test_points["y"], s=22, c=colors, edgecolor="black", linewidth=0.35)
    ax_plan.set_xlabel("Easting (m)")
    ax_plan.set_ylabel("Northing (m)")
    ax_plan.set_title("(a) Borehole and test-point plan")
    ax_plan.set_aspect("equal", adjustable="box")
    ax_plan.grid(True)

    middle_j = (len(grid["gy"]) - 2) // 2
    x_edges = np.tile(grid["gx"], (grid["surfaces"].shape[0], 1))
    z_edges = grid["surfaces"][:, middle_j, :]
    cross_labels = grid["label_grid"][:, middle_j, :]
    ax_cross.pcolormesh(x_edges, z_edges, cross_labels, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, shading="flat")
    ax_cross.axhline(grid["global_bottom"], color="black", linestyle="--", linewidth=0.8)
    ax_cross.set_xlabel("Easting (m)")
    ax_cross.set_ylabel("Elevation (m)")
    ax_cross.set_title("(b) Central RBF lithology section")
    ax_cross.grid(False)

    centers = grid["cell_centers"]
    labels = grid["labels"]
    stride = max(1, len(centers) // 9000)
    sampled = np.arange(0, len(centers), stride)
    ax_3d.scatter(
        centers[sampled, 0],
        centers[sampled, 1],
        centers[sampled, 2],
        c=np.array(colors, dtype=object)[labels[sampled]],
        s=1.2,
        alpha=0.32,
        depthshade=False,
    )
    for _, row in test_points.iterrows():
        ax_3d.scatter(row["x"], row["y"], row["z"], c=colors[int(row["material_id"])], s=26, edgecolor="black", linewidth=0.4)
    ax_3d.set_xlabel("Easting (m)", labelpad=6)
    ax_3d.set_ylabel("Northing (m)", labelpad=6)
    ax_3d.set_zlabel("Elevation (m)", labelpad=5)
    ax_3d.set_title("(c) Three-dimensional categorical RBF model")
    ax_3d.view_init(elev=23, azim=-62)

    handles = [
        mpl.lines.Line2D(
            [0], [0], marker="s", linestyle="none", markerfacecolor=color,
            markeredgecolor="none", label=MATERIAL_LABELS_EN.get(name, name), markersize=6,
        )
        for name, color in zip(names, colors)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.2, handletextpad=0.4)
    return save_figure(fig, "01_rbf_geological_model")


def build_geometry() -> dict:
    """End-to-end RBF geometry construction, conversion, and QA output."""
    ensure_directories()
    boreholes = read_boreholes()
    grid = construct_rbf_grid(boreholes)
    build_gmsh_mesh(grid)
    domain_file = convert_mesh_to_vtu()
    test_points = select_material_test_points(grid)
    plot_geological_model(grid, boreholes, test_points)

    counts = {
        name: int(np.sum(grid["labels"] == index))
        for index, name in enumerate(grid["material_names"])
    }
    summary = {
        "borehole_count": len(boreholes),
        "material_names": grid["material_names"],
        "material_cell_counts": counts,
        "global_horizontal_bottom_elevation_m": grid["global_bottom"],
        "grid_nodes": [NX, NY, NZ + 1],
        "hexahedron_count": int(len(grid["labels"])),
        "rbf": {
            "kernel": RBF_KERNEL,
            "neighbors": RBF_NEIGHBORS,
            "smoothing": RBF_SMOOTHING,
            "interval_sampling_step_m": RBF_INTERVAL_STEP,
            "hard_conditioned_borehole_columns": True,
        },
        "domain_file": str(domain_file),
    }
    (RESULTS_DIR / "geometry_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"boreholes": boreholes, "grid": grid, "test_points": test_points, "summary": summary}


def _expand_material_property(
    value: dict[str, float] | float | None,
    material_names: Sequence[str],
    default: float,
    property_name: str,
) -> dict[str, float]:
    if value is None:
        return {name: float(default) for name in material_names}
    if np.isscalar(value):
        return {name: float(value) for name in material_names}
    unknown = set(value) - set(material_names)
    if unknown:
        raise ValueError(f"{property_name} 中存在未知岩性: {sorted(unknown)}")
    return {name: float(value.get(name, default)) for name in material_names}


def _safe_run_directory(run_name: str) -> Path:
    safe_name = "".join(character for character in run_name if character.isalnum() or character in "-_")
    if not safe_name or safe_name != run_name:
        raise ValueError("run_name 仅允许字母、数字、连字符和下划线")
    run_directory = (SIMULATION_DIR / safe_name).resolve()
    if SIMULATION_DIR.resolve() not in run_directory.parents:
        raise ValueError("模拟输出目录越界")
    run_directory.mkdir(parents=True, exist_ok=True)
    # Only remove files generated by an earlier execution with the same run id.
    for old_file in run_directory.glob("gw*"):
        if old_file.is_file():
            old_file.unlink()
    return run_directory


def run_groundwater_borehole_model(
    run_name: str,
    permeabilities: dict[str, float] | None = None,
    porosities: dict[str, float] | float | None = None,
    storages: dict[str, float] | float | None = None,
    p_left: float = 1.0e7,
    p_right: float = 0.0,
    t_end: float | None = None,
    dt: float | None = None,
    time_points_days: Sequence[float] | None = None,
    targets: Sequence[Sequence[float]] | None = None,
    keep_raw: bool = False,
    target_sampling: str = "interpolate",
) -> dict:
    """Run one transient OGS liquid-flow simulation and extract target series."""
    import ogstools as ot
    import pyvista as pv

    ensure_directories()
    material_names = sorted(DEFAULT_PERMEABILITIES)
    material_ids = {name: index for index, name in enumerate(material_names)}
    permeability_map = DEFAULT_PERMEABILITIES.copy()
    if permeabilities is not None:
        unknown = set(permeabilities) - set(material_names)
        if unknown:
            raise ValueError(f"permeabilities 中存在未知岩性: {sorted(unknown)}")
        permeability_map.update({name: float(value) for name, value in permeabilities.items()})
    if porosities is None:
        porosity_map = {
            name: float(DEFAULT_POROSITIES[name]) for name in material_names
        }
    else:
        porosity_map = _expand_material_property(
            porosities, material_names, 0.30, "porosities"
        )
    if storages is None:
        storage_map = {
            name: float(porosity_map[name] * FLUID_COMPRESSIBILITY)
            for name in material_names
        }
    else:
        storage_map = _expand_material_property(
            storages, material_names, DEFAULT_PRESSURE_STORAGE, "storages"
        )

    if time_points_days is None and t_end is None and dt is None:
        schedule_days = MAIN_TIME_POINTS_DAYS.copy()
    elif time_points_days is not None:
        schedule_days = np.asarray(time_points_days, dtype=float)
    else:
        effective_t_end = T_END if t_end is None else float(t_end)
        effective_dt = DT if dt is None else float(dt)
        if effective_dt <= 0 or effective_t_end <= 0:
            raise ValueError("dt 和 t_end 必须大于 0")
        repeat = int(round(effective_t_end / effective_dt))
        if repeat < 1 or not np.isclose(repeat * effective_dt, effective_t_end):
            raise ValueError("t_end 必须是 dt 的整数倍")
        schedule_days = np.arange(repeat + 1, dtype=float) * effective_dt / SECONDS_PER_DAY
    if schedule_days.ndim != 1 or len(schedule_days) < 2:
        raise ValueError("time_points_days 至少需要包含 0 和一个正时间")
    if not np.isclose(schedule_days[0], 0.0):
        schedule_days = np.insert(schedule_days, 0, 0.0)
    if np.any(np.diff(schedule_days) <= 0.0):
        raise ValueError("time_points_days 必须严格递增")
    schedule_seconds = schedule_days * SECONDS_PER_DAY
    increments = np.diff(schedule_seconds)
    time_pairs_xml = "".join(
        f"<pair><repeat>1</repeat><delta_t>{increment:.16g}</delta_t></pair>"
        for increment in increments
    )
    t_end_seconds = float(schedule_seconds[-1])
    repeat = int(len(increments))

    domain_file = MESH_DIR / f"{MESH_PREFIX}_domain.vtu"
    left_file = MESH_DIR / f"{MESH_PREFIX}_Left.vtu"
    right_file = MESH_DIR / f"{MESH_PREFIX}_Right.vtu"
    for mesh_file in (domain_file, left_file, right_file):
        if not mesh_file.exists():
            raise FileNotFoundError(f"缺少 {mesh_file.name}，请先运行 build_geometry()")

    domain = pv.read(domain_file)
    if "MaterialIDs" not in domain.cell_data:
        raise ValueError(f"{domain_file.name} 中没有 MaterialIDs")
    actual_ids = set(np.unique(domain.cell_data["MaterialIDs"]).astype(int))
    expected_ids = set(material_ids.values())
    if actual_ids != expected_ids:
        raise ValueError(
            f"网格 MaterialIDs={sorted(actual_ids)}，配置要求 {sorted(expected_ids)}"
        )

    media_blocks: list[str] = []
    for name in material_names:
        media_blocks.append(
            f"""
        <medium id="{material_ids[name]}">
            <phases>
                <phase>
                    <type>AqueousLiquid</type>
                    <properties>
                        <property><name>viscosity</name><type>Constant</type><value>1e-3</value></property>
                        <property><name>density</name><type>Constant</type><value>{FLUID_DENSITY:.16g}</value></property>
                        <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
                    </properties>
                </phase>
            </phases>
            <properties>
                <property><name>permeability</name><type>Constant</type><value>{permeability_map[name]:.16g}</value></property>
                <property><name>porosity</name><type>Constant</type><value>{porosity_map[name]:.16g}</value></property>
                <property><name>storage</name><type>Constant</type><value>{storage_map[name]:.16g}</value></property>
                <property><name>reference_temperature</name><type>Constant</type><value>293.15</value></property>
            </properties>
        </medium>"""
        )
    media_xml = "\n".join(media_blocks)
    run_directory = _safe_run_directory(run_name)
    project_file = run_directory / "groundwater_rbf.prj"
    project_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenGeoSysProject>
    <meshes>
        <mesh>{domain_file.as_posix()}</mesh>
        <mesh>{left_file.as_posix()}</mesh>
        <mesh>{right_file.as_posix()}</mesh>
    </meshes>
    <processes>
        <process>
            <name>gw</name><type>LIQUID_FLOW</type><integration_order>2</integration_order>
            <process_variables><process_variable>pressure</process_variable></process_variables>
            <secondary_variables><secondary_variable name="darcy_velocity"/></secondary_variables>
            <specific_body_force>0 0 0</specific_body_force>
        </process>
    </processes>
    <time_loop>
        <processes>
            <process ref="gw">
                <nonlinear_solver>picard</nonlinear_solver>
                <convergence_criterion><type>DeltaX</type><norm_type>NORM2</norm_type><abstol>1e-5</abstol></convergence_criterion>
                <time_discretization><type>BackwardEuler</type></time_discretization>
                <time_stepping>
                    <type>FixedTimeStepping</type><t_initial>0</t_initial><t_end>{t_end_seconds:.16g}</t_end>
                    <timesteps>{time_pairs_xml}</timesteps>
                </time_stepping>
            </process>
        </processes>
        <output>
            <type>VTK</type><prefix>gw</prefix>
            <timesteps><pair><repeat>{repeat}</repeat><each_steps>1</each_steps></pair></timesteps>
            <variables><variable>pressure</variable><variable>darcy_velocity</variable></variables>
        </output>
    </time_loop>
    <media>{media_xml}
    </media>
    <parameters>
        <parameter><name>p0</name><type>Constant</type><value>{p_right:.16g}</value></parameter>
        <parameter><name>p_left</name><type>Constant</type><value>{p_left:.16g}</value></parameter>
        <parameter><name>p_right</name><type>Constant</type><value>{p_right:.16g}</value></parameter>
    </parameters>
    <process_variables>
        <process_variable>
            <name>pressure</name><components>1</components><order>1</order><initial_condition>p0</initial_condition>
            <boundary_conditions>
                <boundary_condition><mesh>{left_file.stem}</mesh><type>Dirichlet</type><parameter>p_left</parameter></boundary_condition>
                <boundary_condition><mesh>{right_file.stem}</mesh><type>Dirichlet</type><parameter>p_right</parameter></boundary_condition>
            </boundary_conditions>
        </process_variable>
    </process_variables>
    <nonlinear_solvers>
        <nonlinear_solver><name>picard</name><type>Picard</type><max_iter>50</max_iter><linear_solver>linear</linear_solver></nonlinear_solver>
    </nonlinear_solvers>
    <linear_solvers>
        <linear_solver>
            <name>linear</name>
            <eigen>
                <solver_type>CG</solver_type>
                <precon_type>DIAGONAL</precon_type>
                <max_iteration_step>4000</max_iteration_step>
                <error_tolerance>1e-12</error_tolerance>
            </eigen>
        </linear_solver>
    </linear_solvers>
</OpenGeoSysProject>
"""
    project_file.write_text(project_xml, encoding="utf-8")

    started = time.perf_counter()
    model = ot.Project(input_file=project_file, output_file=project_file)
    model.run_model(logfile=run_directory / "ogs.log", args=f'-o "{run_directory}"')
    elapsed = time.perf_counter() - started

    pvd_file = run_directory / "gw.pvd"
    if not pvd_file.exists():
        raise FileNotFoundError(f"OGS 未生成 {pvd_file}")
    reader = pv.PVDReader(pvd_file)
    times = np.asarray(reader.time_values, dtype=float)
    if len(times) != repeat + 1 or not np.isclose(times[-1], t_end_seconds):
        raise RuntimeError(
            f"OGS未完成计划时间网格：得到{len(times)}个时刻、末时刻{times[-1] if len(times) else np.nan:g}s，"
            f"期望{repeat + 1}个时刻、末时刻{t_end_seconds:g}s"
        )
    target_array = (
        np.empty((0, 3), dtype=float)
        if targets is None
        else np.asarray(targets, dtype=float).reshape(-1, 3)
    )
    pressure_series = [[] for _ in target_array]
    velocity_series = [[] for _ in target_array]
    sample_points: np.ndarray | None = None
    point_indices: list[int] = []

    for time_value in times:
        reader.set_active_time_value(float(time_value))
        result_mesh = reader.read()
        if isinstance(result_mesh, pv.MultiBlock):
            result_mesh = result_mesh.combine()
        if "pressure" not in result_mesh.point_data:
            result_mesh = result_mesh.cell_data_to_point_data()
        for variable in ("pressure", "darcy_velocity"):
            if variable not in result_mesh.point_data:
                raise KeyError(f"OGS 结果中没有 {variable} 节点数据")
        if target_sampling == "interpolate":
            sampled = pv.PolyData(target_array).sample(result_mesh)
            if not np.all(sampled["vtkValidPointMask"]):
                raise ValueError("A monitoring location lies outside the released mesh")
            sample_points = target_array.copy()
            for i in range(len(target_array)):
                pressure_series[i].append(float(sampled["pressure"][i]))
                velocity_series[i].append(float(np.linalg.norm(sampled["darcy_velocity"][i])))
        elif target_sampling == "nearest":
            if sample_points is None and len(target_array):
                point_indices = [int(np.argmin(np.linalg.norm(result_mesh.points-t, axis=1))) for t in target_array]
                sample_points = result_mesh.points[point_indices].copy()
            for i, index in enumerate(point_indices):
                pressure_series[i].append(float(result_mesh["pressure"][index]))
                velocity_series[i].append(float(np.linalg.norm(result_mesh["darcy_velocity"][index])))
        else:
            raise ValueError("target_sampling must be interpolate or nearest")

    result = {
        "times": times,
        "targets": target_array,
        "sample_points": np.empty((0, 3), dtype=float) if sample_points is None else sample_points,
        "pressure": np.asarray(pressure_series, dtype=float),
        "velocity": np.asarray(velocity_series, dtype=float),
        "permeabilities": permeability_map,
        "porosities": porosity_map,
        "storage": storage_map,
        "elapsed_seconds": elapsed,
        "run_directory": run_directory,
        "project_file": project_file,
        "pvd_file": pvd_file,
    }
    if not keep_raw:
        for raw_file in run_directory.glob("gw_ts_*.vtu"):
            raw_file.unlink(missing_ok=True)
        pvd_file.unlink(missing_ok=True)
    return result


def result_feature_vector(result: dict) -> np.ndarray:
    pressure = np.asarray(result["pressure"], dtype=float).ravel()
    log_velocity = np.log10(np.clip(np.asarray(result["velocity"], dtype=float), 1.0e-30, None)).ravel()
    return np.concatenate([pressure, log_velocity])


def permeabilities_from_log_parameters(log_parameters: Sequence[float]) -> dict[str, float]:
    """Expand the first seven log-permeability coordinates to a material map."""
    permeability_map = DEFAULT_PERMEABILITIES.copy()
    for name, log_value in zip(OPTIMIZED_MATERIALS, log_parameters):
        permeability_map[name] = float(10.0 ** float(log_value))
    return permeability_map


def material_properties_from_parameters(
    parameters: Sequence[float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Decode the 14-D vector [log10(K1..K7), phi1..phi7]."""
    values = np.asarray(parameters, dtype=float)
    if values.shape != (PARAMETER_COUNT,):
        raise ValueError(
            f"参数向量应为 {PARAMETER_COUNT} 维，实际形状为 {values.shape}"
        )
    permeabilities = permeabilities_from_log_parameters(values[: len(OPTIMIZED_MATERIALS)])
    porosities = {
        name: float(value)
        for name, value in zip(
            OPTIMIZED_MATERIALS, values[len(OPTIMIZED_MATERIALS) :]
        )
    }
    return permeabilities, porosities


def parameter_record(parameters: Sequence[float]) -> dict[str, float]:
    """Return stable, explicit CSV column names for the full inversion vector."""
    return {
        name: float(value)
        for name, value in zip(PARAMETER_NAMES, np.asarray(parameters, dtype=float))
    }


def synthetic_observations(
    test_points: pd.DataFrame,
    noise_fraction: float = 0.002,
    force: bool = False,
) -> dict:
    """Generate and persist a deterministic synthetic observation experiment."""
    ensure_directories()
    observation_file = RESULTS_DIR / "synthetic_observations.npz"
    if observation_file.exists() and not force:
        loaded = np.load(observation_file, allow_pickle=True)
        return {
            "times": loaded["times"],
            "targets": loaded["targets"],
            "pressure": loaded["pressure"],
            "velocity": loaded["velocity"],
            "true_parameters": loaded["true_parameters"],
            "true_log_parameters": loaded["true_parameters"][: len(OPTIMIZED_MATERIALS)],
            "true_porosities": loaded["true_parameters"][len(OPTIMIZED_MATERIALS) :],
            "material_names": loaded["material_names"].astype(str).tolist(),
        }

    targets = test_points[["x", "y", "z"]].to_numpy(dtype=float)
    true_parameters = TRUE_PARAMETER_VECTOR.copy()
    permeability_map, porosity_map = material_properties_from_parameters(true_parameters)
    raw = run_groundwater_borehole_model(
        "synthetic_truth",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=targets,
        keep_raw=True,
    )
    rng = np.random.default_rng(SEED)
    pressure = raw["pressure"] * (1.0 + noise_fraction * rng.standard_normal(raw["pressure"].shape))
    velocity = raw["velocity"] * (1.0 + noise_fraction * rng.standard_normal(raw["velocity"].shape))
    velocity = np.clip(velocity, 1.0e-30, None)
    np.savez_compressed(
        observation_file,
        times=raw["times"],
        targets=targets,
        pressure=pressure,
        velocity=velocity,
        true_parameters=true_parameters,
        material_names=np.array(test_points["lithology"].tolist(), dtype=str),
    )
    return {
        "times": raw["times"],
        "targets": targets,
        "pressure": pressure,
        "velocity": velocity,
        "true_parameters": true_parameters,
        "true_log_parameters": true_parameters[: len(OPTIMIZED_MATERIALS)],
        "true_porosities": true_parameters[len(OPTIMIZED_MATERIALS) :],
        "material_names": test_points["lithology"].tolist(),
    }


def plot_forward_test(result: dict, test_points: pd.DataFrame) -> tuple[Path, Path]:
    """Plot pressure/velocity series for one selected point in every material."""
    set_scientific_style()
    colors = [MATERIAL_COLORS.get(name, "#777777") for name in test_points["lithology"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    for index, row in test_points.iterrows():
        label = f"M{int(row['material_id']) + 1}"
        time_days = result["times"] / SECONDS_PER_DAY
        axes[0].plot(time_days, result["pressure"][index] / 1.0e6, marker="o", markersize=2.5, color=colors[index], label=label)
        axes[1].plot(time_days, result["velocity"][index], marker="o", markersize=2.5, color=colors[index], label=label)
    axes[0].set_xlabel("Time (d)")
    axes[0].set_xscale("symlog", linthresh=0.01)
    axes[0].set_ylabel("Pressure (MPa)")
    axes[0].set_title("(a) Pressure response")
    axes[0].grid(True)
    axes[1].set_xlabel("Time (d)")
    axes[1].set_xscale("symlog", linthresh=0.01)
    axes[1].set_ylabel(r"Darcy velocity magnitude (m s$^{-1}$)")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) Velocity response")
    axes[1].grid(True, which="both")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=7, title="Lithology test point")
    return save_figure(fig, "02_forward_test_by_lithology")


def run_forward_test(test_points: pd.DataFrame, keep_raw: bool = True) -> dict:
    targets = test_points[["x", "y", "z"]].to_numpy(dtype=float)
    result = run_groundwater_borehole_model(
        "forward_test", targets=targets, keep_raw=keep_raw
    )
    np.savez_compressed(
        RESULTS_DIR / "forward_test_results.npz",
        times=result["times"],
        targets=result["targets"],
        sample_points=result["sample_points"],
        pressure=result["pressure"],
        velocity=result["velocity"],
    )
    plot_forward_test(result, test_points)
    return result


def run_time_horizon_stability_study(
    test_points: pd.DataFrame,
    relative_tolerance: float = 1.0e-3,
    force: bool = False,
) -> dict:
    """Verify that the final simulation horizon is effectively stationary.

    Stability requires both the maximum normalized pressure change and maximum
    log10-velocity change to remain below the tolerance for two consecutive
    output intervals.  The long logarithmic schedule keeps this one OGS run
    inexpensive while retaining the early transient required by porosity.
    """
    ensure_directories()
    summary_file = RESULTS_DIR / "time_horizon_stability_summary.json"
    csv_file = RESULTS_DIR / "time_horizon_stability.csv"
    if summary_file.exists() and csv_file.exists() and not force:
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if summary.get("parameterization_version") == PARAMETERIZATION_VERSION:
            return {"summary": summary, "history": pd.read_csv(csv_file)}

    targets = test_points[["x", "y", "z"]].to_numpy(dtype=float)
    permeability_map, porosity_map = material_properties_from_parameters(TRUE_PARAMETER_VECTOR)
    simulation = run_groundwater_borehole_model(
        "time_horizon_stability",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=targets,
        time_points_days=STABILITY_TIME_POINTS_DAYS,
        keep_raw=False,
    )
    pressure = np.asarray(simulation["pressure"], dtype=float)
    log_velocity = np.log10(np.clip(simulation["velocity"], 1.0e-30, None))
    records: list[dict] = []
    stable_flags: list[bool] = []
    for index in range(1, len(simulation["times"])):
        p_scale = np.maximum(np.abs(pressure[:, index]), 1.0e4)
        pressure_change = float(
            np.max(np.abs(pressure[:, index] - pressure[:, index - 1]) / p_scale)
        )
        velocity_change = float(
            np.max(np.abs(log_velocity[:, index] - log_velocity[:, index - 1]))
        )
        stable = pressure_change < relative_tolerance and velocity_change < relative_tolerance
        stable_flags.append(stable)
        records.append(
            {
                "time_days": float(simulation["times"][index] / SECONDS_PER_DAY),
                "delta_time_days": float(
                    (simulation["times"][index] - simulation["times"][index - 1])
                    / SECONDS_PER_DAY
                ),
                "max_normalized_pressure_change": pressure_change,
                "max_log10_velocity_change": velocity_change,
                "below_tolerance": bool(stable),
            }
        )
    history = pd.DataFrame(records)
    history.to_csv(csv_file, index=False, encoding="utf-8-sig")
    first_stable_time = None
    for index in range(1, len(stable_flags)):
        if stable_flags[index - 1] and stable_flags[index]:
            first_stable_time = float(history.iloc[index]["time_days"])
            break
    final_stable = bool(len(stable_flags) >= 2 and stable_flags[-1] and stable_flags[-2])
    summary = {
        "parameterization_version": PARAMETERIZATION_VERSION,
        "criterion": "two consecutive intervals with max normalized pressure and max log10 velocity changes below tolerance",
        "relative_tolerance": float(relative_tolerance),
        "first_confirmed_stable_time_days": first_stable_time,
        "stability_audit_horizon_days": float(simulation["times"][-1] / SECONDS_PER_DAY),
        "selected_final_time_days": float(first_stable_time) if first_stable_time is not None else float(simulation["times"][-1] / SECONDS_PER_DAY),
        "final_two_intervals_stable": final_stable,
        "final_pressure_change": float(history.iloc[-1]["max_normalized_pressure_change"]),
        "final_log10_velocity_change": float(history.iloc[-1]["max_log10_velocity_change"]),
        "ogs_elapsed_seconds": float(simulation["elapsed_seconds"]),
    }
    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    set_scientific_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)
    plotted_pressure = np.clip(history["max_normalized_pressure_change"], 1.0e-12, None)
    plotted_velocity = np.clip(history["max_log10_velocity_change"], 1.0e-12, None)
    ax.plot(history["time_days"], plotted_pressure, "o-", ms=3, label="Normalized pressure change")
    ax.plot(history["time_days"], plotted_velocity, "s-", ms=3, label=r"$\Delta\log_{10}|q_D|$")
    ax.axhline(relative_tolerance, color="#B22222", linestyle="--", linewidth=1.0, label="Stability tolerance")
    if first_stable_time is not None:
        ax.axvline(first_stable_time, color="#6A3D9A", linestyle=":", linewidth=1.0, label=f"Selected horizon: {first_stable_time:g} d")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="Simulation time (d)", ylabel="Maximum inter-output change", title="Time-horizon stability verification")
    ax.grid(True, which="both")
    ax.legend()
    save_figure(fig, "02a_time_horizon_stability")
    return {"summary": summary, "history": history, "simulation": simulation}


def normalized_misfit(
    pressure: np.ndarray,
    velocity: np.ndarray,
    observations: dict,
) -> float:
    pressure_scale = np.maximum(np.abs(observations["pressure"]), 1.0e4)
    pressure_residual = (np.asarray(pressure) - observations["pressure"]) / pressure_scale
    velocity_residual = np.log10(np.clip(np.asarray(velocity), 1.0e-30, None)) - np.log10(
        np.clip(observations["velocity"], 1.0e-30, None)
    )
    return float(np.mean(pressure_residual**2) + np.mean(velocity_residual**2))


def _save_trace(records: Sequence[dict], filename: str) -> Path:
    path = RESULTS_DIR / filename
    temporary = path.with_suffix(path.suffix + ".tmp")
    last_error: PermissionError | None = None
    for retry in range(8):
        try:
            pd.DataFrame(records).to_csv(temporary, index=False, encoding="utf-8-sig")
            os.replace(temporary, path)
            return path
        except PermissionError as error:
            # Antivirus/indexing services can briefly hold a newly replaced CSV
            # on Windows.  A bounded retry prevents that transient lock from
            # terminating a multi-hour optimization after a completed OGS run.
            last_error = error
            time.sleep(0.1 * (retry + 1))
    if last_error is not None:
        raise last_error
    return path


def direct_differential_evolution(
    observations: dict,
    maxiter: int = 4,
    popsize: int = 3,
) -> dict:
    """Run simulation-based DE and record the true evaluated best per generation."""
    evaluation_records: list[dict] = []
    best_by_iteration: list[dict] = []
    cache: dict[tuple[float, ...], float] = {}
    record_lock = threading.Lock()
    evaluation_counter = itertools.count(1)
    worker_count = max(1, int(os.environ.get("PARA_OPTI_DE_WORKERS", "4")))

    def objective(parameters: np.ndarray) -> float:
        key = tuple(np.round(parameters, 10))
        with record_lock:
            if key in cache:
                return cache[key]
            evaluation_index = next(evaluation_counter)
        try:
            permeability_map, porosity_map = material_properties_from_parameters(parameters)
            simulation = run_groundwater_borehole_model(
                f"direct_eval_{evaluation_index:04d}",
                permeabilities=permeability_map,
                porosities=porosity_map,
                targets=observations["targets"],
                keep_raw=False,
            )
            value = normalized_misfit(
                simulation["pressure"], simulation["velocity"], observations
            )
            elapsed = simulation["elapsed_seconds"]
            status = "ok"
        except Exception as error:  # Differential evolution must remain robust to failed OGS runs.
            value = 1.0e12
            elapsed = np.nan
            status = f"failed: {type(error).__name__}: {error}"
        record = {
            "evaluation": evaluation_index,
            "objective": value,
            "elapsed_seconds": elapsed,
            "status": status,
        }
        record.update(parameter_record(parameters))
        with record_lock:
            evaluation_records.append(record)
            cache[key] = value
            _save_trace(
                sorted(evaluation_records, key=lambda item: item["evaluation"]),
                "direct_de_evaluations.csv",
            )
        return value

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        successful = [record for record in evaluation_records if record["status"] == "ok"]
        best = min(successful, key=lambda record: record["objective"])
        best_by_iteration.append(
            {
                "iteration": len(best_by_iteration) + 1,
                "true_best_objective": best["objective"],
                "evaluations_so_far": len(evaluation_records),
                "scipy_population_convergence": convergence,
            }
        )
        _save_trace(best_by_iteration, "direct_de_true_best_by_iteration.csv")
        return False

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        optimization_result = differential_evolution(
            objective,
            PARAMETER_BOUNDS,
            strategy="best1bin",
            maxiter=maxiter,
            popsize=popsize,
            tol=1.0e-5,
            mutation=(0.5, 1.0),
            recombination=0.7,
            seed=SEED,
            callback=callback,
            polish=False,
            updating="deferred",
            workers=executor.map,
            disp=True,
        )
    best_parameters = np.asarray(optimization_result.x, dtype=float)
    permeability_map, porosity_map = material_properties_from_parameters(best_parameters)
    verification = run_groundwater_borehole_model(
        "direct_best_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=True,
    )
    summary = {
        "success": bool(optimization_result.success),
        "message": str(optimization_result.message),
        "objective": float(optimization_result.fun),
        "best_parameters": best_parameters.tolist(),
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)].tolist(),
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :].tolist(),
        "best_permeabilities": permeability_map,
        "nfev": int(optimization_result.nfev),
        "nit": int(optimization_result.nit),
        "parallel_workers": worker_count,
    }
    (RESULTS_DIR / "direct_de_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "result": optimization_result,
        "best_parameters": best_parameters,
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)],
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :],
        "verification": verification,
        "evaluation_records": evaluation_records,
        "best_by_iteration": best_by_iteration,
        "summary": summary,
    }


def resume_direct_differential_evolution(
    observations: dict,
    total_maxiter: int = 192,
    popsize: int = 2,
) -> dict:
    """Resume an interrupted direct DE run from its durable true-OGS trace.

    SciPy does not expose a portable serialized DE population state.  The restart
    therefore uses the best unique, already evaluated parameter vectors as an
    explicit warm-start population, preserves every previous OGS evaluation, and
    records the restart boundary in the final summary.  The convergence curve is
    still the cumulative best value from *actual* OGS evaluations only.
    """
    evaluations_path = RESULTS_DIR / "direct_de_evaluations.csv"
    history_path = RESULTS_DIR / "direct_de_true_best_by_iteration.csv"
    if not evaluations_path.exists() or not history_path.exists():
        raise FileNotFoundError(
            "A durable direct-DE evaluation trace and iteration history are required for resume."
        )

    evaluation_records = pd.read_csv(evaluations_path).to_dict(orient="records")
    best_by_iteration = pd.read_csv(history_path).to_dict(orient="records")
    completed_iterations = int(max(record["iteration"] for record in best_by_iteration))
    if completed_iterations >= total_maxiter:
        raise ValueError(
            f"The trace already contains {completed_iterations} iterations, "
            f"which is not smaller than total_maxiter={total_maxiter}."
        )
    remaining_iterations = total_maxiter - completed_iterations
    prior_evaluation_count = len(evaluation_records)
    population_size = max(5, popsize * len(PARAMETER_BOUNDS))
    resume_events_path = RESULTS_DIR / "direct_de_resume_events.json"
    if resume_events_path.exists():
        resume_events = json.loads(resume_events_path.read_text(encoding="utf-8"))
    else:
        resume_events = []
    current_resume_event = {
        "completed_iterations_before_resume": completed_iterations,
        "persisted_evaluations_before_resume": prior_evaluation_count,
        "warm_start_population_size": population_size,
        "requested_remaining_iterations": remaining_iterations,
        "seed": SEED + completed_iterations,
    }
    resume_events.append(current_resume_event)
    resume_events_path.write_text(
        json.dumps(resume_events, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    successful_frame = pd.DataFrame(
        [record for record in evaluation_records if record.get("status") == "ok"]
    )
    if successful_frame.empty:
        raise RuntimeError("The persisted direct-DE trace contains no successful OGS evaluations.")
    elite_frame = (
        successful_frame.sort_values("objective")
        .drop_duplicates(subset=PARAMETER_NAMES)
        .head(population_size)
    )
    if len(elite_frame) < population_size:
        raise RuntimeError(
            f"Only {len(elite_frame)} unique successful vectors are available; "
            f"{population_size} are required for the warm-start population."
        )
    warm_start_population = elite_frame[PARAMETER_NAMES].to_numpy(dtype=float)
    lower_bounds = np.asarray([bound[0] for bound in PARAMETER_BOUNDS], dtype=float)
    upper_bounds = np.asarray([bound[1] for bound in PARAMETER_BOUNDS], dtype=float)
    warm_start_population = np.clip(warm_start_population, lower_bounds, upper_bounds)

    cache: dict[tuple[float, ...], float] = {}
    for record in evaluation_records:
        parameters = np.asarray([record[name] for name in PARAMETER_NAMES], dtype=float)
        cache[tuple(np.round(parameters, 10))] = float(record["objective"])
    record_lock = threading.Lock()
    next_evaluation = int(max(record["evaluation"] for record in evaluation_records)) + 1
    evaluation_counter = itertools.count(next_evaluation)
    worker_count = max(1, int(os.environ.get("PARA_OPTI_DE_WORKERS", "4")))
    resumed_callback_count = 0

    def objective(parameters: np.ndarray) -> float:
        key = tuple(np.round(parameters, 10))
        with record_lock:
            if key in cache:
                return cache[key]
            evaluation_index = next(evaluation_counter)
        try:
            permeability_map, porosity_map = material_properties_from_parameters(parameters)
            simulation = run_groundwater_borehole_model(
                f"direct_eval_{evaluation_index:04d}",
                permeabilities=permeability_map,
                porosities=porosity_map,
                targets=observations["targets"],
                keep_raw=False,
            )
            value = normalized_misfit(
                simulation["pressure"], simulation["velocity"], observations
            )
            elapsed = simulation["elapsed_seconds"]
            status = "ok"
        except Exception as error:  # Keep the population viable if one OGS run fails.
            value = 1.0e12
            elapsed = np.nan
            status = f"failed: {type(error).__name__}: {error}"
        record = {
            "evaluation": evaluation_index,
            "objective": value,
            "elapsed_seconds": elapsed,
            "status": status,
        }
        record.update(parameter_record(parameters))
        with record_lock:
            evaluation_records.append(record)
            cache[key] = value
            _save_trace(
                sorted(evaluation_records, key=lambda item: item["evaluation"]),
                "direct_de_evaluations.csv",
            )
        return value

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        nonlocal resumed_callback_count
        resumed_callback_count += 1
        successful = [record for record in evaluation_records if record.get("status") == "ok"]
        best = min(successful, key=lambda record: float(record["objective"]))
        best_by_iteration.append(
            {
                "iteration": completed_iterations + resumed_callback_count,
                "true_best_objective": float(best["objective"]),
                "evaluations_so_far": len(evaluation_records),
                "scipy_population_convergence": convergence,
            }
        )
        _save_trace(best_by_iteration, "direct_de_true_best_by_iteration.csv")
        return False

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        optimization_result = differential_evolution(
            objective,
            PARAMETER_BOUNDS,
            strategy="best1bin",
            maxiter=remaining_iterations,
            popsize=popsize,
            init=warm_start_population,
            tol=1.0e-5,
            mutation=(0.5, 1.0),
            recombination=0.7,
            seed=SEED + completed_iterations,
            callback=callback,
            polish=False,
            updating="deferred",
            workers=executor.map,
            disp=True,
        )

    successful = [record for record in evaluation_records if record.get("status") == "ok"]
    best_record = min(successful, key=lambda record: float(record["objective"]))
    best_parameters = np.asarray(
        [best_record[name] for name in PARAMETER_NAMES], dtype=float
    )
    permeability_map, porosity_map = material_properties_from_parameters(best_parameters)
    verification = run_groundwater_borehole_model(
        "direct_best_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=True,
    )
    achieved_iterations = completed_iterations + int(optimization_result.nit)
    summary = {
        "success": bool(optimization_result.success),
        "message": str(optimization_result.message),
        "objective": float(best_record["objective"]),
        "best_parameters": best_parameters.tolist(),
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)].tolist(),
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :].tolist(),
        "best_permeabilities": permeability_map,
        "nfev": len(evaluation_records),
        "nit": achieved_iterations,
        "requested_maxiter": int(total_maxiter),
        "parallel_workers": worker_count,
        "resume": {
            "method": "elite warm start from durable true-OGS evaluations",
            "completed_iterations_before_resume": completed_iterations,
            "persisted_evaluations_before_resume": prior_evaluation_count,
            "warm_start_population_size": population_size,
            "requested_remaining_iterations": remaining_iterations,
            "completed_iterations_after_resume": achieved_iterations,
            "scipy_function_calls_in_resume": int(optimization_result.nfev),
            "actual_new_ogs_evaluations": len(evaluation_records) - prior_evaluation_count,
            "seed": SEED + completed_iterations,
        },
        "resume_events": resume_events,
    }
    (RESULTS_DIR / "direct_de_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "result": optimization_result,
        "best_parameters": best_parameters,
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)],
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :],
        "verification": verification,
        "evaluation_records": sorted(
            evaluation_records, key=lambda item: item["evaluation"]
        ),
        "best_by_iteration": best_by_iteration,
        "summary": summary,
    }


def plot_inversion_summary(
    observations: dict,
    verification: dict,
    estimated_parameters: np.ndarray,
    best_history: Sequence[dict],
    stem: str,
    method_label: str,
) -> tuple[Path, Path]:
    set_scientific_style()
    estimated_parameters = np.asarray(estimated_parameters, dtype=float)
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8), constrained_layout=True)
    target_colors = [MATERIAL_COLORS.get(name, "#777777") for name in observations["material_names"]]
    for index, color in enumerate(target_colors):
        axes[0, 0].plot(observations["times"] / SECONDS_PER_DAY, observations["pressure"][index] / 1.0e6, "o", ms=2.3, color=color, alpha=0.75)
        axes[0, 0].plot(verification["times"] / SECONDS_PER_DAY, verification["pressure"][index] / 1.0e6, "-", color=color)
        axes[0, 1].plot(observations["times"] / SECONDS_PER_DAY, observations["velocity"][index], "o", ms=2.3, color=color, alpha=0.75)
        axes[0, 1].plot(verification["times"] / SECONDS_PER_DAY, verification["velocity"][index], "-", color=color)
    axes[0, 0].set(xlabel="Time (d)", ylabel="Pressure (MPa)", title="(a) Pressure: observations (points) vs model (lines)")
    axes[0, 0].set_xscale("symlog", linthresh=0.01)
    axes[0, 0].grid(True)
    axes[0, 1].set(xlabel="Time (d)", ylabel=r"Darcy velocity (m s$^{-1}$)", title="(b) Velocity response")
    axes[0, 1].set_xscale("symlog", linthresh=0.01)
    axes[0, 1].set_yscale("log")
    axes[0, 1].grid(True, which="both")

    x = np.arange(len(OPTIMIZED_MATERIALS))
    width = 0.36
    axes[1, 0].bar(x - width / 2, 10.0 ** observations["true_log_parameters"], width, label="True", color="#4C78A8")
    axes[1, 0].bar(x + width / 2, 10.0 ** estimated_parameters[: len(x)], width, label=method_label, color="#F58518")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xticks(x, [f"K{i + 1}" for i in range(len(x))])
    axes[1, 0].set_ylabel(r"Intrinsic permeability (m$^2$)")
    axes[1, 0].set_title("(d) Permeability recovery")
    axes[1, 0].legend()
    axes[1, 0].grid(True, axis="y", which="both")

    iterations = [record["iteration"] for record in best_history]
    true_best = [record["true_best_objective"] for record in best_history]
    axes[1, 1].bar(x - width / 2, observations["true_porosities"], width, label="True", color="#4C78A8")
    axes[1, 1].bar(x + width / 2, estimated_parameters[len(x) :], width, label=method_label, color="#59A14F")
    axes[1, 1].set_xticks(x, [rf"$\phi_{i + 1}$" for i in range(len(x))])
    axes[1, 1].set_ylim(0.0, max(POROSITY_PARAMETER_BOUNDS, key=lambda b: b[1])[1] * 1.08)
    axes[1, 1].set_ylabel("Porosity (-)")
    axes[1, 1].set_title("(e) Porosity recovery")
    axes[1, 1].legend()
    axes[1, 1].grid(True, axis="y")

    axes[1, 2].plot(iterations, true_best, color="#B22222", linewidth=1.2)
    axes[1, 2].scatter(iterations, true_best, s=8, color="#B22222")
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_xlabel("DE generation")
    axes[1, 2].set_ylabel("Best objective evaluated so far")
    axes[1, 2].set_title("(f) True best-value convergence")
    axes[1, 2].grid(True, which="both")

    pressure_scale = np.maximum(np.abs(observations["pressure"]), 1.0e4)
    axes[0, 2].scatter(
        (observations["pressure"] / pressure_scale).ravel(),
        (verification["pressure"] / pressure_scale).ravel(),
        s=8,
        alpha=0.65,
        color="#4C78A8",
    )
    parity = axes[0, 2].get_xlim()
    axes[0, 2].plot(parity, parity, "--", color="black", linewidth=0.8)
    axes[0, 2].set(xlabel="Observed normalized pressure", ylabel="Model", title="(c) Pressure parity")
    axes[0, 2].grid(True)
    fig.suptitle(f"{method_label} groundwater parameter inversion", fontsize=11)
    return save_figure(fig, stem)


def generate_sobol_simulation_dataset(
    observations: dict,
    exponent: int = 5,
    force: bool = False,
) -> dict:
    """Generate 2**exponent scrambled-Sobol designs and persist every OGS run.

    Scrambled Sobol sampling is used because the parameter space is bounded,
    moderately dimensional, and intended for global response-surface learning.
    The base-2 sample size preserves the sequence's balance properties.
    """
    ensure_directories()
    sample_count = 2**exponent
    sampler = qmc.Sobol(d=len(PARAMETER_BOUNDS), scramble=True, seed=SEED)
    unit_design = sampler.random_base2(m=exponent)
    lower = np.array([bound[0] for bound in PARAMETER_BOUNDS], dtype=float)
    upper = np.array([bound[1] for bound in PARAMETER_BOUNDS], dtype=float)
    parameter_design = qmc.scale(unit_design, lower, upper)

    manifest_records: list[dict] = []
    response_features: list[np.ndarray] = []
    valid_parameters: list[np.ndarray] = []
    for sample_index, parameters in enumerate(parameter_design):
        sample_file = DATASET_DIR / f"sample_{sample_index:04d}.npz"
        if sample_file.exists() and not force:
            saved = np.load(sample_file, allow_pickle=True)
            saved_parameters = saved["parameters"] if "parameters" in saved else saved["log_parameters"]
            if saved_parameters.shape == parameters.shape and np.allclose(saved_parameters, parameters):
                pressure = saved["pressure"]
                velocity = saved["velocity"]
                elapsed = float(saved["elapsed_seconds"])
                status = "reused"
            else:
                sample_file.unlink()
                pressure = velocity = None
                elapsed = np.nan
                status = "parameter_mismatch"
        else:
            pressure = velocity = None
            elapsed = np.nan
            status = "pending"

        if pressure is None or velocity is None:
            try:
                permeability_map, porosity_map = material_properties_from_parameters(parameters)
                simulation = run_groundwater_borehole_model(
                    f"sobol_{sample_index:04d}",
                    permeabilities=permeability_map,
                    porosities=porosity_map,
                    targets=observations["targets"],
                    keep_raw=False,
                )
                pressure = simulation["pressure"]
                velocity = simulation["velocity"]
                elapsed = float(simulation["elapsed_seconds"])
                np.savez_compressed(
                    sample_file,
                    sample_index=sample_index,
                    parameters=parameters,
                    log_parameters=parameters[: len(OPTIMIZED_MATERIALS)],
                    porosities=parameters[len(OPTIMIZED_MATERIALS) :],
                    permeabilities=np.array(
                        [10.0**value for value in parameters[: len(OPTIMIZED_MATERIALS)]], dtype=float
                    ),
                    times=simulation["times"],
                    targets=simulation["targets"],
                    pressure=pressure,
                    velocity=velocity,
                    elapsed_seconds=elapsed,
                )
                status = "simulated"
            except Exception as error:
                manifest_records.append(
                    {
                        "sample": sample_index,
                        "status": f"failed: {type(error).__name__}: {error}",
                        "elapsed_seconds": np.nan,
                        **{
                            name: float(value)
                            for name, value in zip(PARAMETER_NAMES, parameters)
                        },
                    }
                )
                _save_trace(manifest_records, "sobol_simulation_manifest.csv")
                continue

        sample_result = {"pressure": pressure, "velocity": velocity}
        response_features.append(result_feature_vector(sample_result))
        valid_parameters.append(np.asarray(parameters, dtype=float))
        manifest_records.append(
            {
                "sample": sample_index,
                "status": status,
                "elapsed_seconds": elapsed,
                **{
                    name: float(value)
                    for name, value in zip(PARAMETER_NAMES, parameters)
                },
                "sample_file": str(sample_file.relative_to(BASE_DIR)),
            }
        )
        _save_trace(manifest_records, "sobol_simulation_manifest.csv")

    parameters = np.asarray(valid_parameters, dtype=float)
    responses = np.asarray(response_features, dtype=float)
    if len(parameters) < max(16, sample_count // 2):
        raise RuntimeError(f"有效 Sobol 模拟仅 {len(parameters)}/{sample_count}，不足以训练")
    aggregate_file = RESULTS_DIR / "sobol_simulation_dataset.npz"
    np.savez_compressed(
        aggregate_file,
        parameters=parameters,
        log_parameters=parameters[:, : len(OPTIMIZED_MATERIALS)],
        porosities=parameters[:, len(OPTIMIZED_MATERIALS) :],
        response_features=responses,
        parameter_names=np.array(PARAMETER_NAMES, dtype=str),
        pressure_shape=np.array(observations["pressure"].shape, dtype=int),
        times=observations["times"],
        targets=observations["targets"],
        sampling_method="scrambled Sobol sequence",
        random_seed=SEED,
    )
    return {
        "parameters": parameters,
        "log_parameters": parameters[:, : len(OPTIMIZED_MATERIALS)],
        "porosities": parameters[:, len(OPTIMIZED_MATERIALS) :],
        "response_features": responses,
        "manifest": pd.DataFrame(manifest_records),
        "aggregate_file": aggregate_file,
    }


def load_saved_simulation_dataset() -> dict:
    dataset_file = RESULTS_DIR / "sobol_simulation_dataset.npz"
    if not dataset_file.exists():
        raise FileNotFoundError("未找到已保存的 Sobol 模拟数据集")
    loaded = np.load(dataset_file, allow_pickle=True)
    return {
        "parameters": loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"],
        "log_parameters": (loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"])[
            :, : len(OPTIMIZED_MATERIALS)
        ],
        "porosities": (loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"])[
            :, len(OPTIMIZED_MATERIALS) :
        ],
        "response_features": loaded["response_features"],
        "parameter_names": loaded["parameter_names"].astype(str).tolist(),
        "pressure_shape": tuple(loaded["pressure_shape"].astype(int)),
        "times": loaded["times"],
        "targets": loaded["targets"],
        "aggregate_file": dataset_file,
    }


def _train_validation_indices(sample_count: int, validation_fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(sample_count)
    validation_count = max(4, int(round(sample_count * validation_fraction)))
    return shuffled[validation_count:], shuffled[:validation_count]


def _torch_training_loop(
    model,
    train_x,
    train_y,
    validation_x,
    validation_y,
    max_epochs: int,
    patience: int,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-5,
) -> tuple[list[dict], int]:
    import copy
    import torch
    import torch.nn as nn

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(20, patience // 4), min_lr=1.0e-5
    )
    criterion = nn.MSELoss()
    history: list[dict] = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        prediction = model(train_x)
        train_loss = criterion(prediction, train_y)
        train_loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(validation_x), validation_y)
        value = float(validation_loss.item())
        scheduler.step(value)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss.item()),
                "validation_loss": value,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if value < best_loss - 1.0e-8:
            best_loss = value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return history, best_epoch


def train_inverse_deep_learning(
    observations: dict,
    max_epochs: int = 1600,
    patience: int = 180,
) -> dict:
    """Train a deep inverse model from persisted Sobol-OGS responses."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dataset = load_saved_simulation_dataset()
    full_features = dataset["response_features"]
    pressure_size = int(np.prod(dataset["pressure_shape"]))
    target_count, time_count = dataset["pressure_shape"]
    pressure = full_features[:, :pressure_size].reshape(
        len(full_features), target_count, time_count
    )[:, :, 1:]
    log_velocity = full_features[:, pressure_size:].reshape(
        len(full_features), target_count, time_count
    )[:, :, 1:]
    # Pressure transients identify capacity/porosity, while velocity is most
    # informative for permeability.  Feature-wise standardization prevents the
    # pressure units from overwhelming log-velocity.
    features = np.concatenate(
        [pressure.reshape(len(full_features), -1), log_velocity.reshape(len(full_features), -1)],
        axis=1,
    )
    labels = dataset["parameters"]
    train_indices, validation_indices = _train_validation_indices(len(features))
    feature_scaler = StandardScaler().fit(features[train_indices])
    label_scaler = StandardScaler().fit(labels[train_indices])
    feature_scaled = feature_scaler.transform(features)
    label_scaled = label_scaler.transform(labels)

    class InverseNet(nn.Module):
        def __init__(self, input_dimension: int, output_dimension: int):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dimension, 96),
                nn.GELU(),
                nn.LayerNorm(96),
                nn.Dropout(0.05),
                nn.Linear(96, 64),
                nn.GELU(),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Linear(32, output_dimension),
            )

        def forward(self, values):
            return self.network(values)

    model = InverseNet(features.shape[1], labels.shape[1])
    tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
    history, best_epoch = _torch_training_loop(
        model,
        tensor(feature_scaled[train_indices]),
        tensor(label_scaled[train_indices]),
        tensor(feature_scaled[validation_indices]),
        tensor(label_scaled[validation_indices]),
        max_epochs=max_epochs,
        patience=patience,
        weight_decay=5.0e-4,
    )
    model.eval()
    with torch.no_grad():
        predicted_scaled = model(tensor(feature_scaled)).cpu().numpy()
    predicted_parameters = label_scaler.inverse_transform(predicted_scaled)

    observation_feature = np.concatenate(
        [
            observations["pressure"][:, 1:].reshape(1, -1),
            np.log10(np.clip(observations["velocity"][:, 1:], 1.0e-30, None)).reshape(1, -1),
        ],
        axis=1,
    )
    with torch.no_grad():
        inverse_scaled = model(tensor(feature_scaler.transform(observation_feature))).cpu().numpy()
    estimated_parameters = label_scaler.inverse_transform(inverse_scaled)[0]
    estimated_parameters = np.clip(
        estimated_parameters,
        [bound[0] for bound in PARAMETER_BOUNDS],
        [bound[1] for bound in PARAMETER_BOUNDS],
    )
    permeability_map, porosity_map = material_properties_from_parameters(estimated_parameters)
    verification = run_groundwater_borehole_model(
        "deep_inverse_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=True,
    )

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(RESULTS_DIR / "deep_inverse_training_history.csv", index=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_mean": feature_scaler.mean_,
            "feature_scale": feature_scaler.scale_,
            "label_mean": label_scaler.mean_,
            "label_scale": label_scaler.scale_,
            "architecture": [features.shape[1], 96, 64, 32, labels.shape[1]],
            "input_features": "pressure and log10 Darcy velocity at all seven lithology points for t > 0",
            "parameter_names": PARAMETER_NAMES,
            "seed": SEED,
        },
        RESULTS_DIR / "deep_inverse_model.pt",
    )
    validation_rmse = np.sqrt(
        np.mean((predicted_parameters[validation_indices] - labels[validation_indices]) ** 2, axis=0)
    )
    summary = {
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation_rmse_by_parameter": validation_rmse.tolist(),
        "validation_logk_rmse": float(np.sqrt(np.mean(validation_rmse[: len(OPTIMIZED_MATERIALS)] ** 2))),
        "validation_porosity_rmse": float(np.sqrt(np.mean(validation_rmse[len(OPTIMIZED_MATERIALS) :] ** 2))),
        "estimated_parameters": estimated_parameters.tolist(),
        "estimated_log_parameters": estimated_parameters[: len(OPTIMIZED_MATERIALS)].tolist(),
        "estimated_porosities": estimated_parameters[len(OPTIMIZED_MATERIALS) :].tolist(),
        "true_parameters": observations["true_parameters"].tolist(),
        "verification_objective": normalized_misfit(
            verification["pressure"], verification["velocity"], observations
        ),
    }
    (RESULTS_DIR / "deep_inverse_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "predicted_parameters": predicted_parameters,
        "true_parameters": labels,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "estimated_parameters": estimated_parameters,
        "estimated_log_parameters": estimated_parameters[: len(OPTIMIZED_MATERIALS)],
        "estimated_porosities": estimated_parameters[len(OPTIMIZED_MATERIALS) :],
        "verification": verification,
        "summary": summary,
    }


def plot_deep_learning_results(deep_result: dict, observations: dict) -> tuple[Path, Path]:
    set_scientific_style()
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.8), constrained_layout=True)
    history = pd.DataFrame(deep_result["history"])
    axes[0, 0].plot(history["epoch"], history["train_loss"], label="Training", color="#4C78A8")
    axes[0, 0].plot(history["epoch"], history["validation_loss"], label="Validation", color="#F58518")
    axes[0, 0].axvline(deep_result["best_epoch"], linestyle="--", color="#555555", linewidth=0.8)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set(xlabel="Epoch", ylabel="Standardized MSE", title="(a) Inverse-network learning curve")
    axes[0, 0].legend()
    axes[0, 0].grid(True, which="both")

    palette = list(mpl.colormaps["tab10"].colors[: len(OPTIMIZED_MATERIALS)])
    validation_indices = deep_result["validation_indices"]
    for parameter_index, name in enumerate(OPTIMIZED_MATERIALS):
        axes[0, 1].scatter(
            deep_result["true_parameters"][validation_indices, parameter_index],
            deep_result["predicted_parameters"][validation_indices, parameter_index],
            s=22,
            color=palette[parameter_index],
            label=f"K{parameter_index + 1}",
            alpha=0.8,
        )
    limits = [min(bound[0] for bound in LOGK_PARAMETER_BOUNDS), max(bound[1] for bound in LOGK_PARAMETER_BOUNDS)]
    axes[0, 1].plot(limits, limits, "--", color="black", linewidth=0.8)
    axes[0, 1].set(xlabel=r"True log$_{10}K$", ylabel=r"Predicted log$_{10}K$", title="(b) Held-out permeability")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    offset = len(OPTIMIZED_MATERIALS)
    for parameter_index, name in enumerate(OPTIMIZED_MATERIALS):
        axes[0, 2].scatter(
            deep_result["true_parameters"][validation_indices, offset + parameter_index],
            deep_result["predicted_parameters"][validation_indices, offset + parameter_index],
            s=22,
            color=palette[parameter_index],
            label=rf"$\phi_{parameter_index + 1}$",
            alpha=0.8,
        )
    phi_limits = [min(bound[0] for bound in POROSITY_PARAMETER_BOUNDS), max(bound[1] for bound in POROSITY_PARAMETER_BOUNDS)]
    axes[0, 2].plot(phi_limits, phi_limits, "--", color="black", linewidth=0.8)
    axes[0, 2].set(xlabel="True porosity", ylabel="Predicted porosity", title="(c) Held-out porosity")
    axes[0, 2].grid(True)

    x = np.arange(len(OPTIMIZED_MATERIALS))
    width = 0.36
    axes[1, 0].bar(x - width / 2, 10.0 ** observations["true_log_parameters"], width, color="#4C78A8", label="True")
    axes[1, 0].bar(x + width / 2, 10.0 ** deep_result["estimated_parameters"][:offset], width, color="#E45756", label="Deep inverse")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xticks(x, [f"K{i + 1}" for i in range(len(x))])
    axes[1, 0].set_ylabel(r"Intrinsic permeability (m$^2$)")
    axes[1, 0].set_title("(d) Permeability inversion")
    axes[1, 0].legend()
    axes[1, 0].grid(True, axis="y", which="both")

    axes[1, 1].bar(x - width / 2, observations["true_porosities"], width, color="#4C78A8", label="True")
    axes[1, 1].bar(x + width / 2, deep_result["estimated_parameters"][offset:], width, color="#59A14F", label="Deep inverse")
    axes[1, 1].set_xticks(x, [rf"$\phi_{i + 1}$" for i in range(len(x))])
    axes[1, 1].set(ylabel="Porosity (-)", title="(e) Porosity inversion")
    axes[1, 1].legend()
    axes[1, 1].grid(True, axis="y")

    pressure_scale = np.maximum(np.abs(observations["pressure"]), 1.0e4)
    observed_scaled = observations["pressure"].ravel() / pressure_scale.ravel()
    verified_scaled = deep_result["verification"]["pressure"].ravel() / pressure_scale.ravel()
    axes[1, 2].scatter(observed_scaled, verified_scaled, s=14, color="#4C78A8", alpha=0.7)
    data_limits = [min(observed_scaled.min(), verified_scaled.min()), max(observed_scaled.max(), verified_scaled.max())]
    axes[1, 2].plot(data_limits, data_limits, "--", color="black", linewidth=0.8)
    axes[1, 2].set(xlabel="Observed normalized pressure", ylabel="OGS verification", title="(f) Forward verification")
    axes[1, 2].grid(True)
    fig.suptitle("Deep-learning inversion trained on saved Sobol-OGS simulations", fontsize=11)
    return save_figure(fig, "04_deep_learning_inversion")


def train_forward_surrogate(
    max_epochs: int = 2200,
    patience: int = 220,
) -> dict:
    """Train a forward neural surrogate using only the previously saved dataset."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(SEED + 1)
    dataset = load_saved_simulation_dataset()
    inputs = dataset["parameters"]
    outputs = dataset["response_features"]
    train_indices, validation_indices = _train_validation_indices(len(inputs))
    input_scaler = StandardScaler().fit(inputs[train_indices])
    output_scaler = StandardScaler().fit(outputs[train_indices])
    input_scaled = input_scaler.transform(inputs)
    output_scaled = output_scaler.transform(outputs)

    class ForwardSurrogate(nn.Module):
        def __init__(self, input_dimension: int, output_dimension: int):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dimension, 128),
                nn.GELU(),
                nn.Linear(128, 192),
                nn.GELU(),
                nn.Linear(192, 128),
                nn.GELU(),
                nn.Linear(128, output_dimension),
            )

        def forward(self, values):
            return self.network(values)

    model = ForwardSurrogate(inputs.shape[1], outputs.shape[1])
    tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
    history, best_epoch = _torch_training_loop(
        model,
        tensor(input_scaled[train_indices]),
        tensor(output_scaled[train_indices]),
        tensor(input_scaled[validation_indices]),
        tensor(output_scaled[validation_indices]),
        max_epochs=max_epochs,
        patience=patience,
    )
    model.eval()
    with torch.no_grad():
        predicted_scaled = model(tensor(input_scaled)).cpu().numpy()
    predicted_outputs = output_scaler.inverse_transform(predicted_scaled)
    pd.DataFrame(history).to_csv(RESULTS_DIR / "surrogate_training_history.csv", index=False)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_mean": input_scaler.mean_,
            "input_scale": input_scaler.scale_,
            "output_mean": output_scaler.mean_,
            "output_scale": output_scaler.scale_,
            "architecture": [inputs.shape[1], 128, 192, 128, outputs.shape[1]],
            "parameter_names": PARAMETER_NAMES,
            "seed": SEED + 1,
        },
        RESULTS_DIR / "forward_surrogate_model.pt",
    )
    validation_standardized_rmse = float(
        np.sqrt(
            np.mean(
                (
                    predicted_scaled[validation_indices]
                    - output_scaled[validation_indices]
                )
                ** 2
            )
        )
    )
    pressure_size = int(np.prod(dataset["pressure_shape"]))
    validation_pressure_standardized_rmse = float(
        np.sqrt(
            np.mean(
                (
                    predicted_scaled[validation_indices, :pressure_size]
                    - output_scaled[validation_indices, :pressure_size]
                )
                ** 2
            )
        )
    )
    validation_log_velocity_rmse = float(
        np.sqrt(
            np.mean(
                (
                    predicted_outputs[validation_indices, pressure_size:]
                    - outputs[validation_indices, pressure_size:]
                )
                ** 2
            )
        )
    )
    return {
        "model": model,
        "input_scaler": input_scaler,
        "output_scaler": output_scaler,
        "history": history,
        "best_epoch": best_epoch,
        "true_outputs": outputs,
        "predicted_outputs": predicted_outputs,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "validation_rmse": validation_standardized_rmse,
        "validation_standardized_rmse": validation_standardized_rmse,
        "validation_pressure_standardized_rmse": validation_pressure_standardized_rmse,
        "validation_log_velocity_rmse": validation_log_velocity_rmse,
        "pressure_shape": dataset["pressure_shape"],
    }


def optimize_surrogate(
    surrogate: dict,
    observations: dict,
    maxiter: int = 60,
    popsize: int = 10,
) -> dict:
    """Optimize the saved-data surrogate and log the actual best per DE generation."""
    import torch

    evaluation_records: list[dict] = []
    best_by_iteration: list[dict] = []
    model = surrogate["model"]
    model.eval()
    pressure_size = int(np.prod(observations["pressure"].shape))

    def predict_features(parameters: np.ndarray) -> np.ndarray:
        scaled = surrogate["input_scaler"].transform(np.asarray(parameters)[None, :])
        with torch.no_grad():
            predicted_scaled = model(torch.as_tensor(scaled, dtype=torch.float32)).cpu().numpy()
        return surrogate["output_scaler"].inverse_transform(predicted_scaled)[0]

    def objective(parameters: np.ndarray) -> float:
        predicted = predict_features(parameters)
        pressure = predicted[:pressure_size].reshape(observations["pressure"].shape)
        log_velocity = predicted[pressure_size:].reshape(observations["velocity"].shape)
        velocity = 10.0**log_velocity
        value = normalized_misfit(pressure, velocity, observations)
        record = {"evaluation": len(evaluation_records) + 1, "objective": value}
        record.update(parameter_record(parameters))
        evaluation_records.append(record)
        return value

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        best = min(evaluation_records, key=lambda record: record["objective"])
        best_by_iteration.append(
            {
                "iteration": len(best_by_iteration) + 1,
                "true_best_objective": best["objective"],
                "evaluations_so_far": len(evaluation_records),
                "scipy_population_convergence": convergence,
            }
        )
        _save_trace(best_by_iteration, "surrogate_de_true_best_by_iteration.csv")
        return False

    result = differential_evolution(
        objective,
        PARAMETER_BOUNDS,
        strategy="best1bin",
        maxiter=maxiter,
        popsize=popsize,
        tol=1.0e-7,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=SEED + 2,
        callback=callback,
        polish=False,
        workers=1,
        updating="immediate",
        disp=True,
    )
    _save_trace(evaluation_records, "surrogate_de_evaluations.csv")
    best_parameters = np.asarray(result.x, dtype=float)
    permeability_map, porosity_map = material_properties_from_parameters(best_parameters)
    verification = run_groundwater_borehole_model(
        "surrogate_best_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=True,
    )
    summary = {
        "objective_surrogate": float(result.fun),
        "objective_ogs_verification": normalized_misfit(
            verification["pressure"], verification["velocity"], observations
        ),
        "best_parameters": best_parameters.tolist(),
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)].tolist(),
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :].tolist(),
        "best_permeabilities": permeability_map,
        "nfev": int(result.nfev),
        "nit": int(result.nit),
        "surrogate_validation_rmse": surrogate["validation_rmse"],
        "surrogate_validation_standardized_rmse": surrogate[
            "validation_standardized_rmse"
        ],
        "surrogate_validation_pressure_standardized_rmse": surrogate[
            "validation_pressure_standardized_rmse"
        ],
        "surrogate_validation_log_velocity_rmse": surrogate[
            "validation_log_velocity_rmse"
        ],
    }
    (RESULTS_DIR / "surrogate_de_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "result": result,
        "best_parameters": best_parameters,
        "best_log_parameters": best_parameters[: len(OPTIMIZED_MATERIALS)],
        "best_porosities": best_parameters[len(OPTIMIZED_MATERIALS) :],
        "verification": verification,
        "evaluation_records": evaluation_records,
        "best_by_iteration": best_by_iteration,
        "summary": summary,
    }


def plot_surrogate_training(surrogate: dict) -> tuple[Path, Path]:
    set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    history = pd.DataFrame(surrogate["history"])
    axes[0].plot(history["epoch"], history["train_loss"], label="Training", color="#4C78A8")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation", color="#F58518")
    axes[0].axvline(surrogate["best_epoch"], linestyle="--", color="#555555", linewidth=0.8)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="Epoch", ylabel="Standardized MSE", title="(a) Forward-surrogate learning curve")
    axes[0].legend()
    axes[0].grid(True, which="both")

    validation = surrogate["validation_indices"]
    # Reuse the feature-wise training scaler for a meaningful mixed-response
    # parity plot; a single global scale would collapse most variables.
    true_standard = surrogate["output_scaler"].transform(
        surrogate["true_outputs"][validation]
    ).ravel()
    predicted_standard = surrogate["output_scaler"].transform(
        surrogate["predicted_outputs"][validation]
    ).ravel()
    axes[1].hexbin(true_standard, predicted_standard, gridsize=32, mincnt=1, cmap="viridis")
    limits = [min(true_standard.min(), predicted_standard.min()), max(true_standard.max(), predicted_standard.max())]
    axes[1].plot(limits, limits, "--", color="white", linewidth=0.9)
    axes[1].set(xlabel="OGS response (standardized)", ylabel="Surrogate prediction", title="(b) Held-out response parity")
    axes[1].grid(True)
    return save_figure(fig, "05_surrogate_training")


def profile_settings(profile: str | None = None) -> dict:
    selected = (profile or os.environ.get("PARA_OPTI_PROFILE", "quick")).lower()
    max_training_samples = 2**7
    direct_iterations = int(math.ceil(1.5 * max_training_samples))
    if selected == "full":
        return {
            "profile": "full",
            "direct_maxiter": direct_iterations,
            "direct_popsize": 3,
            "sobol_exponent": 7,
            "inverse_epochs": 2600,
            "surrogate_epochs": 3200,
            "surrogate_de_maxiter": 100,
        }
    if selected != "quick":
        raise ValueError("profile 必须为 'quick' 或 'full'")
    return {
        "profile": "quick",
        "direct_maxiter": direct_iterations,
        "direct_popsize": 2,
        "sobol_exponent": 7,
        "inverse_epochs": 1600,
        "surrogate_epochs": 2200,
        "surrogate_de_maxiter": 60,
    }
