"""Fixed-geology mesh refinement and fully separated OGS experiment storage."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import groundwater_workflow as gw

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "experiments" / "mesh_20260912"
ORIGINAL_RUN = gw.run_groundwater_borehole_model
LOWER = np.array(gw.PARAMETER_BOUNDS)[:, 0]
UPPER = np.array(gw.PARAMETER_BOUNDS)[:, 1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def configure(level: int):
    root = STUDY / f"r{level}"
    gw.MESH_DIR = root / "out"
    gw.RESULTS_DIR = root / "results"
    gw.FIGURES_DIR = root / "figures"
    gw.SIMULATION_DIR = root / "simulations"
    gw.DATASET_DIR = gw.RESULTS_DIR / "simulation_dataset"
    gw.MSH_FILE = gw.MESH_DIR / f"{gw.MESH_PREFIX}.msh"
    gw.ensure_directories()
    return root


def refined_grid(base, factor):
    """Subdivide the same trilinear cells without reclassifying geology."""
    nz, ny, nx = base["label_grid"].shape
    kk, jj, ii = np.meshgrid(np.linspace(0, nz, nz * factor + 1),
                            np.linspace(0, ny, ny * factor + 1),
                            np.linspace(0, nx, nx * factor + 1), indexing="ij")
    interpolator = RegularGridInterpolator((np.arange(nz+1), np.arange(ny+1), np.arange(nx+1)), base["surfaces"])
    surfaces = interpolator(np.stack([kk, jj, ii], axis=-1))
    gx = np.linspace(base["gx"][0], base["gx"][-1], nx*factor+1)
    gy = np.linspace(base["gy"][0], base["gy"][-1], ny*factor+1)
    labels = base["label_grid"].repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
    zz = (surfaces[:-1,:-1,:-1]+surfaces[1:,:-1,:-1]+surfaces[:-1,1:,:-1]+surfaces[1:,1:,:-1]
          +surfaces[:-1,:-1,1:]+surfaces[1:,:-1,1:]+surfaces[:-1,1:,1:]+surfaces[1:,1:,1:])/8
    zindex,yindex,xindex=np.indices(labels.shape)
    centers=np.column_stack([((gx[:-1]+gx[1:])/2)[xindex.ravel()],
                             ((gy[:-1]+gy[1:])/2)[yindex.ravel()],zz.ravel()])
    return {**base,"gx":gx,"gy":gy,"surfaces":surfaces,"labels":labels.ravel(),
            "label_grid":labels,"cell_centers":centers,"cell_indices":list(zip(zindex.ravel(),yindex.ravel(),xindex.ravel()))}


def prepare(level):
    import pyvista as pv
    root=configure(level)
    summary_path=gw.RESULTS_DIR/"mesh_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    boreholes=gw.read_boreholes()
    base=gw.construct_rbf_grid(boreholes, nx=24, ny=14, nz=32)
    grid=refined_grid(base,level)
    gw.build_gmsh_mesh(grid)
    domain=gw.convert_mesh_to_vtu(gw.MSH_FILE)
    mesh=pv.read(domain).compute_cell_sizes(length=False,area=False,volume=True)
    dz=np.abs(np.diff(grid["surfaces"],axis=0))
    summary={"level":level,"elements":int(mesh.n_cells),"nodes":int(mesh.n_points),
             "dx_m":float(np.diff(grid["gx"])[0]),"dy_m":float(np.diff(grid["gy"])[0]),
             "dz_min_m":float(dz.min()),"dz_max_m":float(dz.max()),"dz_median_m":float(np.median(dz)),
             "material_cells":{name:int(np.sum(grid["labels"]==i)) for i,name in enumerate(grid["material_names"])},
             "material_volumes_m3":{name:float(mesh["Volume"][mesh["MaterialIDs"]==i].sum()) for i,name in enumerate(grid["material_names"])},
             "mesh_sha256":hashlib.sha256(domain.read_bytes()).hexdigest(),
             "geometry_rule":"trilinear subdivision of fixed RBF parent cells; parent MaterialIDs retained",
             "sampling":"linear interpolation at invariant physical coordinates"}
    points=pd.read_csv(ROOT/"results"/"material_test_points.csv")
    points.to_csv(gw.RESULTS_DIR/"material_test_points.csv",index=False,encoding="utf-8-sig")
    gw.plot_geological_model(grid,boreholes,points)
    write_json(summary_path,summary)
    return summary


def run_saved(parameters, label, targets, keep_raw=False, schedule=None):
    path=gw.DATASET_DIR/f"{label}.npz"
    parameters=np.asarray(parameters,float)
    if path.exists():
        with np.load(path) as s:
            if not np.allclose(s["parameters"],parameters,atol=1e-12,rtol=0):
                raise ValueError(f"Parameter mismatch in persisted OGS sample {path}")
            expected_times = (gw.MAIN_TIME_POINTS_DAYS if schedule is None else np.asarray(schedule)) * gw.SECONDS_PER_DAY
            summary=json.loads((gw.RESULTS_DIR/"mesh_summary.json").read_text(encoding="utf-8"))
            if (not np.array_equal(s["targets"],np.asarray(targets))
                or not np.allclose(s["times"],expected_times,rtol=0,atol=1e-6)
                or str(s["mesh_sha256"]) != summary["mesh_sha256"]):
                raise ValueError(f"Mesh, coordinates, or time schedule mismatch in {path}")
            return {k:s[k].copy() for k in s.files}
    km,pm=gw.material_properties_from_parameters(parameters)
    simulation=ORIGINAL_RUN(label,permeabilities=km,porosities=pm,targets=targets,
                            keep_raw=keep_raw,target_sampling="interpolate",time_points_days=schedule)
    summary=json.loads((gw.RESULTS_DIR/"mesh_summary.json").read_text(encoding="utf-8"))
    record={k:simulation[k] for k in ("pressure","velocity","times","targets","sample_points","elapsed_seconds")}
    record.update(parameters=parameters,mesh_sha256=summary["mesh_sha256"],source="OpenGeoSys executable and PVD/VTU extraction")
    if not np.isfinite(record["pressure"]).all() or not np.isfinite(record["velocity"]).all():
        raise RuntimeError("Non-finite OGS response")
    np.savez_compressed(path,**record)
    return record


def audit_geometry():
    """Use exact bilinear-height integration, not VTK's warped-face tessellation."""
    import pyvista as pv
    selection=json.loads((STUDY/"selection.json").read_text(encoding="utf-8"))
    rows=[]
    for level in (1,2,3):
        configure(level)
        mesh=pv.read(gw.MESH_DIR/f"{gw.MESH_PREFIX}_domain.vtu")
        vertices=mesh.points[mesh.cells_dict[12]]
        volume=np.ptp(vertices[:,:,0],axis=1)*np.ptp(vertices[:,:,1],axis=1)*(vertices[:,4:,2].mean(axis=1)-vertices[:,:4,2].mean(axis=1))
        assert (volume>0).all()
        summary=json.loads((gw.RESULTS_DIR/"mesh_summary.json").read_text(encoding="utf-8"))
        summary["material_volumes_m3"]={name:float(volume[mesh["MaterialIDs"]==i].sum()) for i,name in enumerate(gw.OPTIMIZED_MATERIALS)}
        summary["volume_method"]="exact integration of bilinear top/bottom height over rectangular XY footprint"
        write_json(gw.RESULTS_DIR/"mesh_summary.json",summary)
        rows.append(summary)
    for summary in rows[1:]:
        assert np.allclose(list(summary["material_volumes_m3"].values()),list(rows[0]["material_volumes_m3"].values()),rtol=1e-10)
    selection["meshes"]=rows
    write_json(STUDY/"selection.json",selection)
    print("Exact finite-element volumes agree across all refinement levels",flush=True)


def stability():
    selected=json.loads((STUDY/"selection.json").read_text(encoding="utf-8"))["selected_level"]
    configure(selected)
    targets=pd.read_csv(gw.RESULTS_DIR/"material_test_points.csv")[["x","y","z"]].to_numpy()
    schedule=np.r_[gw.MAIN_TIME_POINTS_DAYS,100.,200.,500.,1000.]
    parameters=[gw.TRUE_PARAMETER_VECTOR,np.r_[LOWER[:7],UPPER[7:]]]
    rows=[]
    for i,p in enumerate(parameters):
        r=run_saved(p,f"stability_{i}",targets,keep_raw=(i==0),schedule=schedule)
        k=int(np.flatnonzero(np.isclose(schedule,50.))[0])
        log_change=np.log10(np.maximum(r["velocity"][:,k],1e-30))-np.log10(np.maximum(r["velocity"][:,-1],1e-30))
        rows.append({"scenario":"reference" if i==0 else "low_permeability_high_porosity_corner",
                     "pressure_change_50_to_1000_fullscale":float(np.max(np.abs(r["pressure"][:,k]-r["pressure"][:,-1]))/1e7),
                     "log_velocity_change_50_to_1000_max":float(np.max(np.abs(log_change)))})
    write_json(gw.RESULTS_DIR/"stability_summary.json",rows)
    print(json.dumps(rows),flush=True)


def misfit(pressure,velocity,observations):
    # Initial conditions contain no inversion information and are excluded.
    p=np.asarray(pressure)[:,1:]; q=np.asarray(velocity)[:,1:]
    op=observations["pressure"][:,1:]; oq=observations["velocity"][:,1:]
    return float(np.mean(((p-op)/np.maximum(np.abs(op),1e4))**2)
                 +np.mean((np.log10(np.maximum(q,1e-30))-np.log10(np.maximum(oq,1e-30)))**2))


def screen(levels=(1,2,3)):
    STUDY.mkdir(parents=True,exist_ok=True)
    write_json(STUDY/"protocol.json",{
        "geometry":"same 9568 parent cells; all child cells inherit parent lithology",
        "levels":list(levels),"selection_criteria":{"pressure_fullscale_rmse_max":0.02,"log_velocity_rmse_max":0.10},
        "selection_rule":"smallest refined mesh (r>=2) satisfying both fixed-coordinate error criteria against the finest tested grid across all three hydraulic scenarios",
        "method_difference_used_for_mesh_selection":False,
        "reference_status":"finest tested mesh is a numerical reference, not exact truth",
        "true_ogs_cost":"count actual completed solver calls, cache hits excluded",
        "literature":"https://ogstools.opengeosys.org/0.8.0/auto_examples/howto_postprocessing/plot_convergence_study_steady_state_diffusion.html"})
    truth=gw.TRUE_PARAMETER_VECTOR
    scenarios=[truth,np.clip(truth+np.r_[np.full(7,0.4),np.full(7,0.02)],LOWER,UPPER),
               np.clip(truth+np.r_[np.full(7,-0.4),np.full(7,-0.02)],LOWER,UPPER)]
    targets=pd.read_csv(ROOT/"results"/"material_test_points.csv")[["x","y","z"]].to_numpy()
    summaries=[]
    for level in levels:
        summary=prepare(level)
        summaries.append(summary)
        for i,parameters in enumerate(scenarios):
            r=run_saved(parameters,f"mesh_screen_{i}",targets,keep_raw=(i==0))
            print(json.dumps({"stage":"mesh_screen","level":level,"scenario":i,"elements":summary["elements"],"seconds":float(r["elapsed_seconds"])}),flush=True)
    rows=[]
    reference=levels[-1]
    for summary in summaries:
        for i in range(len(scenarios)):
            with np.load(STUDY/f"r{summary['level']}"/"results"/"simulation_dataset"/f"mesh_screen_{i}.npz") as a, np.load(STUDY/f"r{reference}"/"results"/"simulation_dataset"/f"mesh_screen_{i}.npz") as b:
                rows.append({"level":summary["level"],"scenario":i,"elements":summary["elements"],
                             "pressure_fullscale_rmse":float(np.sqrt(np.mean(((a["pressure"][:,1:]-b["pressure"][:,1:])/1e7)**2))),
                             "log_velocity_rmse":float(np.sqrt(np.mean((np.log10(np.maximum(a["velocity"][:,1:],1e-30))-np.log10(np.maximum(b["velocity"][:,1:],1e-30)))**2))),
                             "ogs_seconds":float(a["elapsed_seconds"])})
    frame=pd.DataFrame(rows)
    frame.to_csv(STUDY/"mesh_screen.csv",index=False)
    eligible=[level for level in levels[:-1] if level>=2 and frame.loc[frame.level==level,"pressure_fullscale_rmse"].max()<=0.02 and frame.loc[frame.level==level,"log_velocity_rmse"].max()<=0.10]
    selected=eligible[0] if eligible else reference
    write_json(STUDY/"selection.json",{"selected_level":selected,"reference_level":reference,
                                         "criterion_passed_against_finer_mesh":bool(eligible),"meshes":summaries,
                                         "selection_reason":"fixed-coordinate response tolerance and physical cost" if eligible else "finest tested resolution; tolerance against a finer mesh remains unverified"})
    print(frame.to_string(index=False),flush=True)
    print(f"SELECTED_LEVEL={selected}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--levels",nargs="+",type=int,default=[1,2,3]); args=p.parse_args()
    screen(tuple(args.levels))
