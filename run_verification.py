"""Recompute auxiliary experiments from released meshes, without borehole data."""
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import mesh_resolution_study as ms
import groundwater_workflow as gw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true',help='Resume this verification directory using validated cached solves')
    args=p.parse_args()
    output=args.output.resolve()
    if output.exists() and not args.resume: p.error('Use a new output directory or --resume')
    source=Path(__file__).resolve().parent/'experiments/mesh_20260912'
    for level in (1,2,3):
        if not (output/f'r{level}/out').exists():
            shutil.copytree(source/f'r{level}/out',output/f'r{level}/out')
        dest=output/f'r{level}/results';dest.mkdir(exist_ok=True)
        for name in ['mesh_summary.json','material_test_points.csv']:
            shutil.copy2(source/f'r{level}/results'/name,dest/name)
    ms.STUDY=output
    ms.screen((1,2,3))
    ms.audit_geometry()
    ms.stability()
    ms.configure(2)
    result=gw.run_two_layer_analytical_benchmark(force=True)
    print(result['summary'])
    targets=pd.read_csv(gw.RESULTS_DIR/'material_test_points.csv')[['x','y','z']].to_numpy()
    ms.run_saved(gw.TRUE_PARAMETER_VECTOR,'truth',targets,keep_raw=True)
    import make_refined_figures as figures
    figures.mesh_figures();figures.workflows();figures.benchmark_figure()
    print('Auxiliary experiment and figure generation completed:',output)

if __name__=='__main__':main()
