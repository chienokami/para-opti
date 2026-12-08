"""Run new experiments in a new directory using the released mesh, never the workbook."""
from pathlib import Path
import argparse
import shutil
import json

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'train', 'inversion', 'all'])
    parser.add_argument('--output', type=Path, required=True, help='A new, nonexistent directory')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error('Output must not exist; archived runs will not be overwritten.')
    import mesh_resolution_study as ms
    import groundwater_workflow as gw
    source = ROOT/'experiments/mesh_20260912'
    output.mkdir(parents=True)
    shutil.copy2(source/'selection.json', output/'selection.json')
    shutil.copytree(source/'r2/out', output/'r2/out')
    dest = output/'r2/results'
    dest.mkdir()
    for name in ['mesh_summary.json', 'material_test_points.csv']:
        shutil.copy2(source/'r2/results'/name, dest/name)
    ms.STUDY = output
    ms.configure(2)
    if args.mode == 'smoke':
        import numpy as np
        import pandas as pd
        targets = pd.read_csv(dest/'material_test_points.csv')[['x','y','z']].to_numpy()
        result = ms.run_saved(gw.TRUE_PARAMETER_VECTOR, 'truth', targets, keep_raw=True)
        archived = dict(np.load(source/'r2/results/simulation_dataset/truth.npz'))
        error = ms.misfit(result['pressure'], result['velocity'], archived)
        (output/'solver_comparison.json').write_text(json.dumps({'objective_against_archived_truth': error}, indent=2))
        print(f'New OGS run compared with archived truth: J={error:.8g}')
        if not np.isfinite(error) or error > 1e-8:
            raise RuntimeError('Physical reference check exceeded objective tolerance 1e-8; inspect solver_comparison.json')
        return
    import run_refined_mesh_experiments as experiment
    if args.mode in ['train', 'inversion']:
        shutil.copy2(source/'r2/results/observations.npz', dest/'observations.npz')
        for file in (source/'r2/results/simulation_dataset').glob('*.npz'):
            if file.stem.startswith(('train_', 'external_')) or file.stem == 'truth':
                shutil.copy2(file, gw.DATASET_DIR/file.name)
    if args.mode == 'inversion':
        shutil.copytree(source/'r2/results/models', dest/'models')
        shutil.copy2(source/'r2/results/selected_models.json', dest/'selected_models.json')
    experiment.initialize()
    if args.mode == 'all':
        experiment.database()
    if args.mode in ['train', 'all']:
        experiment.learning()
    if args.mode in ['inversion', 'all']:
        experiment.learned_inversion()
        experiment.direct(512)

if __name__ == '__main__':
    main()
