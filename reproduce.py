"""Recompute physical objectives from released OGS responses (no solver required)."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'experiments/mesh_20260912/r2/results'

def objective(pressure, velocity, observations):
    p, q = np.asarray(pressure)[:, 1:], np.asarray(velocity)[:, 1:]
    op, oq = observations['pressure'][:, 1:], observations['velocity'][:, 1:]
    return float(np.mean(((p-op)/np.maximum(np.abs(op), 1e4))**2)
                 + np.mean((np.log10(np.maximum(q, 1e-30))-np.log10(np.maximum(oq, 1e-30)))**2))

def check(condition, message):
    if not condition:
        raise ValueError(message)

def verify_integrity():
    manifest = json.loads((ROOT/'checksums.json').read_text())
    for name, expected in manifest.items():
        actual = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        check(actual == expected, f'Checksum mismatch: {name}')
    return len(manifest)

def audit():
    obs = dict(np.load(RESULTS/'observations.npz', allow_pickle=False))
    dataset = RESULTS/'simulation_dataset'
    rows = []
    mesh_hash = hashlib.sha256((RESULTS.parent/'out/borehole_rbf_geo_domain.vtu').read_bytes()).hexdigest()
    for path in sorted(dataset.glob('*.npz')):
        with np.load(path, allow_pickle=False) as r:
            for key in ['pressure', 'velocity', 'parameters', 'times', 'targets']:
                check(np.isfinite(r[key]).all(), f'Nonfinite {key}: {path.name}')
            check(str(r['mesh_sha256']) == mesh_hash, f'Mesh mismatch: {path.name}')
            if r['pressure'].shape != obs['pressure'].shape or not np.array_equal(r['times'], obs['times']):
                continue  # Separate long-time stability schedules.
            check(np.array_equal(r['targets'], obs['targets']), f'Target mismatch: {path.name}')
            rows.append(dict(label=path.stem, objective=objective(r['pressure'], r['velocity'], obs),
                             seconds=float(r['elapsed_seconds'])))
    frame = pd.DataFrame(rows).set_index('label')
    active = json.loads((RESULTS/'active_result.json').read_text())
    direct = json.loads((RESULTS/'direct_result.json').read_text())
    manifest = pd.read_csv(RESULTS/'active_manifest.csv')
    check(len(manifest) == 117 and manifest.label.is_unique, 'Expected 117 unique online calls')
    np.testing.assert_allclose(frame.loc[manifest.label, 'objective'], manifest.objective, rtol=1e-10, atol=1e-14)
    trace = pd.read_csv(RESULTS/'direct_trace.csv')
    labels = [f'direct_{i:05d}' for i in trace.launch_index]
    check(len(labels) == 512 and len(set(labels)) == 512, 'Expected 512 unique direct calls')
    np.testing.assert_allclose(frame.loc[labels, 'objective'], trace.objective, rtol=1e-10, atol=1e-14)
    final = frame.loc[manifest.label, 'objective'].min()
    np.testing.assert_allclose(final, active['objective'], rtol=1e-10)
    np.testing.assert_allclose(frame.loc[labels, 'objective'].min(), direct['objective'], rtol=1e-10)
    history = pd.read_csv(RESULTS/'active_history.csv')
    for row in history.itertuples():
        selected = ['active_initial'] + [name for name in manifest.label if name.startswith('active_r') and int(name[8:10]) <= row.round]
        np.testing.assert_allclose(frame.loc[selected, 'objective'].min(), row.objective, rtol=1e-10)
    train = [f'train_{i:04d}' for i in range(256)]
    summary = {
        'active_objective': final, 'direct_objective': direct['objective'],
        'initial_objective': frame.loc['active_initial', 'objective'],
        'local_improvement_factor': frame.loc['active_initial', 'objective']/final,
        'active_calls_including_training': 256+len(manifest), 'direct_calls': len(labels),
        'training_task_hours': frame.loc[train, 'seconds'].sum()/3600,
        'online_task_hours': frame.loc[manifest.label, 'seconds'].sum()/3600,
        'direct_task_hours': frame.loc[labels, 'seconds'].sum()/3600,
        'validated_response_records': len(frame),
        'timing_definition': 'Sum of archived elapsed_seconds per OGS task, not parallel wall time. Excludes external validation, tuning and diagnostic runs.'
    }
    return summary, frame, history, trace

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reproduced')
    args = parser.parse_args()
    count = verify_integrity()
    summary, frame, history, trace = audit()
    output = args.output.resolve()
    check(output != RESULTS and RESULTS not in output.parents, 'Do not overwrite archived evidence')
    output.mkdir(parents=True, exist_ok=True)
    summary['integrity_checked_files'] = count
    (output/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    frame.to_csv(output/'recomputed_objectives.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout='constrained')
    ordered = trace.sort_values('completion_index')
    ax.semilogy(ordered.completion_index, np.minimum.accumulate(ordered.objective), label='Direct OGS-DE')
    ax.semilogy(history.ogs_budget, history.objective, 'o-', label='Surrogate + local correction')
    ax.set(xlabel='Completed OGS calls (including 256 training calls)', ylabel='Physical response objective')
    ax.grid(alpha=.2); ax.legend()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'accuracy_cost.{ext}', dpi=220)
    plt.close(fig)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
