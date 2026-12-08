# Reproducibility and provenance

## Scope

The publication benchmark is `experiments/mesh_20260912/r2`, not the older root
`results` experiment. All response data here are synthetic OGS simulation outputs.
The released mesh is derived from borehole-based geological reconstruction. Raw
Excel records, manuscripts, review files, Zotero databases, personal notebook
outputs and local solver scratch directories are excluded.

The release preserves the mesh bytes and archived responses. Private geological
reconstruction functions remain in the historical solver module for context;
public entry points never call them. The public solver obtains its material ID
mapping from the fixed seven-material configuration instead of reading Excel.
The interpolated monitoring-point extraction interface was restored, and the
forward/inverse model source versions supporting the archived Transformer
checkpoints were selected from local source snapshots. No archived objective
values or responses were edited.

## Runtime measurements

Summing `elapsed_seconds` from the distributed OGS records gives:

| Stage | Task hours |
|---|---:|
| 256 training simulations | 7.2828474 |
| 117 online correction simulations | 3.3324154 |
| Training + online | 10.6152628 |
| 512 direct-DE simulations | 8.6074714 |

These are summed per-task solver timings, not elapsed parallel wall-clock times.
They exclude external validation, hyperparameter search and separate numerical
diagnostics. These values describe the archived run distributed here.
Runs on different computers can have different timings because of hardware
performance, parallelism and system load. Runtime comparisons should use the
same hardware and timing protocol; objective values and solver-call counts
provide additional comparison measures. Reusing a training set for later inverse targets
also requires the same geological and monitoring setup.

## Validation performed for this release

- Independently recomputed physical objectives for 922 records on the main time
  schedule; the two additional long-time stability records use a different schedule.
- Checked 512 direct evaluations and 117 local-workflow evaluations against their
  manifests, including every accepted round and the final target objective.
- Checked finite arrays, mesh fingerprints and monitoring coordinates.
- Verified all seven monitoring coordinates lie in the released mesh.
- Ran a new reference-parameter OGS solve using the released mesh, without Excel.
  Its objective against the archived reference response was 0 with OGS 6.5.9.
- Loaded the selected forward Transformer checkpoint and produced a finite
  126-component response. The archived sklearn scalers originate from version
  1.9.0; the local 1.8.0 environment issued a version warning. Retraining is
  available to regenerate checkpoints for another library environment.
- Full model-selection and inverse-optimization campaigns were not rerun.
  GitHub Actions configuration is supplied; its hosted execution will occur
  after uploading the repository.

## Environments

The lightweight audit was tested with NumPy 2.3.3, pandas 2.3.3, matplotlib 3.10.6.
`requirements.txt` pins this environment's numerical dependencies.

The physical-solver/model-loading check used Python 3.13, NumPy 2.3.2, pandas 2.3.2,
SciPy 1.16.1, matplotlib 3.10.6, sklearn 1.8.0, joblib 1.5.3, torch 2.11.0 (CPU),
gmsh 4.14.1, PyVista 0.47.3, ogstools 0.8.2 and OGS 6.5.9.
`requirements-full.txt` supplies compatibility ranges; it is not a bitwise
reproduction lockfile. The separately retained historical `environment.json`
records the original experiment's reported versions and should not be mistaken
for the environment validated during packaging.

## Excluded steps

The full mesh-convergence study cannot be rerun from this package: only the
selected r2 mesh is distributed. Its selection summary is retained as provenance.
Rebuilding the geological model from raw borehole observations is intentionally
excluded. New simulations and retraining begin with the selected, fixed mesh.
