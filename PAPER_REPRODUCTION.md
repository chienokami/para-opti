# Mapping the manuscript to executable workflows

The public reproduction starts from the released geological meshes. The original
borehole workbook is private. Figure 2 (57 borehole collars and 155 logged
intervals) and geological reconstruction from those records are excluded from
public regeneration. This exception does not affect simulation or inversion on
the released meshes.

## Main computation

`python run_experiment.py all --output runs/full` regenerates 256 training and
32 external-validation cases, fits and selects the models, and executes the
inverse-network, surrogate-correction and direct-DE workflows. The independent
local rerun on 9 December 2026 completed 87 model configurations and 26 HPO
evaluations. Its surrogate-correction result was 8.180227360708583e-5 with 373
calls; direct DE reached 0.07757985116338577 with 512 calls. An independent audit
of 919 newly generated response records passed. This run used a fresh output
directory, with no copied response database or pretrained checkpoints.

## Auxiliary physical checks

`python run_verification.py --output runs/verification` runs three hydraulic
scenarios on each released r1/r2/r3 mesh, checks volumes, runs long-time stability
cases and verifies an 800-hexahedron 3-D two-layer model against the analytical
Darcy solution. It also generates the verification and workflow figures.
The complete auxiliary workflow was executed locally on 10 December 2026.
All nine mesh-screen solves completed and selected r2 against r3; the volume
consistency check passed. Long-time stability outputs and verification figures
were generated successfully. The low-permeability/high-porosity corner still
changes beyond day 50; this diagnostic is not a claim of steady state for every
parameter combination.
Use `--resume` only to resume an interrupted verification run; cached hydraulic
records are checked against their parameters, mesh fingerprint and time schedule.

The analytical solution varies in one spatial direction; the numerical domain
is three-dimensional (10 × 2 × 1 m). The local verification returned pressure
NRMSE 5.48e-15 and relative flux error 4.66e-15, below the 1e-3 threshold.

## Figures and tables

| Manuscript item | Source / command |
|---|---|
| Figure 1 | `run_verification.py`: analytical solution and 3-D finite-element solution |
| Figure 2 | Private borehole records; not publicly regenerable |
| Figures 3–5 | `publication_schematics.py`, invoked by verification; code-generated diagrams |
| Figures 6–7 | `run_verification.py`: mesh comparison and pressure field |
| Figures 8–12 | `render_results.py`: inversion, sample-size, architecture and HPO figures |
| Table 1 | `groundwater_workflow.py`: material names, parameter bounds and reference vector |
| Table 2 | `material_test_points.csv` and mesh `MaterialIDs` |
| Table 3 | `learning()` in `run_refined_mesh_experiments.py` |
| Tables 4–5 | Result JSON files, physical response records and call manifests |

`python render_results.py --output runs/figures` regenerates Figures 8–12 from
released records in a separate directory. All supplied figure generators use
code. Runtime panels describe the measurements in their input files, and are
hardware-dependent. `--study` selects another experiment directory; it must
contain all inputs, including the separate serial timing measurements used in
the runtime panel. A full inversion run alone does not generate that auxiliary
timing file.

After both new experiments finish, measure serial prediction timings with
`python benchmark_refined_prediction.py --study runs/full --verification runs/verification`.
Then use `python render_results.py --study runs/full --output runs/fresh-figures`
to plot the new inversion and training results with their corresponding timings.

The reproduction covers scientific values and figures, not the manuscript's
Word layout or exact typesetting. Original Excel data are intentionally absent.
