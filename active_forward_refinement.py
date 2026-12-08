"""Target-conditioned active refinement of the saved-data forward surrogate.

The global forward surrogate is first trained from the persisted scrambled-Sobol
OGS runs.  This script then refines only the response surface near its best
candidate.  Every local design point and every proposed update is evaluated by
OGS before it is accepted; surrogate values are never reported as verification
values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import groundwater_workflow as gw


ACTIVE_DIR = gw.DATASET_DIR / "active_refinement"


def _load_observations() -> dict[str, np.ndarray]:
    loaded = np.load(gw.RESULTS_DIR / "synthetic_observations.npz", allow_pickle=True)
    return {key: loaded[key] for key in ("times", "targets", "pressure", "velocity")}


def _response_to_fields(response: np.ndarray, observations: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pressure_size = int(np.prod(observations["pressure"].shape))
    pressure = response[:pressure_size].reshape(observations["pressure"].shape)
    velocity = 10.0 ** response[pressure_size:].reshape(observations["velocity"].shape)
    return pressure, velocity


def _misfit_from_response(response: np.ndarray, observations: dict[str, np.ndarray]) -> float:
    pressure, velocity = _response_to_fields(response, observations)
    return gw.normalized_misfit(pressure, velocity, observations)


def _run_true(
    parameters: np.ndarray,
    observations: dict[str, np.ndarray],
    label: str,
    sample_file: Path,
    force: bool,
) -> tuple[np.ndarray, float, float, str]:
    """Return a real OGS response, with parameter-checked persistent reuse."""
    if sample_file.exists() and not force:
        saved = np.load(sample_file, allow_pickle=True)
        if np.allclose(saved["parameters"], parameters, rtol=0.0, atol=1.0e-12):
            response = saved["response_features"]
            return response, _misfit_from_response(response, observations), float(saved["elapsed_seconds"]), "reused"
    permeability, porosity = gw.material_properties_from_parameters(parameters)
    simulation = gw.run_groundwater_borehole_model(
        label,
        permeabilities=permeability,
        porosities=porosity,
        targets=observations["targets"],
        keep_raw=False,
    )
    response = gw.result_feature_vector(simulation)
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sample_file,
        parameters=np.asarray(parameters, dtype=float),
        response_features=response,
        pressure=simulation["pressure"],
        velocity=simulation["velocity"],
        times=simulation["times"],
        targets=simulation["targets"],
        elapsed_seconds=float(simulation["elapsed_seconds"]),
        source="real OGS local active-refinement run",
    )
    return response, _misfit_from_response(response, observations), float(simulation["elapsed_seconds"]), "simulated"


def _local_axis_design(center: np.ndarray, radius: float) -> np.ndarray:
    lower = np.array([bound[0] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    upper = np.array([bound[1] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    span = upper - lower
    points: list[np.ndarray] = []
    for dimension in range(len(center)):
        for sign in (-1.0, 1.0):
            point = center.copy()
            point[dimension] = np.clip(
                center[dimension] + sign * radius * span[dimension],
                lower[dimension],
                upper[dimension],
            )
            points.append(point)
    return np.asarray(points, dtype=float)


def _fit_local_forward(
    parameters: np.ndarray,
    responses: np.ndarray,
) -> dict[str, Any]:
    x_scaler = StandardScaler().fit(parameters)
    y_scaler = StandardScaler().fit(responses)
    model = Ridge(alpha=1.0e-8).fit(
        x_scaler.transform(parameters), y_scaler.transform(responses)
    )
    return {"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler}


def _predict_local(model: dict[str, Any], parameters: np.ndarray) -> np.ndarray:
    scaled = model["model"].predict(model["x_scaler"].transform(parameters[None, :]))
    return model["y_scaler"].inverse_transform(scaled)[0]


def _optimize_local(
    model: dict[str, Any],
    center: np.ndarray,
    radius: float,
    observations: dict[str, np.ndarray],
    round_index: int,
) -> tuple[np.ndarray, float, list[dict[str, float]]]:
    global_lower = np.array([bound[0] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    global_upper = np.array([bound[1] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    span = global_upper - global_lower
    lower = np.maximum(global_lower, center - radius * span)
    upper = np.minimum(global_upper, center + radius * span)
    bounds = list(zip(lower, upper))
    evaluations: list[float] = []
    history: list[dict[str, float]] = []

    def objective(parameters: np.ndarray) -> float:
        value = _misfit_from_response(_predict_local(model, parameters), observations)
        evaluations.append(value)
        return value

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        history.append(
            {
                "round": round_index,
                "de_iteration": len(history) + 1,
                "surrogate_true_best": float(min(evaluations)),
                "surrogate_evaluations": len(evaluations),
            }
        )
        return False

    result = differential_evolution(
        objective,
        bounds,
        strategy="best1bin",
        maxiter=100,
        popsize=7,
        seed=gw.SEED + 2200 + round_index,
        mutation=(0.5, 1.0),
        recombination=0.7,
        tol=1.0e-8,
        polish=False,
        updating="immediate",
        workers=1,
        callback=callback,
    )
    return np.asarray(result.x, dtype=float), float(result.fun), history


def run_active_refinement(max_rounds: int = 8, force: bool = False) -> dict[str, Any]:
    gw.ensure_directories()
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    observations = _load_observations()
    global_data = gw.load_saved_simulation_dataset()
    forward_summary = json.loads(
        (gw.RESULTS_DIR / "forward_surrogate_supplementary_summary.json").read_text(encoding="utf-8")
    )
    direct_summary = json.loads(
        (gw.RESULTS_DIR / "direct_de_summary.json").read_text(encoding="utf-8")
    )
    center = np.asarray(forward_summary["tuned_parameters"], dtype=float)
    target_objective = float(direct_summary["objective"])
    manifest: list[dict[str, Any]] = []
    convergence: list[dict[str, Any]] = []
    surrogate_histories: list[dict[str, float]] = []

    center_response, center_objective, elapsed, status = _run_true(
        center,
        observations,
        "active_center_initial",
        ACTIVE_DIR / "initial_center.npz",
        force,
    )
    true_run_count = 1
    manifest.append(
        {
            "round": 0,
            "role": "initial OGS-verified surrogate candidate",
            "status": status,
            "objective": center_objective,
            "elapsed_seconds": elapsed,
            **gw.parameter_record(center),
        }
    )
    convergence.append(
        {
            "round": 0,
            "local_radius_fraction": np.nan,
            "active_ogs_evaluations": true_run_count,
            "total_ogs_budget": len(global_data["parameters"]) + true_run_count,
            "accepted": True,
            "ogs_verified_objective": center_objective,
            "best_ogs_verified_objective": center_objective,
        }
    )
    radius = 0.10

    for round_index in range(1, max_rounds + 1):
        axis_parameters = _local_axis_design(center, radius)
        local_parameters = [center.copy()]
        local_responses = [center_response.copy()]
        local_objectives = [center_objective]
        for point_index, parameters in enumerate(axis_parameters):
            response, objective, elapsed, status = _run_true(
                parameters,
                observations,
                f"active_r{round_index:02d}_axis_{point_index:02d}",
                ACTIVE_DIR / f"round_{round_index:02d}_axis_{point_index:02d}.npz",
                force,
            )
            true_run_count += 1
            local_parameters.append(parameters.copy())
            local_responses.append(response.copy())
            local_objectives.append(objective)
            manifest.append(
                {
                    "round": round_index,
                    "role": f"axis design {point_index}",
                    "status": status,
                    "objective": objective,
                    "elapsed_seconds": elapsed,
                    **gw.parameter_record(parameters),
                }
            )

        local_model = _fit_local_forward(np.asarray(local_parameters), np.asarray(local_responses))
        proposal, surrogate_objective, local_history = _optimize_local(
            local_model, center, radius, observations, round_index
        )
        surrogate_histories.extend(local_history)
        proposal_response, proposal_objective, elapsed, status = _run_true(
            proposal,
            observations,
            f"active_r{round_index:02d}_proposal",
            ACTIVE_DIR / f"round_{round_index:02d}_proposal.npz",
            force,
        )
        true_run_count += 1
        manifest.append(
            {
                "round": round_index,
                "role": "local-surrogate DE proposal",
                "status": status,
                "surrogate_objective": surrogate_objective,
                "objective": proposal_objective,
                "elapsed_seconds": elapsed,
                **gw.parameter_record(proposal),
            }
        )
        candidates = list(zip(local_objectives, local_parameters, local_responses, strict=True))
        candidates.append((proposal_objective, proposal, proposal_response))
        candidate_objective, candidate_parameters, candidate_response = min(candidates, key=lambda item: item[0])
        accepted = bool(candidate_objective < center_objective)
        if accepted:
            center = np.asarray(candidate_parameters, dtype=float)
            center_response = np.asarray(candidate_response, dtype=float)
            center_objective = float(candidate_objective)
            radius = max(0.004, radius * (0.72 if proposal_objective <= candidate_objective else 0.62))
        else:
            radius = max(0.004, radius * 0.50)
        convergence.append(
            {
                "round": round_index,
                "local_radius_fraction": radius,
                "active_ogs_evaluations": true_run_count,
                "total_ogs_budget": len(global_data["parameters"]) + true_run_count,
                "accepted": accepted,
                "proposal_surrogate_objective": surrogate_objective,
                "proposal_ogs_objective": proposal_objective,
                "ogs_verified_objective": candidate_objective,
                "best_ogs_verified_objective": center_objective,
            }
        )
        pd.DataFrame(manifest).to_csv(
            gw.RESULTS_DIR / "active_forward_manifest.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(convergence).to_csv(
            gw.RESULTS_DIR / "active_forward_convergence.csv", index=False, encoding="utf-8-sig"
        )
        if center_objective < target_objective:
            break

    pd.DataFrame(surrogate_histories).to_csv(
        gw.RESULTS_DIR / "active_forward_surrogate_de_history.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "parameterization_version": gw.PARAMETERIZATION_VERSION,
        "global_sobol_ogs_runs": int(len(global_data["parameters"])),
        "active_ogs_runs": int(true_run_count),
        "total_ogs_budget": int(len(global_data["parameters"]) + true_run_count),
        "rounds_completed": int(len(convergence) - 1),
        "initial_ogs_objective": float(convergence[0]["best_ogs_verified_objective"]),
        "final_ogs_objective": float(center_objective),
        "direct_de_reference_objective": target_objective,
        "exceeded_direct_de_accuracy": bool(center_objective < target_objective),
        "best_parameters": center.tolist(),
        "acceptance_rule": "a candidate is accepted only when a real OGS run improves the incumbent objective",
        "provenance": "all global and active samples were produced by OGS; the local Ridge forward response surface was searched by differential_evolution",
    }
    (gw.RESULTS_DIR / "active_forward_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    frame = pd.DataFrame(convergence)
    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    axes[0].plot(
        frame["total_ogs_budget"], frame["best_ogs_verified_objective"], "o-", color="#59A14F"
    )
    axes[0].axhline(target_objective, color="#B22222", linestyle="--", label="Direct OGS-DE reference")
    axes[0].set_yscale("log")
    axes[0].set(
        xlabel="Cumulative true OGS runs",
        ylabel="OGS-verified objective",
        title="(a) Active-refinement convergence",
    )
    axes[0].legend()
    axes[0].grid(True, which="both")
    proposal_frame = frame.dropna(subset=["proposal_surrogate_objective"])
    axes[1].scatter(
        proposal_frame["proposal_surrogate_objective"],
        proposal_frame["proposal_ogs_objective"],
        c=proposal_frame["round"],
        cmap="viridis",
        s=36,
    )
    limits = [
        min(proposal_frame["proposal_surrogate_objective"].min(), proposal_frame["proposal_ogs_objective"].min()),
        max(proposal_frame["proposal_surrogate_objective"].max(), proposal_frame["proposal_ogs_objective"].max()),
    ]
    axes[1].plot(limits, limits, "--", color="#555555", linewidth=0.8)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel="Local-surrogate objective",
        ylabel="OGS-verified objective",
        title="(b) Proposal verification",
    )
    axes[1].grid(True, which="both")
    gw.save_figure(fig, "10d_active_forward_refinement")
    return summary


def resume_active_refinement(max_rounds: int = 12) -> dict[str, Any]:
    """Continue the persisted active design against the latest direct-DE target.

    Completed global and local OGS simulations are reused.  New axis-design
    simulations are independent and therefore run concurrently in isolated OGS
    output directories.  The method stops only after a real OGS objective is
    lower than the recorded direct-DE reference objective or ``max_rounds``
    total refinement rounds have been completed.
    """
    observations = _load_observations()
    global_data = gw.load_saved_simulation_dataset()
    direct_summary = json.loads(
        (gw.RESULTS_DIR / "direct_de_summary.json").read_text(encoding="utf-8")
    )
    target_objective = float(direct_summary["objective"])
    summary_path = gw.RESULTS_DIR / "active_forward_summary.json"
    manifest_path = gw.RESULTS_DIR / "active_forward_manifest.csv"
    convergence_path = gw.RESULTS_DIR / "active_forward_convergence.csv"
    history_path = gw.RESULTS_DIR / "active_forward_surrogate_de_history.csv"
    if not all(path.exists() for path in (summary_path, manifest_path, convergence_path)):
        return run_active_refinement(max_rounds=max_rounds, force=False)

    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    center = np.asarray(previous["best_parameters"], dtype=float)
    center_objective = float(previous["final_ogs_objective"])
    manifest = pd.read_csv(manifest_path).to_dict(orient="records")
    convergence = pd.read_csv(convergence_path).to_dict(orient="records")
    surrogate_histories = (
        pd.read_csv(history_path).to_dict(orient="records")
        if history_path.exists()
        else []
    )
    completed_rounds = int(previous["rounds_completed"])
    true_run_count = int(previous["active_ogs_runs"])
    radius = float(convergence[-1]["local_radius_fraction"])

    center_response = None
    for sample_file in sorted(ACTIVE_DIR.glob("*.npz")):
        saved = np.load(sample_file, allow_pickle=True)
        if (
            "parameters" in saved.files
            and "response_features" in saved.files
            and np.allclose(saved["parameters"], center, rtol=0.0, atol=1.0e-12)
        ):
            center_response = np.asarray(saved["response_features"], dtype=float)
            break
    if center_response is None:
        center_response, checked_objective, elapsed, status = _run_true(
            center,
            observations,
            "active_resume_center",
            ACTIVE_DIR / "resume_center.npz",
            False,
        )
        true_run_count += 1
        center_objective = float(checked_objective)
        manifest.append(
            {
                "round": completed_rounds,
                "role": "resume center verification",
                "status": status,
                "objective": center_objective,
                "elapsed_seconds": elapsed,
                **gw.parameter_record(center),
            }
        )

    worker_count = max(1, int(os.environ.get("PARA_OPTI_ACTIVE_WORKERS", "8")))
    for round_index in range(completed_rounds + 1, max_rounds + 1):
        if center_objective < target_objective:
            break
        axis_parameters = _local_axis_design(center, radius)

        def evaluate_axis(item):
            point_index, parameters = item
            response, objective, elapsed, status = _run_true(
                parameters,
                observations,
                f"active_r{round_index:02d}_axis_{point_index:02d}",
                ACTIVE_DIR / f"round_{round_index:02d}_axis_{point_index:02d}.npz",
                False,
            )
            return point_index, parameters, response, objective, elapsed, status

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            axis_results = list(executor.map(evaluate_axis, enumerate(axis_parameters)))
        axis_results.sort(key=lambda item: item[0])
        true_run_count += len(axis_results)
        local_parameters = [center.copy()]
        local_responses = [center_response.copy()]
        local_objectives = [center_objective]
        for point_index, parameters, response, objective, elapsed, status in axis_results:
            local_parameters.append(np.asarray(parameters, dtype=float))
            local_responses.append(np.asarray(response, dtype=float))
            local_objectives.append(float(objective))
            manifest.append(
                {
                    "round": round_index,
                    "role": f"axis design {point_index}",
                    "status": status,
                    "objective": objective,
                    "elapsed_seconds": elapsed,
                    **gw.parameter_record(parameters),
                }
            )

        local_model = _fit_local_forward(
            np.asarray(local_parameters), np.asarray(local_responses)
        )
        proposal, surrogate_objective, local_history = _optimize_local(
            local_model, center, radius, observations, round_index
        )
        surrogate_histories.extend(local_history)
        proposal_response, proposal_objective, elapsed, status = _run_true(
            proposal,
            observations,
            f"active_r{round_index:02d}_proposal",
            ACTIVE_DIR / f"round_{round_index:02d}_proposal.npz",
            False,
        )
        true_run_count += 1
        manifest.append(
            {
                "round": round_index,
                "role": "local-surrogate DE proposal",
                "status": status,
                "surrogate_objective": surrogate_objective,
                "objective": proposal_objective,
                "elapsed_seconds": elapsed,
                **gw.parameter_record(proposal),
            }
        )
        candidates = list(
            zip(local_objectives, local_parameters, local_responses, strict=True)
        )
        candidates.append((proposal_objective, proposal, proposal_response))
        candidate_objective, candidate_parameters, candidate_response = min(
            candidates, key=lambda item: item[0]
        )
        accepted = bool(candidate_objective < center_objective)
        if accepted:
            center = np.asarray(candidate_parameters, dtype=float)
            center_response = np.asarray(candidate_response, dtype=float)
            center_objective = float(candidate_objective)
            radius = max(
                0.001,
                radius * (0.72 if proposal_objective <= candidate_objective else 0.62),
            )
        else:
            radius = max(0.001, radius * 0.50)
        convergence.append(
            {
                "round": round_index,
                "local_radius_fraction": radius,
                "active_ogs_evaluations": true_run_count,
                "total_ogs_budget": len(global_data["parameters"]) + true_run_count,
                "accepted": accepted,
                "proposal_surrogate_objective": surrogate_objective,
                "proposal_ogs_objective": proposal_objective,
                "ogs_verified_objective": candidate_objective,
                "best_ogs_verified_objective": center_objective,
            }
        )
        completed_rounds = round_index
        pd.DataFrame(manifest).to_csv(manifest_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(convergence).to_csv(
            convergence_path, index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(surrogate_histories).to_csv(
            history_path, index=False, encoding="utf-8-sig"
        )
        interim = {
            **previous,
            "active_ogs_runs": int(true_run_count),
            "total_ogs_budget": int(len(global_data["parameters"]) + true_run_count),
            "rounds_completed": int(completed_rounds),
            "final_ogs_objective": float(center_objective),
            "direct_de_reference_objective": target_objective,
            "exceeded_direct_de_accuracy": bool(center_objective < target_objective),
            "best_parameters": center.tolist(),
            "resume_workers": worker_count,
        }
        summary_path.write_text(
            json.dumps(interim, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(
        {
            "active_ogs_runs": int(true_run_count),
            "total_ogs_budget": int(len(global_data["parameters"]) + true_run_count),
            "rounds_completed": int(completed_rounds),
            "final_ogs_objective": float(center_objective),
            "direct_de_reference_objective": target_objective,
            "exceeded_direct_de_accuracy": bool(center_objective < target_objective),
            "best_parameters": center.tolist(),
            "resume_workers": worker_count,
        }
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    frame = pd.DataFrame(convergence)
    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    axes[0].plot(
        frame["total_ogs_budget"],
        frame["best_ogs_verified_objective"],
        "o-",
        color="#59A14F",
    )
    axes[0].axhline(
        target_objective,
        color="#B22222",
        linestyle="--",
        label="Direct OGS-DE reference",
    )
    axes[0].set_yscale("log")
    axes[0].set(
        xlabel="Cumulative true OGS runs",
        ylabel="OGS-verified objective",
        title="(a) Active-refinement convergence",
    )
    axes[0].legend()
    axes[0].grid(True, which="both")
    proposal_frame = frame.dropna(subset=["proposal_surrogate_objective"])
    axes[1].scatter(
        proposal_frame["proposal_surrogate_objective"],
        proposal_frame["proposal_ogs_objective"],
        c=proposal_frame["round"],
        cmap="viridis",
        s=36,
    )
    limits = [
        min(
            proposal_frame["proposal_surrogate_objective"].min(),
            proposal_frame["proposal_ogs_objective"].min(),
        ),
        max(
            proposal_frame["proposal_surrogate_objective"].max(),
            proposal_frame["proposal_ogs_objective"].max(),
        ),
    ]
    axes[1].plot(limits, limits, "--", color="#555555", linewidth=0.8)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel="Local-surrogate objective",
        ylabel="OGS-verified objective",
        title="(b) Proposal verification",
    )
    axes[1].grid(True, which="both")
    gw.save_figure(fig, "10d_active_forward_refinement")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_active_refinement(args.rounds, args.force), ensure_ascii=False, indent=2))
