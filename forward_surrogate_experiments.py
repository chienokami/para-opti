"""Controlled sample-size, architecture and HPO studies for forward surrogates."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import groundwater_workflow as gw
import deep_learning_experiments as inverse_experiments


@dataclass(frozen=True)
class ForwardConfig:
    architecture: str = "MLP"
    width: int = 128
    depth: int = 3
    dropout: float = 0.05
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    activation: str = "GELU"


def _activation(name: str):
    import torch.nn as nn

    return {"GELU": nn.GELU, "ReLU": nn.ReLU, "SiLU": nn.SiLU}[name]()


def _build_network(config: ForwardConfig, parameter_count: int, target_count: int, time_count: int):
    import torch
    import torch.nn as nn

    response_count = 2 * target_count * time_count
    if config.architecture == "MLP":
        modules: list[nn.Module] = []
        previous = parameter_count
        for _ in range(config.depth):
            modules.extend(
                [
                    nn.Linear(previous, config.width),
                    _activation(config.activation),
                    nn.LayerNorm(config.width),
                    nn.Dropout(config.dropout),
                ]
            )
            previous = config.width
        modules.append(nn.Linear(previous, response_count))
        return nn.Sequential(*modules)

    if config.architecture == "CNN1D":
        class CNNDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.seed = nn.Linear(parameter_count, config.width * time_count)
                self.decoder = nn.Sequential(
                    nn.Conv1d(config.width, config.width, 3, padding=1),
                    _activation(config.activation),
                    nn.Dropout(config.dropout),
                    nn.Conv1d(config.width, 2 * target_count, 3, padding=1),
                )

            def forward(self, values):
                series = self.seed(values).reshape(-1, config.width, time_count)
                channels = self.decoder(series)
                return torch.cat(
                    [channels[:, :target_count].flatten(1), channels[:, target_count:].flatten(1)],
                    dim=1,
                )

        return CNNDecoder()

    if config.architecture == "GRU":
        class GRUDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Linear(parameter_count, config.width)
                self.gru = nn.GRU(
                    input_size=config.width + 1,
                    hidden_size=config.width,
                    num_layers=max(1, min(config.depth, 2)),
                    dropout=config.dropout if config.depth > 1 else 0.0,
                    batch_first=True,
                )
                self.output = nn.Linear(config.width, 2 * target_count)
                self.register_buffer("time_coordinate", torch.linspace(0.0, 1.0, time_count).reshape(1, time_count, 1))

            def forward(self, values):
                embedded = self.embedding(values).unsqueeze(1).repeat(1, time_count, 1)
                time_values = self.time_coordinate.repeat(len(values), 1, 1)
                decoded, _ = self.gru(torch.cat([embedded, time_values], dim=2))
                channels = self.output(decoded).transpose(1, 2)
                return torch.cat(
                    [channels[:, :target_count].flatten(1), channels[:, target_count:].flatten(1)],
                    dim=1,
                )

        return GRUDecoder()

    if config.architecture == "Transformer":
        class TransformerDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                head_count = 4 if config.width % 4 == 0 else 2
                self.parameter_embedding = nn.Linear(parameter_count, config.width)
                self.time_embedding = nn.Linear(1, config.width)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.width,
                    nhead=head_count,
                    dim_feedforward=4 * config.width,
                    dropout=config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    encoder_layer, num_layers=max(1, min(config.depth, 3))
                )
                self.output = nn.Linear(config.width, 2 * target_count)
                self.register_buffer(
                    "time_coordinate",
                    torch.linspace(0.0, 1.0, time_count).reshape(1, time_count, 1),
                )

            def forward(self, values):
                parameter_tokens = self.parameter_embedding(values).unsqueeze(1)
                time_tokens = self.time_embedding(
                    self.time_coordinate.repeat(len(values), 1, 1)
                )
                decoded = self.encoder(parameter_tokens + time_tokens)
                channels = self.output(decoded).transpose(1, 2)
                return torch.cat(
                    [
                        channels[:, :target_count].flatten(1),
                        channels[:, target_count:].flatten(1),
                    ],
                    dim=1,
                )

        return TransformerDecoder()
    raise ValueError(f"未知正向代理结构: {config.architecture}")


def _split(count: int, seed: int, fraction: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(count)
    validation_count = max(4, int(round(count * fraction)))
    return order[validation_count:], order[:validation_count]


def _fit(
    parameters: np.ndarray,
    responses: np.ndarray,
    external_parameters: np.ndarray,
    external_responses: np.ndarray,
    pressure_shape: tuple[int, int],
    config: ForwardConfig,
    seed: int,
    max_epochs: int,
    patience: int,
) -> dict:
    import torch

    train_indices, validation_indices = _split(len(parameters), seed)
    x_scaler = StandardScaler().fit(parameters[train_indices])
    y_scaler = StandardScaler().fit(responses[train_indices])
    x_train = x_scaler.transform(parameters[train_indices])
    y_train = y_scaler.transform(responses[train_indices])
    x_validation = x_scaler.transform(parameters[validation_indices])
    y_validation = y_scaler.transform(responses[validation_indices])
    torch.manual_seed(seed)
    model = _build_network(config, parameters.shape[1], *pressure_shape)
    tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
    torch.manual_seed(seed)
    started = time.perf_counter()
    history, best_epoch = gw._torch_training_loop(
        model,
        tensor(x_train),
        tensor(y_train),
        tensor(x_validation),
        tensor(y_validation),
        max_epochs=max_epochs,
        patience=patience,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    training_seconds = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        validation_scaled = model(tensor(x_validation)).cpu().numpy()
        external_scaled = model(tensor(x_scaler.transform(external_parameters))).cpu().numpy()
    validation_nrmse = float(np.sqrt(np.mean((validation_scaled - y_validation) ** 2)))
    external_true_scaled = y_scaler.transform(external_responses)
    external_nrmse = float(np.sqrt(np.mean((external_scaled - external_true_scaled) ** 2)))
    external_prediction = y_scaler.inverse_transform(external_scaled)
    pressure_size = int(np.prod(pressure_shape))
    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "config": config,
        "history": history,
        "best_epoch": best_epoch,
        "validation_nrmse": validation_nrmse,
        "external_nrmse": external_nrmse,
        "external_pressure_nrmse": float(np.sqrt(np.mean((external_scaled[:, :pressure_size] - external_true_scaled[:, :pressure_size]) ** 2))),
        "external_logvelocity_nrmse": float(np.sqrt(np.mean((external_scaled[:, pressure_size:] - external_true_scaled[:, pressure_size:]) ** 2))),
        "external_prediction": external_prediction,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "training_seconds": float(training_seconds),
    }


def _predict(run: dict, parameters: np.ndarray) -> np.ndarray:
    import torch

    values = run["x_scaler"].transform(np.asarray(parameters, dtype=float).reshape(1, -1))
    run["model"].eval()
    with torch.no_grad():
        scaled = run["model"](torch.as_tensor(values, dtype=torch.float32)).cpu().numpy()
    return run["y_scaler"].inverse_transform(scaled)[0]


def _surrogate_inverse(run: dict, observations: dict, label: str, maxiter: int = 80) -> dict:
    pressure_size = int(np.prod(observations["pressure"].shape))
    history: list[dict[str, float]] = []
    evaluations: list[float] = []

    def objective(parameters: np.ndarray) -> float:
        response = _predict(run, parameters)
        pressure = response[:pressure_size].reshape(observations["pressure"].shape)
        velocity = 10.0 ** response[pressure_size:].reshape(observations["velocity"].shape)
        value = gw.normalized_misfit(pressure, velocity, observations)
        evaluations.append(value)
        return value

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        history.append(
            {
                "iteration": len(history) + 1,
                "true_best_objective": float(min(evaluations)),
                "evaluations_so_far": len(evaluations),
            }
        )
        return False

    result = differential_evolution(
        objective,
        gw.PARAMETER_BOUNDS,
        maxiter=maxiter,
        popsize=5,
        strategy="best1bin",
        seed=gw.SEED + 911,
        mutation=(0.5, 1.0),
        recombination=0.7,
        tol=1.0e-7,
        polish=False,
        callback=callback,
        updating="immediate",
        workers=1,
    )
    permeability_map, porosity_map = gw.material_properties_from_parameters(result.x)
    verification = gw.run_groundwater_borehole_model(
        f"forward_{label}_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=False,
    )
    return {
        "parameters": np.asarray(result.x, dtype=float),
        "surrogate_objective": float(result.fun),
        "ogs_objective": gw.normalized_misfit(verification["pressure"], verification["velocity"], observations),
        "surrogate_evaluations": int(result.nfev),
        "history": history,
    }


def _ridge_metrics(parameters, responses, external_parameters, external_responses, count):
    x_scaler = StandardScaler().fit(parameters[:count])
    y_scaler = StandardScaler().fit(responses[:count])
    model = Ridge(alpha=1.0).fit(x_scaler.transform(parameters[:count]), y_scaler.transform(responses[:count]))
    prediction = model.predict(x_scaler.transform(external_parameters))
    truth = y_scaler.transform(external_responses)
    pressure_size = external_responses.shape[1] // 2
    return {
        "external_nrmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "external_pressure_nrmse": float(np.sqrt(np.mean((prediction[:, :pressure_size] - truth[:, :pressure_size]) ** 2))),
        "external_logvelocity_nrmse": float(np.sqrt(np.mean((prediction[:, pressure_size:] - truth[:, pressure_size:]) ** 2))),
    }


def _plot_sample_size(frame: pd.DataFrame, inversion: pd.DataFrame, economical_count: int):
    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True)
    for method, color, marker in [("MLP", "#4C78A8", "o"), ("Ridge", "#777777", "s")]:
        subset = frame[frame["method"] == method]
        grouped = subset.groupby("sample_count")["external_nrmse"].agg(["mean", "std"])
        axes[0].errorbar(grouped.index, grouped["mean"], yerr=grouped["std"].fillna(0), marker=marker, capsize=3, color=color, label=method)
    axes[0].axvline(economical_count, color="#B22222", linestyle="--", linewidth=0.9, label=f"20% rule: N={economical_count}")
    axes[0].set(xlabel="Training simulations", ylabel="External response NRMSE", title="(a) Forward sample-size effect")
    axes[0].legend()
    axes[0].grid(True)
    mlp = frame[frame["method"] == "MLP"]
    grouped_p = mlp.groupby("sample_count")[["external_pressure_nrmse", "external_logvelocity_nrmse"]].mean()
    axes[1].plot(grouped_p.index, grouped_p["external_pressure_nrmse"], "o-", label="Pressure")
    axes[1].plot(grouped_p.index, grouped_p["external_logvelocity_nrmse"], "s-", label="Log velocity")
    axes[1].set(xlabel="Training simulations", ylabel="External NRMSE", title="(b) Response components")
    axes[1].legend()
    axes[1].grid(True)
    axes[2].plot(inversion["sample_count"], inversion["ogs_objective"], "o-", color="#59A14F")
    axes[2].set_yscale("log")
    axes[2].set(xlabel="Training simulations", ylabel="OGS-verified objective", title="(c) Inversion after training")
    axes[2].grid(True, which="both")
    return gw.save_figure(fig, "10a_forward_sample_size_effect")


def _plot_architecture(frame: pd.DataFrame, inversion: pd.DataFrame):
    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    order = ["Ridge", "MLP", "CNN1D", "GRU", "Transformer"]
    means = [frame[frame["method"] == name]["external_nrmse"].mean() for name in order]
    stds = [frame[frame["method"] == name]["external_nrmse"].std() for name in order]
    axes[0].bar(
        order,
        means,
        yerr=np.nan_to_num(stds),
        capsize=3,
        color=["#777777", "#4C78A8", "#F58518", "#59A14F", "#B279A2"],
    )
    axes[0].set(ylabel="External response NRMSE", title="(a) Forward architecture accuracy")
    axes[0].grid(True, axis="y")
    architecture_colors = {
        "MLP": "#4C78A8",
        "CNN1D": "#F58518",
        "GRU": "#59A14F",
        "Transformer": "#B279A2",
    }
    axes[1].bar(
        inversion["method"],
        inversion["ogs_objective"],
        color=[architecture_colors[name] for name in inversion["method"]],
    )
    axes[1].set_yscale("log")
    axes[1].set(ylabel="OGS-verified inversion objective", title="(b) Architecture-to-inversion transfer")
    axes[1].grid(True, axis="y", which="both")
    return gw.save_figure(fig, "10b_forward_architecture_comparison")


def _plot_hpo(rungs: pd.DataFrame, comparison: pd.DataFrame, importance: pd.DataFrame):
    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0), constrained_layout=True)
    for budget, subset in rungs.groupby("epoch_budget"):
        axes[0].scatter(np.full(len(subset), budget), subset["validation_nrmse"], s=18, alpha=0.65)
    best = rungs.groupby("epoch_budget")["validation_nrmse"].min()
    axes[0].plot(best.index, best.values, "k-o", label="Best")
    axes[0].set(xlabel="Epoch budget", ylabel="Validation NRMSE", title="(a) Successive halving")
    axes[0].grid(True)
    groups = [comparison[comparison["configuration"] == name]["external_nrmse"] for name in ["Baseline", "Tuned"]]
    box = axes[1].boxplot(groups, tick_labels=["Baseline", "Tuned"], patch_artist=True, showmeans=True)
    for box_patch, color in zip(box["boxes"], ["#9ECAE1", "#F28E2B"]):
        box_patch.set_facecolor(color)
    axes[1].set(ylabel="External response NRMSE", title="(b) HPO generalization")
    axes[1].grid(True, axis="y")
    ordered = importance.sort_values("importance")
    axes[2].barh(ordered["hyperparameter"], ordered["importance"], color="#59A14F")
    axes[2].set(xlabel="RF importance", title="(c) Hyperparameter influence")
    axes[2].grid(True, axis="x")
    return gw.save_figure(fig, "10c_forward_hyperparameter_optimization")


def run_forward_surrogate_experiments(
    observations: dict,
    sample_sizes: Sequence[int] = (16, 32, 64, 128, 256),
    seeds: Sequence[int] = (11, 23, 37),
    force: bool = False,
) -> dict:
    summary_file = gw.RESULTS_DIR / "forward_surrogate_supplementary_summary.json"
    if summary_file.exists() and not force:
        cached = json.loads(summary_file.read_text(encoding="utf-8"))
        if (
            "Transformer" in cached.get("architecture_mean_external_nrmse", {})
            and max(cached.get("sample_sizes", [0])) >= max(sample_sizes)
        ):
            return cached
    training = gw.load_saved_simulation_dataset()
    external = inverse_experiments.load_external_test_dataset()
    parameters = training["parameters"]
    responses = training["response_features"]
    external_parameters = external["parameters"]
    external_responses = external["response_features"]
    pressure_shape = training["pressure_shape"]
    baseline = ForwardConfig()

    sample_records: list[dict[str, Any]] = []
    sample_best: dict[int, dict] = {}
    for count in sample_sizes:
        ridge = _ridge_metrics(parameters, responses, external_parameters, external_responses, count)
        sample_records.append({"method": "Ridge", "sample_count": count, "seed": -1, **ridge})
        for seed in seeds:
            run = _fit(parameters[:count], responses[:count], external_parameters, external_responses, pressure_shape, baseline, gw.SEED + seed, 700, 90)
            sample_records.append({
                "method": "MLP", "sample_count": count, "seed": seed,
                "external_nrmse": run["external_nrmse"],
                "external_pressure_nrmse": run["external_pressure_nrmse"],
                "external_logvelocity_nrmse": run["external_logvelocity_nrmse"],
                "validation_nrmse": run["validation_nrmse"],
                "training_seconds": run["training_seconds"], "best_epoch": run["best_epoch"],
            })
            if count not in sample_best or run["validation_nrmse"] < sample_best[count]["validation_nrmse"]:
                sample_best[count] = run
    sample_frame = pd.DataFrame(sample_records)
    sample_frame.to_csv(gw.RESULTS_DIR / "forward_sample_size_results.csv", index=False, encoding="utf-8-sig")
    means = sample_frame[sample_frame["method"] == "MLP"].groupby("sample_count")["external_nrmse"].mean()
    best_error = float(means.min())
    economical_count = int(min(means[means <= 1.20 * best_error].index))
    sample_inversions: list[dict[str, Any]] = []
    for count in sample_sizes:
        inverse = _surrogate_inverse(sample_best[count], observations, f"sample_{count}", maxiter=60)
        sample_inversions.append({
            "sample_count": count,
            "external_nrmse_mean": float(means.loc[count]),
            "surrogate_objective": inverse["surrogate_objective"],
            "ogs_objective": inverse["ogs_objective"],
            "ogs_budget": count + 1,
            **gw.parameter_record(inverse["parameters"]),
        })
    sample_inversion_frame = pd.DataFrame(sample_inversions)
    sample_inversion_frame.to_csv(gw.RESULTS_DIR / "forward_sample_size_inversion.csv", index=False, encoding="utf-8-sig")
    _plot_sample_size(sample_frame, sample_inversion_frame, economical_count)

    architecture_configs = {
        "MLP": baseline,
        "CNN1D": ForwardConfig(architecture="CNN1D", width=64, depth=2),
        "GRU": ForwardConfig(architecture="GRU", width=64, depth=2),
        "Transformer": ForwardConfig(
            architecture="Transformer", width=64, depth=2, dropout=0.10
        ),
    }
    architecture_records: list[dict[str, Any]] = []
    architecture_best: dict[str, dict] = {}
    for name, config in architecture_configs.items():
        for seed in seeds:
            run = _fit(parameters, responses, external_parameters, external_responses, pressure_shape, config, gw.SEED + 100 + seed, 850, 110)
            architecture_records.append({
                "method": name, "seed": seed, "external_nrmse": run["external_nrmse"],
                "external_pressure_nrmse": run["external_pressure_nrmse"],
                "external_logvelocity_nrmse": run["external_logvelocity_nrmse"],
                "validation_nrmse": run["validation_nrmse"], "parameter_count": run["parameter_count"],
                "training_seconds": run["training_seconds"],
            })
            if name not in architecture_best or run["validation_nrmse"] < architecture_best[name]["validation_nrmse"]:
                architecture_best[name] = run
    ridge_full = _ridge_metrics(parameters, responses, external_parameters, external_responses, len(parameters))
    architecture_records.append({"method": "Ridge", "seed": -1, **ridge_full, "parameter_count": parameters.shape[1] * responses.shape[1] + responses.shape[1], "training_seconds": 0.0})
    architecture_frame = pd.DataFrame(architecture_records)
    architecture_frame.to_csv(gw.RESULTS_DIR / "forward_architecture_results.csv", index=False, encoding="utf-8-sig")
    architecture_inversions: list[dict[str, Any]] = []
    for name, run in architecture_best.items():
        inverse = _surrogate_inverse(run, observations, f"architecture_{name.lower()}", maxiter=60)
        architecture_inversions.append({"method": name, "ogs_objective": inverse["ogs_objective"], "surrogate_objective": inverse["surrogate_objective"]})
    architecture_inversion_frame = pd.DataFrame(architecture_inversions)
    architecture_inversion_frame.to_csv(gw.RESULTS_DIR / "forward_architecture_inversion.csv", index=False, encoding="utf-8-sig")
    _plot_architecture(architecture_frame, architecture_inversion_frame)

    rng = np.random.default_rng(gw.SEED + 1303)
    configs = [ForwardConfig(
        width=int(rng.choice([64, 96, 128, 160, 192])),
        depth=int(rng.choice([2, 3, 4])),
        dropout=float(rng.choice([0.0, 0.05, 0.10, 0.20])),
        learning_rate=float(10 ** rng.uniform(-4.0, -2.4)),
        weight_decay=float(10 ** rng.uniform(-6.0, -3.0)),
        activation=str(rng.choice(["GELU", "ReLU", "SiLU"])),
    ) for _ in range(18)]
    survivors = list(range(len(configs)))
    hpo_records: list[dict[str, Any]] = []
    last_runs: dict[int, dict] = {}
    for rung, budget in enumerate([80, 240, 700], start=1):
        scored: list[tuple[float, int]] = []
        for config_id in survivors:
            run = _fit(parameters, responses, external_parameters, external_responses, pressure_shape, configs[config_id], gw.SEED + 1500 + config_id, budget, budget + 1)
            last_runs[config_id] = run
            hpo_records.append({"rung": rung, "epoch_budget": budget, "configuration_id": config_id, "validation_nrmse": run["validation_nrmse"], **configs[config_id].__dict__, "training_seconds": run["training_seconds"]})
            scored.append((run["validation_nrmse"], config_id))
        survivors = [item[1] for item in sorted(scored)[: (1 if rung == 3 else max(1, math.ceil(len(scored) / 3)))]]
    best_id = survivors[0]
    tuned_config = configs[best_id]
    hpo_frame = pd.DataFrame(hpo_records)
    hpo_frame.to_csv(gw.RESULTS_DIR / "forward_hpo_rungs.csv", index=False, encoding="utf-8-sig")
    comparison_records: list[dict[str, Any]] = []
    tuned_best = None
    for config_name, config in [("Baseline", baseline), ("Tuned", tuned_config)]:
        for seed in seeds:
            run = _fit(parameters, responses, external_parameters, external_responses, pressure_shape, config, gw.SEED + 1700 + seed, 900, 120)
            comparison_records.append({"configuration": config_name, "seed": seed, "external_nrmse": run["external_nrmse"], "validation_nrmse": run["validation_nrmse"], "training_seconds": run["training_seconds"]})
            if config_name == "Tuned" and (tuned_best is None or run["validation_nrmse"] < tuned_best["validation_nrmse"]):
                tuned_best = run
    comparison_frame = pd.DataFrame(comparison_records)
    comparison_frame.to_csv(gw.RESULTS_DIR / "forward_hpo_baseline_vs_tuned.csv", index=False, encoding="utf-8-sig")
    first_rung = hpo_frame[hpo_frame["rung"] == 1]
    encoded = pd.get_dummies(first_rung[["width", "depth", "dropout", "learning_rate", "weight_decay", "activation"]], columns=["activation"], dtype=float)
    forest = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=gw.SEED).fit(encoded, first_rung["validation_nrmse"])
    grouped_importance = {key: 0.0 for key in ["width", "depth", "dropout", "learning_rate", "weight_decay", "activation"]}
    for column, value in zip(encoded.columns, forest.feature_importances_):
        grouped_importance["activation" if column.startswith("activation_") else column] += float(value)
    importance_frame = pd.DataFrame({"hyperparameter": list(grouped_importance), "importance": list(grouped_importance.values())})
    importance_frame.to_csv(gw.RESULTS_DIR / "forward_hpo_feature_importance.csv", index=False, encoding="utf-8-sig")
    _plot_hpo(hpo_frame, comparison_frame, importance_frame)
    assert tuned_best is not None
    tuned_inverse = _surrogate_inverse(tuned_best, observations, "hpo_tuned", maxiter=80)

    summary = {
        "parameterization_version": gw.PARAMETERIZATION_VERSION,
        "sample_sizes": list(sample_sizes),
        "replicate_seeds": list(seeds),
        "sample_size_mean_external_nrmse": {str(index): float(value) for index, value in means.items()},
        "minimum_external_nrmse": best_error,
        "cost_effective_sample_count_20pct_rule": economical_count,
        "architecture_mean_external_nrmse": {name: float(architecture_frame[architecture_frame["method"] == name]["external_nrmse"].mean()) for name in ["Ridge", "MLP", "CNN1D", "GRU", "Transformer"]},
        "hpo_method": "random search with successive halving",
        "hpo_best_configuration_id": int(best_id),
        "hpo_best_configuration": tuned_config.__dict__,
        "baseline_external_nrmse_mean": float(comparison_frame[comparison_frame["configuration"] == "Baseline"]["external_nrmse"].mean()),
        "tuned_external_nrmse_mean": float(comparison_frame[comparison_frame["configuration"] == "Tuned"]["external_nrmse"].mean()),
        "tuned_ogs_objective": float(tuned_inverse["ogs_objective"]),
        "tuned_parameters": tuned_inverse["parameters"].tolist(),
        "selection_guard": "independent 32-point Sobol set was not used for training or selection",
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_method_cost_accuracy_comparison() -> dict:
    direct = json.loads((gw.RESULTS_DIR / "direct_de_summary.json").read_text(encoding="utf-8"))
    inverse_base = json.loads((gw.RESULTS_DIR / "deep_inverse_summary.json").read_text(encoding="utf-8"))
    inverse = json.loads((gw.RESULTS_DIR / "deep_learning_supplementary_summary.json").read_text(encoding="utf-8"))
    surrogate_base = json.loads((gw.RESULTS_DIR / "surrogate_de_summary.json").read_text(encoding="utf-8"))
    forward = json.loads((gw.RESULTS_DIR / "forward_surrogate_supplementary_summary.json").read_text(encoding="utf-8"))
    forward_sizes = pd.read_csv(gw.RESULTS_DIR / "forward_sample_size_inversion.csv")
    inverse_architecture = pd.read_csv(gw.RESULTS_DIR / "deep_architecture_ogs_verification.csv")
    forward_architecture = pd.read_csv(gw.RESULTS_DIR / "forward_architecture_inversion.csv")
    active_file = gw.RESULTS_DIR / "active_forward_summary.json"
    active = json.loads(active_file.read_text(encoding="utf-8")) if active_file.exists() else None

    inverse_candidates = [
        ("Baseline MLP", float(inverse_base["verification_objective"])),
        ("Tuned MLP", float(inverse["tuned_ogs_verification_objective"])),
    ] + [
        (f"Architecture {row.method}", float(row.ogs_objective))
        for _, row in inverse_architecture.iterrows()
    ]
    forward_candidates = [
        ("Baseline MLP surrogate", float(surrogate_base["objective_ogs_verification"])),
        ("Tuned MLP surrogate", float(forward["tuned_ogs_objective"])),
    ] + [
        (f"Architecture {row.method}", float(row.ogs_objective))
        for _, row in forward_architecture.iterrows()
    ]
    if active is not None:
        forward_candidates.append(
            ("Target-conditioned active forward surrogate", float(active["final_ogs_objective"]))
        )
    inverse_variant, inverse_objective = min(inverse_candidates, key=lambda item: item[1])
    forward_variant, forward_objective = min(forward_candidates, key=lambda item: item[1])
    forward_training_samples = int(active["global_sobol_ogs_runs"]) if active is not None else int(max(forward_sizes["sample_count"]))
    forward_budget = int(active["total_ogs_budget"]) if active is not None else forward_training_samples + 1
    inverse_training_samples = int(max(inverse.get("training_sample_sizes", [max(forward_sizes["sample_count"])])))
    rows = [
        {"method": "Direct OGS-DE", "selected_variant": "accuracy-matched true-OGS stopping budget", "training_samples": 0, "ogs_budget": int(direct["true_ogs_objective_evaluations"]), "ogs_objective": float(direct["objective"])},
        {"method": "Inverse deep network", "selected_variant": inverse_variant, "training_samples": inverse_training_samples, "ogs_budget": inverse_training_samples + 1, "ogs_objective": inverse_objective},
        {"method": "Forward surrogate-DE", "selected_variant": forward_variant, "training_samples": forward_training_samples, "ogs_budget": forward_budget, "ogs_objective": forward_objective},
    ]
    frame = pd.DataFrame(rows)
    best_method = str(frame.loc[frame["ogs_objective"].idxmin(), "method"])
    best_objective = float(frame["ogs_objective"].min())
    acceptable_limit = max(1.25 * best_objective, 1.0e-4)
    acceptable = frame[frame["ogs_objective"] <= acceptable_limit]
    cost_method = str(acceptable.loc[acceptable["ogs_budget"].idxmin(), "method"] if len(acceptable) else best_method)
    frame["within_accuracy_guard"] = frame["ogs_objective"] <= acceptable_limit
    frame.to_csv(gw.RESULTS_DIR / "method_cost_accuracy_comparison.csv", index=False, encoding="utf-8-sig")

    direct_trace = pd.read_csv(gw.RESULTS_DIR / "direct_de_evaluations.csv")
    direct_trace = direct_trace.loc[direct_trace["status"].eq("ok")].sort_values("evaluation")
    matched_hits = direct_trace.loc[direct_trace["objective"] <= forward_objective]
    if matched_hits.empty:
        matched_evaluations = None
        matched_objective = None
    else:
        matched_row = matched_hits.iloc[0]
        matched_evaluations = int(matched_row["evaluation"])
        matched_objective = float(matched_row["objective"])

    gw.set_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    colors = ["#4C78A8", "#E45756", "#59A14F"]
    axes[0].bar(frame["method"], frame["ogs_objective"], color=colors)
    axes[0].set_yscale("log")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].set(ylabel="OGS-verified objective", title="(a) Three-method accuracy")
    axes[0].grid(True, axis="y", which="both")
    axes[1].scatter(frame["ogs_budget"], frame["ogs_objective"], s=55, c=colors)
    for _, row in frame.iterrows():
        is_direct = row["method"] == "Direct OGS-DE"
        axes[1].annotate(
            row["method"],
            (row["ogs_budget"], row["ogs_objective"]),
            xytext=((-5 if is_direct else 4), 5),
            textcoords="offset points",
            fontsize=6.5,
            ha=("right" if is_direct else "left"),
        )
    axes[1].axhline(forward_objective, color="#59A14F", linestyle=":", linewidth=0.9)
    if matched_evaluations is not None and matched_objective is not None:
        axes[1].scatter(
            [matched_evaluations],
            [matched_objective],
            marker="X",
            s=62,
            facecolor="#F2CF5B",
            edgecolor="#333333",
            linewidth=0.7,
            zorder=4,
        )
        axes[1].annotate(
            f"First direct hit: {matched_evaluations} OGS runs",
            (matched_evaluations, matched_objective),
            xytext=(-12, -14),
            textcoords="offset points",
            fontsize=6.5,
            ha="right",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.6},
        )
    else:
        axes[1].annotate(
            f"Direct did not reach the surrogate threshold\nwithin {int(direct['nfev'])} objective runs",
            (int(direct["nfev"]) + 1, float(direct["objective"])),
            xytext=(-124, 18),
            textcoords="offset points",
            fontsize=6.5,
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.6},
        )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(
        max(1.0, float(frame["ogs_budget"].min()) * 0.72),
        float(frame["ogs_budget"].max()) * 2.25,
    )
    axes[1].margins(y=0.18)
    axes[1].set(xlabel="True OGS evaluations", ylabel="OGS-verified objective", title="(b) Accuracy-cost plane")
    axes[1].grid(True, which="both")
    gw.save_figure(fig, "13_method_accuracy_cost_comparison")
    summary = {
        "best_accuracy_method": best_method,
        "best_objective": best_objective,
        "method_accuracy_guard": f"J <= max(1.25*J_best, 1e-4) = {acceptable_limit:.8g}",
        "cost_effective_method": cost_method,
        "selected_variants": {
            str(row.method): str(row.selected_variant) for _, row in frame.iterrows()
        },
        "inverse_candidate_ogs_objectives": {name: value for name, value in inverse_candidates},
        "forward_candidate_ogs_objectives": {name: value for name, value in forward_candidates},
        "forward_cost_effective_sample_count_20pct_rule": int(forward["cost_effective_sample_count_20pct_rule"]),
        "forward_sample_count_rationale": "smallest N with mean external response NRMSE no more than 20% above the best sample-size setting",
        "forward_sample_results": forward_sizes[["sample_count", "external_nrmse_mean", "ogs_objective", "ogs_budget"]].to_dict(orient="records"),
        "matched_accuracy": {
            "threshold_best_forward_surrogate_ogs_objective": forward_objective,
            "direct_first_raw_evaluation": matched_evaluations,
            "direct_objective_at_first_hit": matched_objective,
            "direct_reached_threshold": matched_evaluations is not None,
            "direct_accuracy_matched_true_ogs_evaluations": int(direct["true_ogs_objective_evaluations"]),
            "direct_persisted_trace_evaluations": int(direct["persisted_trace_evaluations"]),
        },
    }
    (gw.RESULTS_DIR / "cost_effectiveness_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
