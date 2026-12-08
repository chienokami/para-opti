"""Controlled supplementary experiments for the 14-parameter inverse model.

The external Sobol set is never used for training, early stopping, architecture
choice, or hyperparameter selection.  It is reserved for the final accuracy
figures so that sample-size, architecture, and tuning effects remain separable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import groundwater_workflow as gw


EXTERNAL_DIR = gw.RESULTS_DIR / "external_test_dataset"


def _inverse_features(response_features: np.ndarray, pressure_shape: tuple[int, int]) -> np.ndarray:
    pressure_size = int(np.prod(pressure_shape))
    target_count, time_count = pressure_shape
    pressure = response_features[:, :pressure_size].reshape(
        len(response_features), target_count, time_count
    )[:, :, 1:]
    log_velocity = response_features[:, pressure_size:].reshape(
        len(response_features), target_count, time_count
    )[:, :, 1:]
    return np.concatenate(
        [pressure.reshape(len(response_features), -1), log_velocity.reshape(len(response_features), -1)],
        axis=1,
    )


def generate_external_test_dataset(
    observations: dict,
    exponent: int = 5,
    force: bool = False,
) -> dict:
    """Generate an independent scrambled-Sobol OGS test set."""
    gw.ensure_directories()
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    aggregate_file = gw.RESULTS_DIR / "external_sobol_test_dataset.npz"
    manifest_file = gw.RESULTS_DIR / "external_sobol_test_manifest.csv"
    sample_count = 2**exponent
    sampler = qmc.Sobol(
        d=len(gw.PARAMETER_BOUNDS), scramble=True, seed=gw.SEED + 101
    )
    unit_design = sampler.random_base2(m=exponent)
    lower = np.asarray([bound[0] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    upper = np.asarray([bound[1] for bound in gw.PARAMETER_BOUNDS], dtype=float)
    design = qmc.scale(unit_design, lower, upper)

    parameters: list[np.ndarray] = []
    responses: list[np.ndarray] = []
    manifest: list[dict[str, Any]] = []
    for sample_index, parameters_i in enumerate(design):
        sample_file = EXTERNAL_DIR / f"external_{sample_index:04d}.npz"
        pressure = velocity = None
        elapsed = np.nan
        status = "pending"
        if sample_file.exists() and not force:
            saved = np.load(sample_file, allow_pickle=True)
            saved_parameters = saved["parameters"] if "parameters" in saved else saved["log_parameters"]
            if saved_parameters.shape == parameters_i.shape and np.allclose(saved_parameters, parameters_i):
                pressure = saved["pressure"]
                velocity = saved["velocity"]
                elapsed = float(saved["elapsed_seconds"])
                status = "reused"
        if pressure is None or velocity is None:
            try:
                permeability_map, porosity_map = gw.material_properties_from_parameters(parameters_i)
                simulation = gw.run_groundwater_borehole_model(
                    f"external_{sample_index:04d}",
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
                    parameters=parameters_i,
                    log_parameters=parameters_i[: len(gw.OPTIMIZED_MATERIALS)],
                    porosities=parameters_i[len(gw.OPTIMIZED_MATERIALS) :],
                    pressure=pressure,
                    velocity=velocity,
                    elapsed_seconds=elapsed,
                )
                status = "simulated"
            except Exception as error:
                manifest.append(
                    {
                        "sample": sample_index,
                        "status": f"failed: {type(error).__name__}: {error}",
                        "elapsed_seconds": np.nan,
                    }
                )
                pd.DataFrame(manifest).to_csv(manifest_file, index=False, encoding="utf-8-sig")
                continue
        parameters.append(np.asarray(parameters_i, dtype=float))
        responses.append(gw.result_feature_vector({"pressure": pressure, "velocity": velocity}))
        record: dict[str, Any] = {
            "sample": sample_index,
            "status": status,
            "elapsed_seconds": elapsed,
            "sample_file": str(sample_file.relative_to(gw.BASE_DIR)),
        }
        record.update(
            {
                name: float(value)
                for name, value in zip(gw.PARAMETER_NAMES, parameters_i)
            }
        )
        manifest.append(record)
        pd.DataFrame(manifest).to_csv(manifest_file, index=False, encoding="utf-8-sig")

    if len(parameters) != sample_count:
        raise RuntimeError(f"外部测试集仅完成 {len(parameters)}/{sample_count} 个样本")
    parameter_array = np.asarray(parameters, dtype=float)
    response_array = np.asarray(responses, dtype=float)
    np.savez_compressed(
        aggregate_file,
        parameters=parameter_array,
        log_parameters=parameter_array[:, : len(gw.OPTIMIZED_MATERIALS)],
        porosities=parameter_array[:, len(gw.OPTIMIZED_MATERIALS) :],
        response_features=response_array,
        pressure_shape=np.asarray(observations["pressure"].shape, dtype=int),
        parameter_names=np.asarray(gw.PARAMETER_NAMES, dtype=str),
        sampling_method="independent scrambled Sobol sequence",
        random_seed=gw.SEED + 101,
    )
    return {
        "parameters": parameter_array,
        "log_parameters": parameter_array[:, : len(gw.OPTIMIZED_MATERIALS)],
        "porosities": parameter_array[:, len(gw.OPTIMIZED_MATERIALS) :],
        "response_features": response_array,
        "pressure_shape": tuple(observations["pressure"].shape),
    }


def load_external_test_dataset() -> dict:
    path = gw.RESULTS_DIR / "external_sobol_test_dataset.npz"
    loaded = np.load(path, allow_pickle=True)
    return {
        "parameters": loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"],
        "log_parameters": (loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"])[
            :, : len(gw.OPTIMIZED_MATERIALS)
        ],
        "porosities": (loaded["parameters"] if "parameters" in loaded else loaded["log_parameters"])[
            :, len(gw.OPTIMIZED_MATERIALS) :
        ],
        "response_features": loaded["response_features"],
        "pressure_shape": tuple(loaded["pressure_shape"].astype(int)),
    }


@dataclass(frozen=True)
class NetworkConfig:
    architecture: str = "MLP"
    width: int = 96
    depth: int = 3
    dropout: float = 0.05
    learning_rate: float = 1.0e-3
    weight_decay: float = 5.0e-4
    activation: str = "GELU"


def _activation(name: str):
    import torch.nn as nn

    return {"GELU": nn.GELU, "ReLU": nn.ReLU, "SiLU": nn.SiLU}[name]()


def _build_network(config: NetworkConfig, layer_count: int, time_count: int, output_count: int):
    import torch
    import torch.nn as nn

    layer_count = int(layer_count)
    time_count = int(time_count)
    output_count = int(output_count)
    input_count = layer_count * time_count
    if config.architecture == "MLP":
        modules: list[nn.Module] = []
        previous = input_count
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
        modules.append(nn.Linear(previous, output_count))
        return nn.Sequential(*modules)

    if config.architecture == "CNN1D":
        class CNNInverse(nn.Module):
            def __init__(self):
                super().__init__()
                channels = max(24, config.width // 2)
                self.features = nn.Sequential(
                    nn.Conv1d(layer_count, channels, kernel_size=3, padding=1),
                    _activation(config.activation),
                    nn.Dropout(config.dropout),
                    nn.Conv1d(channels, config.width, kernel_size=3, padding=1),
                    _activation(config.activation),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.output = nn.Linear(config.width, output_count)

            def forward(self, values):
                series = values.reshape(-1, layer_count, time_count)
                return self.output(self.features(series).squeeze(-1))

        return CNNInverse()

    if config.architecture == "GRU":
        class GRUInverse(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(
                    input_size=layer_count,
                    hidden_size=config.width,
                    num_layers=max(1, min(config.depth, 2)),
                    dropout=config.dropout if config.depth > 1 else 0.0,
                    batch_first=True,
                )
                self.output = nn.Linear(config.width, output_count)

            def forward(self, values):
                series = values.reshape(-1, layer_count, time_count).transpose(1, 2)
                encoded, _ = self.gru(series)
                return self.output(encoded[:, -1, :])

        return GRUInverse()

    if config.architecture == "Transformer":
        class TransformerInverse(nn.Module):
            def __init__(self):
                super().__init__()
                head_count = 4 if config.width % 4 == 0 else 2
                self.embedding = nn.Linear(layer_count, config.width)
                self.position = nn.Parameter(
                    torch.zeros(1, time_count, config.width)
                )
                nn.init.trunc_normal_(self.position, std=0.02)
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
                self.norm = nn.LayerNorm(config.width)
                self.output = nn.Linear(config.width, output_count)

            def forward(self, values):
                series = values.reshape(-1, layer_count, time_count).transpose(1, 2)
                encoded = self.encoder(self.embedding(series) + self.position)
                return self.output(self.norm(encoded.mean(dim=1)))

        return TransformerInverse()
    raise ValueError(f"未知网络结构: {config.architecture}")


def _fit_network(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    pressure_shape: tuple[int, int],
    config: NetworkConfig,
    seed: int,
    max_epochs: int,
    patience: int,
) -> dict:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    x_scaler = StandardScaler().fit(train_features)
    y_scaler = StandardScaler().fit(train_labels)
    x_train = x_scaler.transform(train_features)
    y_train = y_scaler.transform(train_labels)
    x_validation = x_scaler.transform(validation_features)
    y_validation = y_scaler.transform(validation_labels)
    model = _build_network(
        config,
        layer_count=2 * pressure_shape[0],
        time_count=pressure_shape[1] - 1,
        output_count=train_labels.shape[1],
    )
    tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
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
        validation_prediction = y_scaler.inverse_transform(
            model(tensor(x_validation)).cpu().numpy()
        )
        test_prediction = y_scaler.inverse_transform(
            model(tensor(x_scaler.transform(test_features))).cpu().numpy()
        )
    validation_error = validation_prediction - validation_labels
    test_error = test_prediction - test_labels
    parameter_ranges = np.asarray(
        [high - low for low, high in gw.PARAMETER_BOUNDS], dtype=float
    )
    validation_nrmse = float(
        np.sqrt(np.mean((validation_error / parameter_ranges) ** 2))
    )
    test_nrmse = float(np.sqrt(np.mean((test_error / parameter_ranges) ** 2)))
    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "history": history,
        "best_epoch": best_epoch,
        "validation_rmse": validation_nrmse,
        "test_rmse": test_nrmse,
        "test_logk_rmse": float(np.sqrt(np.mean(test_error[:, :7] ** 2))),
        "test_porosity_rmse": float(np.sqrt(np.mean(test_error[:, 7:] ** 2))),
        "per_parameter_rmse": np.sqrt(np.mean(test_error**2, axis=0)),
        "test_prediction": test_prediction,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "training_seconds": float(training_seconds),
        "config": config,
    }


def _fit_conditional_gan(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    pressure_shape: tuple[int, int],
    config: NetworkConfig,
    seed: int,
    max_epochs: int,
    patience: int,
    noise_count: int = 8,
    adversarial_weight: float = 0.05,
) -> dict:
    """Fit a supervised conditional GAN for observation-to-parameter inversion.

    The generator predicts the fourteen standardized parameters from the
    standardized pressure-velocity feature vector and a low-dimensional latent
    perturbation.  The discriminator is conditioned on the same observation.
    A supervised MSE term anchors the small-data inverse problem, while the
    adversarial term penalizes parameter vectors that do not resemble the joint
    training distribution.  Validation and reporting use zero latent noise so
    every candidate remains deterministic and directly comparable with the
    other inverse regressors.
    """
    import copy
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    x_scaler = StandardScaler().fit(train_features)
    y_scaler = StandardScaler().fit(train_labels)
    x_train = x_scaler.transform(train_features)
    y_train = y_scaler.transform(train_labels)
    x_validation = x_scaler.transform(validation_features)
    y_validation = y_scaler.transform(validation_labels)
    input_count = x_train.shape[1]
    output_count = y_train.shape[1]

    class ConditionalGenerator(nn.Module):
        def __init__(self):
            super().__init__()
            self.noise_count = noise_count
            self.network = nn.Sequential(
                nn.Linear(input_count + noise_count, config.width),
                _activation(config.activation),
                nn.LayerNorm(config.width),
                nn.Dropout(config.dropout),
                nn.Linear(config.width, config.width),
                _activation(config.activation),
                nn.LayerNorm(config.width),
                nn.Dropout(config.dropout),
                nn.Linear(config.width, output_count),
            )

        def forward(self, values, noise=None):
            if noise is None:
                noise = torch.zeros(
                    (values.shape[0], self.noise_count),
                    dtype=values.dtype,
                    device=values.device,
                )
            return self.network(torch.cat([values, noise], dim=1))

    class ConditionalDiscriminator(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = max(48, config.width)
            self.network = nn.Sequential(
                nn.Linear(input_count + output_count, hidden),
                nn.LeakyReLU(0.2),
                nn.Dropout(config.dropout),
                nn.Linear(hidden, max(32, hidden // 2)),
                nn.LeakyReLU(0.2),
                nn.Linear(max(32, hidden // 2), 1),
            )

        def forward(self, values, parameters):
            return self.network(torch.cat([values, parameters], dim=1))

    tensor = lambda values: torch.as_tensor(values, dtype=torch.float32)
    x_train_tensor = tensor(x_train)
    y_train_tensor = tensor(y_train)
    x_validation_tensor = tensor(x_validation)
    generator = ConditionalGenerator()
    discriminator = ConditionalDiscriminator()
    generator_optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.5, 0.999),
    )
    discriminator_optimizer = torch.optim.AdamW(
        discriminator.parameters(),
        lr=0.5 * config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.5, 0.999),
    )
    adversarial_loss = nn.BCEWithLogitsLoss()
    supervised_loss = nn.MSELoss()
    parameter_ranges = np.asarray(
        [high - low for low, high in gw.PARAMETER_BOUNDS], dtype=float
    )
    batch_size = min(32, len(x_train_tensor))
    random = np.random.default_rng(seed)
    best_state = copy.deepcopy(generator.state_dict())
    best_validation = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        generator.train()
        discriminator.train()
        order = random.permutation(len(x_train_tensor))
        generator_losses: list[float] = []
        discriminator_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start : start + batch_size], dtype=torch.long)
            x_batch = x_train_tensor[indices]
            y_batch = y_train_tensor[indices]
            ones = torch.ones((len(indices), 1), dtype=torch.float32)
            zeros = torch.zeros((len(indices), 1), dtype=torch.float32)

            discriminator_optimizer.zero_grad()
            fake_detached = generator(
                x_batch, torch.randn((len(indices), noise_count), dtype=torch.float32)
            ).detach()
            d_loss = 0.5 * (
                adversarial_loss(discriminator(x_batch, y_batch), ones)
                + adversarial_loss(discriminator(x_batch, fake_detached), zeros)
            )
            d_loss.backward()
            discriminator_optimizer.step()

            generator_optimizer.zero_grad()
            fake = generator(
                x_batch, torch.randn((len(indices), noise_count), dtype=torch.float32)
            )
            g_loss = supervised_loss(fake, y_batch) + adversarial_weight * adversarial_loss(
                discriminator(x_batch, fake), ones
            )
            g_loss.backward()
            generator_optimizer.step()
            generator_losses.append(float(g_loss.detach()))
            discriminator_losses.append(float(d_loss.detach()))

        generator.eval()
        with torch.no_grad():
            validation_prediction = y_scaler.inverse_transform(
                generator(x_validation_tensor).cpu().numpy()
            )
        validation_nrmse = float(
            np.sqrt(
                np.mean(
                    ((validation_prediction - validation_labels) / parameter_ranges) ** 2
                )
            )
        )
        history.append(
            {
                "epoch": float(epoch),
                "generator_loss": float(np.mean(generator_losses)),
                "discriminator_loss": float(np.mean(discriminator_losses)),
                "validation_nrmse": validation_nrmse,
            }
        )
        if validation_nrmse < best_validation - 1.0e-6:
            best_validation = validation_nrmse
            best_state = copy.deepcopy(generator.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    training_seconds = time.perf_counter() - started
    generator.load_state_dict(best_state)
    generator.eval()
    with torch.no_grad():
        validation_prediction = y_scaler.inverse_transform(
            generator(x_validation_tensor).cpu().numpy()
        )
        test_prediction = y_scaler.inverse_transform(
            generator(tensor(x_scaler.transform(test_features))).cpu().numpy()
        )
    validation_error = validation_prediction - validation_labels
    test_error = test_prediction - test_labels
    validation_nrmse = float(
        np.sqrt(np.mean((validation_error / parameter_ranges) ** 2))
    )
    test_nrmse = float(np.sqrt(np.mean((test_error / parameter_ranges) ** 2)))
    return {
        "model": generator,
        "discriminator": discriminator,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "history": history,
        "best_epoch": best_epoch,
        "validation_rmse": validation_nrmse,
        "test_rmse": test_nrmse,
        "test_logk_rmse": float(np.sqrt(np.mean(test_error[:, :7] ** 2))),
        "test_porosity_rmse": float(np.sqrt(np.mean(test_error[:, 7:] ** 2))),
        "per_parameter_rmse": np.sqrt(np.mean(test_error**2, axis=0)),
        "test_prediction": test_prediction,
        "parameter_count": int(
            sum(parameter.numel() for parameter in generator.parameters())
            + sum(parameter.numel() for parameter in discriminator.parameters())
        ),
        "training_seconds": float(training_seconds),
        "config": config,
        "adversarial_weight": adversarial_weight,
        "noise_count": noise_count,
    }


def _split_prefix(count: int, seed: int, validation_fraction: float = 0.20):
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    validation_count = max(4, int(round(count * validation_fraction)))
    return order[validation_count:], order[:validation_count]


def _observation_feature(observations: dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(observations["pressure"])[:, 1:].reshape(1, -1),
            np.log10(
                np.clip(np.asarray(observations["velocity"])[:, 1:], 1.0e-30, None)
            ).reshape(1, -1),
        ],
        axis=1,
    )


def _predict_observation(run: dict, observations: dict) -> np.ndarray:
    import torch

    model = run["model"]
    model.eval()
    transformed = run["x_scaler"].transform(_observation_feature(observations))
    with torch.no_grad():
        scaled = model(torch.as_tensor(transformed, dtype=torch.float32)).cpu().numpy()
    prediction = run["y_scaler"].inverse_transform(scaled)[0]
    return np.clip(
        prediction,
        [bound[0] for bound in gw.PARAMETER_BOUNDS],
        [bound[1] for bound in gw.PARAMETER_BOUNDS],
    )


def _ridge_records(
    features: np.ndarray,
    labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    sample_sizes: Sequence[int],
) -> list[dict]:
    records: list[dict] = []
    for count in sample_sizes:
        x_scaler = StandardScaler().fit(features[:count])
        y_scaler = StandardScaler().fit(labels[:count])
        model = Ridge(alpha=1.0).fit(
            x_scaler.transform(features[:count]), y_scaler.transform(labels[:count])
        )
        prediction = y_scaler.inverse_transform(model.predict(x_scaler.transform(test_features)))
        error = prediction - test_labels
        record: dict[str, Any] = {
            "experiment": "sample_size",
            "method": "Ridge",
            "sample_count": count,
            "seed": -1,
            "macro_rmse_log10": float(np.sqrt(np.mean(error**2))),
            "macro_nrmse": float(
                np.sqrt(
                    np.mean(
                        (
                            error
                            / np.asarray(
                                [high - low for low, high in gw.PARAMETER_BOUNDS]
                            )
                        )
                        ** 2
                    )
                )
            ),
            "logk_rmse": float(np.sqrt(np.mean(error[:, :7] ** 2))),
            "porosity_rmse": float(np.sqrt(np.mean(error[:, 7:] ** 2))),
        }
        record.update(
            {
                f"rmse_{name}": float(value)
                for name, value in zip(gw.PARAMETER_NAMES, np.sqrt(np.mean(error**2, axis=0)))
            }
        )
        records.append(record)
    return records


def _plot_sample_size(records: pd.DataFrame) -> tuple[Path, Path]:
    gw.set_scientific_style()
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.15), constrained_layout=True)
    mlp = records[records["method"] == "MLP"]
    grouped = mlp.groupby("sample_count")["macro_nrmse"].agg(["mean", "std"])
    axes[0].errorbar(
        grouped.index,
        grouped["mean"],
        yerr=grouped["std"],
        marker="o",
        capsize=3,
        color="#1F77B4",
        label="MLP (mean ± SD, 5 seeds)",
    )
    ridge = records[records["method"] == "Ridge"].sort_values("sample_count")
    axes[0].plot(
        ridge["sample_count"], ridge["macro_nrmse"], "s--", color="#777777", label="Ridge"
    )
    axes[0].set(
        xlabel="Training simulations",
        ylabel="External-test normalized RMSE",
        title="(a) Sample-size effect",
        xticks=sorted(mlp["sample_count"].unique()),
    )
    axes[0].legend()
    axes[0].grid(True)

    largest_count = int(mlp["sample_count"].max())
    largest = mlp[mlp["sample_count"] == largest_count]
    means = [largest[f"rmse_log10K_{name}"].mean() for name in gw.OPTIMIZED_MATERIALS]
    standard = [largest[f"rmse_log10K_{name}"].std() for name in gw.OPTIMIZED_MATERIALS]
    x = np.arange(len(gw.OPTIMIZED_MATERIALS))
    axes[1].bar(x, means, yerr=standard, capsize=2.5, color=plt.cm.tab10.colors[:7])
    axes[1].set_xticks(x, [f"K{i + 1}" for i in range(7)])
    axes[1].set(
        ylabel=r"External-test RMSE of $\log_{10}K$",
        title=f"(b) Per-layer error at N = {largest_count}",
    )
    axes[1].grid(True, axis="y")
    phi_means = [largest[f"rmse_phi_{name}"].mean() for name in gw.OPTIMIZED_MATERIALS]
    phi_standard = [largest[f"rmse_phi_{name}"].std() for name in gw.OPTIMIZED_MATERIALS]
    axes[2].bar(x, phi_means, yerr=phi_standard, capsize=2.5, color=plt.cm.tab10.colors[:7])
    axes[2].set_xticks(x, [rf"$\phi_{i + 1}$" for i in range(7)])
    axes[2].set(ylabel="External-test porosity RMSE", title=f"(c) Porosity error at N = {largest_count}")
    axes[2].grid(True, axis="y")
    return gw.save_figure(figure, "07_sample_size_effect")


def _plot_architecture(records: pd.DataFrame, verification: pd.DataFrame) -> tuple[Path, Path]:
    gw.set_scientific_style()
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.15), constrained_layout=True)
    names = ["Ridge", "MLP", "CNN1D", "GRU", "Transformer", "cGAN"]
    colors = ["#777777", "#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    mean_values = []
    std_values = []
    for name in names:
        subset = records[records["method"] == name]["macro_nrmse"]
        mean_values.append(float(subset.mean()))
        std_values.append(float(subset.std()) if len(subset) > 1 else 0.0)
    axes[0].bar(names, mean_values, yerr=std_values, capsize=3, color=colors)
    axes[0].set(
        ylabel="External-test normalized RMSE",
        title="(a) Inverse-method accuracy",
    )
    axes[0].grid(True, axis="y")
    x = np.arange(len(gw.OPTIMIZED_MATERIALS))
    neural_methods = ["MLP", "CNN1D", "GRU", "Transformer", "cGAN"]
    for method, color, marker in zip(neural_methods, colors[1:], ["o", "s", "^", "D", "P"]):
        row = verification[verification["method"] == method].iloc[0]
        axes[1].plot(
            x,
            [row[f"estimated_log10K_{name}"] for name in gw.OPTIMIZED_MATERIALS],
            marker=marker,
            color=color,
            label=f"{method} (OGS J={row['ogs_objective']:.2g})",
        )
    axes[1].plot(x, [math.log10(gw.DEFAULT_PERMEABILITIES[n]) for n in gw.OPTIMIZED_MATERIALS], "k--", label="Truth")
    axes[1].set_xticks(x, [f"K{i + 1}" for i in range(7)])
    axes[1].set(
        ylabel=r"Estimated $\log_{10}K$",
        title="(b) OGS-verified synthetic inversion",
    )
    axes[1].legend(fontsize=6.5)
    axes[1].grid(True)
    for method, color, marker in zip(neural_methods, colors[1:], ["o", "s", "^", "D", "P"]):
        row = verification[verification["method"] == method].iloc[0]
        axes[2].plot(
            x,
            [row[f"estimated_phi_{name}"] for name in gw.OPTIMIZED_MATERIALS],
            marker=marker,
            color=color,
            label=method,
        )
    axes[2].plot(x, [gw.DEFAULT_POROSITIES[n] for n in gw.OPTIMIZED_MATERIALS], "k--", label="Truth")
    axes[2].set_xticks(x, [rf"$\phi_{i + 1}$" for i in range(7)])
    axes[2].set(ylabel="Estimated porosity", title="(c) OGS-verified porosity")
    axes[2].legend(fontsize=6.5)
    axes[2].grid(True)
    return gw.save_figure(figure, "08_architecture_comparison")


def _plot_hpo(rungs: pd.DataFrame, comparison: pd.DataFrame, importance: pd.DataFrame) -> tuple[Path, Path]:
    gw.set_scientific_style()
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for budget, subset in rungs.groupby("epoch_budget"):
        axes[0].scatter(
            np.full(len(subset), budget), subset["validation_rmse_log10"], s=18, alpha=0.7, label=f"{len(subset)} configs"
        )
    best = rungs.groupby("epoch_budget")["validation_rmse_log10"].min()
    axes[0].plot(best.index, best.values, "k-o", linewidth=1.0, label="Best")
    axes[0].set(xlabel="Epoch budget", ylabel="Inner-validation RMSE", title="(a) Successive halving")
    axes[0].legend(fontsize=6)
    axes[0].grid(True)

    groups = [comparison[comparison["configuration"] == name]["external_test_rmse_log10"] for name in ["Baseline", "Tuned"]]
    box = axes[1].boxplot(groups, labels=["Baseline", "Tuned"], patch_artist=True, showmeans=True)
    for patch, color in zip(box["boxes"], ["#9ECAE1", "#F28E2B"]):
        patch.set_facecolor(color)
    axes[1].set(ylabel="External-test RMSE", title="(b) Generalization (5 seeds)")
    axes[1].grid(True, axis="y")

    ordered = importance.sort_values("importance")
    axes[2].barh(ordered["hyperparameter"], ordered["importance"], color="#59A14F")
    axes[2].set(xlabel="RF importance", title="(c) Exploratory influence")
    axes[2].grid(True, axis="x")
    return gw.save_figure(figure, "09_hyperparameter_optimization")


def run_supplementary_experiments(
    observations: dict,
    sample_sizes: Sequence[int] = (16, 32, 64, 128, 256),
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
    force: bool = False,
) -> dict:
    """Run sample-size, architecture, and successive-halving experiments."""
    summary_file = gw.RESULTS_DIR / "deep_learning_supplementary_summary.json"
    required = [
        gw.RESULTS_DIR / "deep_sample_size_results.csv",
        gw.RESULTS_DIR / "deep_architecture_results.csv",
        gw.RESULTS_DIR / "deep_hpo_rungs.csv",
        gw.FIGURES_DIR / "07_sample_size_effect.png",
        gw.FIGURES_DIR / "08_architecture_comparison.png",
        gw.FIGURES_DIR / "09_hyperparameter_optimization.png",
    ]
    if summary_file.exists() and all(path.exists() for path in required) and not force:
        cached = json.loads(summary_file.read_text(encoding="utf-8"))
        if (
            "Transformer" in cached.get("architecture_mean_rmse", {})
            and "cGAN" in cached.get("architecture_mean_rmse", {})
            and max(cached.get("training_sample_sizes", [0])) >= max(sample_sizes)
        ):
            return cached

    training = gw.load_saved_simulation_dataset()
    if len(training["parameters"]) < max(sample_sizes):
        raise ValueError(
            f"训练数据不足：补充实验要求至少 {max(sample_sizes)} 个 Sobol-OGS 样本"
        )
    external_path = gw.RESULTS_DIR / "external_sobol_test_dataset.npz"
    external = (
        generate_external_test_dataset(observations, exponent=5, force=force)
        if force or not external_path.exists()
        else load_external_test_dataset()
    )
    pressure_shape = training["pressure_shape"]
    features = _inverse_features(training["response_features"], pressure_shape)
    labels = training["parameters"]
    external_features = _inverse_features(external["response_features"], pressure_shape)
    external_labels = external["parameters"]

    baseline = NetworkConfig()
    sample_records: list[dict[str, Any]] = _ridge_records(
        features, labels, external_features, external_labels, sample_sizes
    )
    for count in sample_sizes:
        for seed in seeds:
            train_indices, validation_indices = _split_prefix(count, gw.SEED + seed)
            run = _fit_network(
                features[train_indices], labels[train_indices],
                features[validation_indices], labels[validation_indices],
                external_features, external_labels, pressure_shape,
                baseline, gw.SEED + seed, max_epochs=700, patience=90,
            )
            record: dict[str, Any] = {
                "experiment": "sample_size",
                "method": "MLP",
                "sample_count": count,
                "seed": seed,
                "macro_rmse_log10": run["test_rmse"],
                "macro_nrmse": run["test_rmse"],
                "logk_rmse": run["test_logk_rmse"],
                "porosity_rmse": run["test_porosity_rmse"],
                "best_epoch": run["best_epoch"],
                "training_seconds": run["training_seconds"],
            }
            record.update(
                {
                    f"rmse_{name}": float(value)
                    for name, value in zip(gw.PARAMETER_NAMES, run["per_parameter_rmse"])
                }
            )
            sample_records.append(record)
    sample_frame = pd.DataFrame(sample_records)
    sample_frame.to_csv(gw.RESULTS_DIR / "deep_sample_size_results.csv", index=False, encoding="utf-8-sig")
    _plot_sample_size(sample_frame)

    architecture_records: list[dict[str, Any]] = []
    architecture_best: dict[str, dict] = {}
    configurations = {
        "MLP": baseline,
        "CNN1D": NetworkConfig(architecture="CNN1D", width=72, depth=2),
        "GRU": NetworkConfig(architecture="GRU", width=64, depth=2),
        "Transformer": NetworkConfig(
            architecture="Transformer", width=64, depth=2, dropout=0.10
        ),
        "cGAN": NetworkConfig(
            architecture="cGAN", width=96, depth=2, dropout=0.10,
            learning_rate=8.0e-4, weight_decay=1.0e-5, activation="GELU",
        ),
    }
    count = max(sample_sizes)
    for method, configuration in configurations.items():
        for seed in seeds:
            train_indices, validation_indices = _split_prefix(count, gw.SEED + seed)
            fit_function = _fit_conditional_gan if method == "cGAN" else _fit_network
            run = fit_function(
                features[train_indices], labels[train_indices],
                features[validation_indices], labels[validation_indices],
                external_features, external_labels, pressure_shape,
                configuration, gw.SEED + seed, max_epochs=850, patience=110,
            )
            record = {
                "method": method,
                "sample_count": count,
                "seed": seed,
                "macro_rmse_log10": run["test_rmse"],
                "macro_nrmse": run["test_rmse"],
                "logk_rmse": run["test_logk_rmse"],
                "porosity_rmse": run["test_porosity_rmse"],
                "validation_rmse_log10": run["validation_rmse"],
                "best_epoch": run["best_epoch"],
                "parameter_count": run["parameter_count"],
                "training_seconds": run["training_seconds"],
            }
            record.update(
                {
                    f"rmse_{name}": float(value)
                    for name, value in zip(gw.PARAMETER_NAMES, run["per_parameter_rmse"])
                }
            )
            architecture_records.append(record)
            if method not in architecture_best or run["validation_rmse"] < architecture_best[method]["validation_rmse"]:
                architecture_best[method] = run
    ridge128 = sample_frame[(sample_frame["method"] == "Ridge") & (sample_frame["sample_count"] == count)].iloc[0].to_dict()
    architecture_records.append({
        "method": "Ridge", "sample_count": count, "seed": -1,
        "macro_rmse_log10": ridge128["macro_rmse_log10"],
        "macro_nrmse": ridge128["macro_nrmse"],
        "logk_rmse": ridge128["logk_rmse"],
        "porosity_rmse": ridge128["porosity_rmse"],
        "validation_rmse_log10": np.nan, "best_epoch": 0,
        "parameter_count": int(features.shape[1] * labels.shape[1] + labels.shape[1]),
        "training_seconds": 0.0,
    })
    architecture_frame = pd.DataFrame(architecture_records)
    architecture_frame.to_csv(gw.RESULTS_DIR / "deep_architecture_results.csv", index=False, encoding="utf-8-sig")

    verification_records: list[dict[str, Any]] = []
    for method, run in architecture_best.items():
        estimated = _predict_observation(run, observations)
        permeability_map, porosity_map = gw.material_properties_from_parameters(estimated)
        verification = gw.run_groundwater_borehole_model(
            f"architecture_{method.lower()}_verification",
            permeabilities=permeability_map,
            porosities=porosity_map,
            targets=observations["targets"], keep_raw=False,
        )
        record = {
            "method": method,
            "ogs_objective": gw.normalized_misfit(
                verification["pressure"], verification["velocity"], observations
            ),
        }
        record.update({f"estimated_{name}": float(value) for name, value in zip(gw.PARAMETER_NAMES, estimated)})
        verification_records.append(record)
    verification_frame = pd.DataFrame(verification_records)
    verification_frame.to_csv(gw.RESULTS_DIR / "deep_architecture_ogs_verification.csv", index=False, encoding="utf-8-sig")
    _plot_architecture(architecture_frame, verification_frame)

    rng = np.random.default_rng(gw.SEED + 303)
    configurations_hpo: list[NetworkConfig] = []
    for _ in range(18):
        configurations_hpo.append(
            NetworkConfig(
                width=int(rng.choice([48, 64, 96, 128, 160])),
                depth=int(rng.choice([2, 3, 4])),
                dropout=float(rng.choice([0.0, 0.05, 0.10, 0.20])),
                learning_rate=float(10 ** rng.uniform(-4.0, -2.4)),
                weight_decay=float(10 ** rng.uniform(-6.0, -3.0)),
                activation=str(rng.choice(["GELU", "ReLU", "SiLU"])),
            )
        )
    train_indices, validation_indices = _split_prefix(count, gw.SEED + 404)
    survivors = list(range(len(configurations_hpo)))
    hpo_records: list[dict[str, Any]] = []
    final_runs: dict[int, dict] = {}
    for rung, epoch_budget in enumerate([80, 240, 700], start=1):
        scored: list[tuple[float, int]] = []
        for configuration_id in survivors:
            configuration = configurations_hpo[configuration_id]
            run = _fit_network(
                features[train_indices], labels[train_indices],
                features[validation_indices], labels[validation_indices],
                external_features, external_labels, pressure_shape,
                configuration, gw.SEED + 500 + configuration_id,
                max_epochs=epoch_budget, patience=max(epoch_budget + 1, 1000),
            )
            final_runs[configuration_id] = run
            hpo_records.append(
                {
                    "rung": rung,
                    "epoch_budget": epoch_budget,
                    "configuration_id": configuration_id,
                    "validation_rmse_log10": run["validation_rmse"],
                    "width": configuration.width,
                    "depth": configuration.depth,
                    "dropout": configuration.dropout,
                    "learning_rate": configuration.learning_rate,
                    "weight_decay": configuration.weight_decay,
                    "activation": configuration.activation,
                    "training_seconds": run["training_seconds"],
                }
            )
            scored.append((run["validation_rmse"], configuration_id))
        keep = 1 if rung == 3 else max(1, math.ceil(len(scored) / 3))
        survivors = [configuration_id for _, configuration_id in sorted(scored)[:keep]]
    hpo_frame = pd.DataFrame(hpo_records)
    hpo_frame.to_csv(gw.RESULTS_DIR / "deep_hpo_rungs.csv", index=False, encoding="utf-8-sig")
    best_id = survivors[0]
    tuned = configurations_hpo[best_id]

    comparison_records: list[dict[str, Any]] = []
    tuned_best_run = None
    for name, configuration in [("Baseline", baseline), ("Tuned", tuned)]:
        for seed in seeds:
            train_indices_seed, validation_indices_seed = _split_prefix(count, gw.SEED + seed)
            run = _fit_network(
                features[train_indices_seed], labels[train_indices_seed],
                features[validation_indices_seed], labels[validation_indices_seed],
                external_features, external_labels, pressure_shape,
                configuration, gw.SEED + 700 + seed,
                max_epochs=900, patience=120,
            )
            comparison_records.append(
                {
                    "configuration": name,
                    "seed": seed,
                    "external_test_rmse_log10": run["test_rmse"],
                    "validation_rmse_log10": run["validation_rmse"],
                    "training_seconds": run["training_seconds"],
                }
            )
            if name == "Tuned" and (tuned_best_run is None or run["validation_rmse"] < tuned_best_run["validation_rmse"]):
                tuned_best_run = run
    comparison_frame = pd.DataFrame(comparison_records)
    comparison_frame.to_csv(gw.RESULTS_DIR / "deep_hpo_baseline_vs_tuned.csv", index=False, encoding="utf-8-sig")

    first_rung = hpo_frame[hpo_frame["rung"] == 1].copy()
    encoded = pd.get_dummies(
        first_rung[["width", "depth", "dropout", "learning_rate", "weight_decay", "activation"]],
        columns=["activation"], dtype=float,
    )
    forest = RandomForestRegressor(n_estimators=500, random_state=gw.SEED, min_samples_leaf=2)
    forest.fit(encoded, first_rung["validation_rmse_log10"])
    grouped_importance = {
        "width": 0.0, "depth": 0.0, "dropout": 0.0,
        "learning_rate": 0.0, "weight_decay": 0.0, "activation": 0.0,
    }
    for column, value in zip(encoded.columns, forest.feature_importances_):
        key = "activation" if column.startswith("activation_") else column
        grouped_importance[key] += float(value)
    importance_frame = pd.DataFrame(
        {"hyperparameter": list(grouped_importance), "importance": list(grouped_importance.values())}
    )
    importance_frame.to_csv(gw.RESULTS_DIR / "deep_hpo_feature_importance.csv", index=False, encoding="utf-8-sig")
    _plot_hpo(hpo_frame, comparison_frame, importance_frame)

    assert tuned_best_run is not None
    tuned_estimated = _predict_observation(tuned_best_run, observations)
    permeability_map, porosity_map = gw.material_properties_from_parameters(tuned_estimated)
    tuned_verification = gw.run_groundwater_borehole_model(
        "hpo_tuned_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"], keep_raw=False,
    )
    tuned_ogs_objective = gw.normalized_misfit(
        tuned_verification["pressure"], tuned_verification["velocity"], observations
    )

    summary = {
        "training_sample_sizes": list(sample_sizes),
        "replicate_seeds": list(seeds),
        "external_test_samples": int(len(external_labels)),
        "sample_size_mlp_mean_rmse": {
            str(count_): float(sample_frame[(sample_frame["method"] == "MLP") & (sample_frame["sample_count"] == count_)]["macro_rmse_log10"].mean())
            for count_ in sample_sizes
        },
        "architecture_mean_rmse": {
            name: float(architecture_frame[architecture_frame["method"] == name]["macro_rmse_log10"].mean())
            for name in ["Ridge", "MLP", "CNN1D", "GRU", "Transformer", "cGAN"]
        },
        "hpo_method": "random configurations with successive halving (Hyperband core scheduler)",
        "hpo_best_configuration_id": int(best_id),
        "hpo_best_configuration": tuned.__dict__,
        "baseline_external_test_rmse_mean": float(comparison_frame[comparison_frame["configuration"] == "Baseline"]["external_test_rmse_log10"].mean()),
        "tuned_external_test_rmse_mean": float(comparison_frame[comparison_frame["configuration"] == "Tuned"]["external_test_rmse_log10"].mean()),
        "tuned_estimated_parameters": tuned_estimated.tolist(),
        "tuned_estimated_log_parameters": tuned_estimated[:7].tolist(),
        "tuned_estimated_porosities": tuned_estimated[7:].tolist(),
        "tuned_ogs_verification_objective": float(tuned_ogs_objective),
        "selection_guard": "external Sobol test set was not used for model selection",
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_cgan_architecture_experiment(
    observations: dict,
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
    force: bool = False,
) -> dict:
    """Add a real conditional-GAN run to the locked architecture comparison.

    Existing Ridge/MLP/CNN/GRU/Transformer results are preserved.  This helper
    is intentionally incremental so adding the requested adversarial comparator
    does not silently retrain or change the already reported baselines.
    """
    architecture_path = gw.RESULTS_DIR / "deep_architecture_results.csv"
    verification_path = gw.RESULTS_DIR / "deep_architecture_ogs_verification.csv"
    summary_path = gw.RESULTS_DIR / "deep_learning_supplementary_summary.json"
    if not architecture_path.exists() or not verification_path.exists():
        raise FileNotFoundError("Run the base supplementary experiments before adding cGAN.")
    existing = pd.read_csv(architecture_path)
    existing_verification = pd.read_csv(verification_path)
    if (
        not force
        and "cGAN" in set(existing["method"])
        and "cGAN" in set(existing_verification["method"])
    ):
        _plot_architecture(existing, existing_verification)
        return {
            "mean_external_nrmse": float(
                existing.loc[existing["method"] == "cGAN", "macro_nrmse"].mean()
            ),
            "ogs_objective": float(
                existing_verification.loc[
                    existing_verification["method"] == "cGAN", "ogs_objective"
                ].iloc[0]
            ),
            "reused": True,
        }

    training = gw.load_saved_simulation_dataset()
    external = load_external_test_dataset()
    pressure_shape = training["pressure_shape"]
    features = _inverse_features(training["response_features"], pressure_shape)
    labels = training["parameters"]
    external_features = _inverse_features(external["response_features"], pressure_shape)
    external_labels = external["parameters"]
    count = len(labels)
    configuration = NetworkConfig(
        architecture="cGAN",
        width=96,
        depth=2,
        dropout=0.10,
        learning_rate=8.0e-4,
        weight_decay=1.0e-5,
        activation="GELU",
    )
    records: list[dict[str, Any]] = []
    best_run: dict | None = None
    for seed in seeds:
        train_indices, validation_indices = _split_prefix(count, gw.SEED + seed)
        run = _fit_conditional_gan(
            features[train_indices],
            labels[train_indices],
            features[validation_indices],
            labels[validation_indices],
            external_features,
            external_labels,
            pressure_shape,
            configuration,
            gw.SEED + seed,
            max_epochs=850,
            patience=110,
        )
        record: dict[str, Any] = {
            "method": "cGAN",
            "sample_count": count,
            "seed": seed,
            "macro_rmse_log10": run["test_rmse"],
            "macro_nrmse": run["test_rmse"],
            "logk_rmse": run["test_logk_rmse"],
            "porosity_rmse": run["test_porosity_rmse"],
            "validation_rmse_log10": run["validation_rmse"],
            "best_epoch": run["best_epoch"],
            "parameter_count": run["parameter_count"],
            "training_seconds": run["training_seconds"],
            "adversarial_weight": run["adversarial_weight"],
            "latent_dimension": run["noise_count"],
        }
        record.update(
            {
                f"rmse_{name}": float(value)
                for name, value in zip(gw.PARAMETER_NAMES, run["per_parameter_rmse"])
            }
        )
        records.append(record)
        if best_run is None or run["validation_rmse"] < best_run["validation_rmse"]:
            best_run = run

    cgan_frame = pd.DataFrame(records)
    combined = pd.concat(
        [existing[existing["method"] != "cGAN"], cgan_frame], ignore_index=True
    )
    combined.to_csv(architecture_path, index=False, encoding="utf-8-sig")
    assert best_run is not None
    estimated = _predict_observation(best_run, observations)
    permeability_map, porosity_map = gw.material_properties_from_parameters(estimated)
    verification = gw.run_groundwater_borehole_model(
        "architecture_cgan_verification",
        permeabilities=permeability_map,
        porosities=porosity_map,
        targets=observations["targets"],
        keep_raw=False,
    )
    verification_record: dict[str, Any] = {
        "method": "cGAN",
        "ogs_objective": gw.normalized_misfit(
            verification["pressure"], verification["velocity"], observations
        ),
    }
    verification_record.update(
        {
            f"estimated_{name}": float(value)
            for name, value in zip(gw.PARAMETER_NAMES, estimated)
        }
    )
    verification_frame = pd.concat(
        [
            existing_verification[existing_verification["method"] != "cGAN"],
            pd.DataFrame([verification_record]),
        ],
        ignore_index=True,
    )
    verification_frame.to_csv(verification_path, index=False, encoding="utf-8-sig")
    _plot_architecture(combined, verification_frame)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("architecture_mean_rmse", {})["cGAN"] = float(
        cgan_frame["macro_nrmse"].mean()
    )
    summary["cgan_experiment"] = {
        "type": "supervised conditional GAN",
        "latent_dimension": int(best_run["noise_count"]),
        "adversarial_weight": float(best_run["adversarial_weight"]),
        "replicate_seeds": list(seeds),
        "mean_external_nrmse": float(cgan_frame["macro_nrmse"].mean()),
        "sd_external_nrmse": float(cgan_frame["macro_nrmse"].std()),
        "best_validation_seed": int(
            cgan_frame.loc[cgan_frame["validation_rmse_log10"].idxmin(), "seed"]
        ),
        "ogs_verification_objective": float(verification_record["ogs_objective"]),
        "selection_guard": "external test samples were not used to select the cGAN seed",
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "mean_external_nrmse": summary["cgan_experiment"]["mean_external_nrmse"],
        "sd_external_nrmse": summary["cgan_experiment"]["sd_external_nrmse"],
        "ogs_objective": float(verification_record["ogs_objective"]),
        "reused": False,
    }
