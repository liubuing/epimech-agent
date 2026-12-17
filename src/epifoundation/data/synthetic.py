"""Synthetic multi-domain epidemic and plant-pest data generation.

The generator is deliberately transparent: it couples spatial SEIR/SEI dynamics
with weather, reporting delay, and domain-specific control measures.  It is a
plumbing and architecture benchmark, not evidence of real-world performance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np


FEATURE_NAMES = [
    "observed_burden",
    "temperature",
    "humidity",
    "rainfall",
    "mobility_or_trade",
    "host_susceptibility",
    "reporting_capacity",
    "control_burden",
]

INTERVENTION_NAMES = {
    "human": [
        "testing",
        "isolation",
        "masking",
        "vaccination",
        "mobility_control",
        "treatment",
    ],
    "animal": [
        "vaccination",
        "isolation",
        "culling",
        "movement_control",
        "sanitation",
        "treatment",
    ],
    "plant": [
        "chemical_control",
        "biological_control",
        "resistant_variety",
        "sanitation",
        "vector_control",
        "irrigation_management",
    ],
}

DOMAIN_NAMES = ["human", "animal", "plant"]


@dataclass
class SyntheticConfig:
    n_samples: int = 384
    n_regions: int = 18
    history_len: int = 52
    horizon: int = 8
    seed: int = 42
    counterfactual_scale: float = 1.6


def _domain_assignment(n_regions: int) -> np.ndarray:
    n_human = max(1, int(round(n_regions * 0.45)))
    n_animal = max(1, int(round(n_regions * 0.25)))
    n_plant = max(1, n_regions - n_human - n_animal)
    return np.concatenate(
        [np.zeros(n_human, dtype=np.int64), np.ones(n_animal, dtype=np.int64), np.full(n_plant, 2, dtype=np.int64)]
    )


def make_graph(n_regions: int, domains: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    coords = rng.normal(size=(n_regions, 2))
    dist2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1)
    adjacency = np.exp(-dist2 / (2.0 * 0.85**2))
    same_domain = domains[:, None] == domains[None, :]
    adjacency *= np.where(same_domain, 1.0, 0.12)
    adjacency += rng.uniform(0.0, 0.025, size=adjacency.shape)
    np.fill_diagonal(adjacency, 0.0)
    adjacency = np.clip(adjacency, 0.0, 1.0)
    return coords, adjacency


def _smooth_interventions(raw: np.ndarray, window: int = 5) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float32) / window
    smoothed = np.empty_like(raw, dtype=np.float32)
    for region in range(raw.shape[1]):
        for control in range(raw.shape[2]):
            smoothed[:, region, control] = np.convolve(raw[:, region, control], kernel, mode="same")
    return np.clip(smoothed, 0.0, 1.0)


def _control_coefficients(domains: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta_effect = np.zeros((len(domains), 6), dtype=np.float32)
    gamma_effect = np.zeros_like(beta_effect)
    for i, domain in enumerate(domains):
        if domain == 0:  # human
            beta_effect[i] = [0.25, 0.75, 0.45, 0.55, 0.65, 0.20]
            gamma_effect[i] = [0.08, 0.18, 0.02, 0.03, 0.02, 0.35]
        elif domain == 1:  # animal
            beta_effect[i] = [0.60, 0.70, 0.85, 0.60, 0.45, 0.25]
            gamma_effect[i] = [0.05, 0.15, 0.45, 0.03, 0.12, 0.30]
        else:  # plant
            beta_effect[i] = [0.80, 0.55, 0.65, 0.70, 0.50, 0.25]
            gamma_effect[i] = [0.35, 0.25, 0.10, 0.40, 0.30, 0.15]
    return beta_effect, gamma_effect


def _step_state(
    state: np.ndarray,
    beta: np.ndarray,
    sigma: np.ndarray,
    gamma: np.ndarray,
    interventions: np.ndarray,
    beta_effect: np.ndarray,
    gamma_effect: np.ndarray,
    adjacency: np.ndarray,
) -> np.ndarray:
    susceptible, exposed, infected, removed = state.T
    row_sum = adjacency.sum(axis=1)
    spatial_pressure = (adjacency @ infected) / np.maximum(row_sum, 1e-6)
    force = beta * infected + 0.10 * spatial_pressure
    incidence = np.clip(force * susceptible, 0.0, 1.0)

    control = interventions * beta_effect
    beta_eff = beta * np.exp(-1.8 * control.sum(axis=1))
    gamma_eff = np.clip(gamma + 0.45 * (interventions * gamma_effect).sum(axis=1), 0.0, 0.95)
    incidence = np.clip((beta_eff * infected + 0.10 * spatial_pressure) * susceptible, 0.0, 1.0)

    new_s = susceptible - incidence
    new_e = exposed + sigma * incidence - sigma * exposed
    new_i = infected + sigma * exposed - gamma_eff * infected
    new_r = removed + gamma_eff * infected
    updated = np.stack([new_s, new_e, new_i, new_r], axis=1)
    updated = np.clip(updated, 0.0, 1.0)
    updated /= np.maximum(updated.sum(axis=1, keepdims=True), 1e-6)
    return updated.astype(np.float32)


def simulate_sample(
    rng: np.random.Generator,
    domains: np.ndarray,
    adjacency: np.ndarray,
    history_len: int,
    horizon: int,
    counterfactual_scale: float,
) -> Dict[str, np.ndarray]:
    total_len = history_len + horizon
    n_regions = len(domains)
    beta_effect, gamma_effect = _control_coefficients(domains)

    beta0 = np.where(domains == 0, 0.62, np.where(domains == 1, 0.52, 0.42)).astype(np.float32)
    sigma0 = np.where(domains == 0, 0.42, np.where(domains == 1, 0.35, 0.28)).astype(np.float32)
    gamma0 = np.where(domains == 0, 0.20, np.where(domains == 1, 0.18, 0.14)).astype(np.float32)
    reporting = np.where(domains == 0, 0.55, np.where(domains == 1, 0.45, 0.65)).astype(np.float32)

    time = np.arange(total_len, dtype=np.float32)
    phase = rng.uniform(0, 2 * np.pi, size=n_regions)
    temperature = 20.0 + 9.0 * np.sin(2 * np.pi * time[:, None] / 52.0 + phase[None, :])
    temperature += rng.normal(0, 1.8, size=(total_len, n_regions))
    humidity = 65.0 + 18.0 * np.sin(2 * np.pi * time[:, None] / 52.0 + phase[None, :] + 1.2)
    humidity += rng.normal(0, 4.0, size=(total_len, n_regions))
    rainfall = np.clip(rng.gamma(1.5, 4.0, size=(total_len, n_regions)), 0, 60)
    mobility = np.clip(0.55 + 0.20 * np.sin(2 * np.pi * time[:, None] / 52.0 + phase[None, :]) + rng.normal(0, 0.08, size=(total_len, n_regions)), 0.05, 1.0)
    susceptibility = np.clip(0.75 + 0.15 * np.sin(2 * np.pi * time[:, None] / 104.0 + phase[None, :]) + rng.normal(0, 0.05, size=(total_len, n_regions)), 0.2, 1.0)
    reporting_capacity = np.clip(reporting[None, :] + rng.normal(0, 0.06, size=(total_len, n_regions)), 0.15, 0.95)

    raw_control = rng.beta(1.2, 8.0, size=(total_len, n_regions, 6)).astype(np.float32)
    for region in range(n_regions):
        for _ in range(3):
            start = int(rng.integers(0, total_len - 4))
            length = int(rng.integers(3, 10))
            control = int(rng.integers(0, 6))
            raw_control[start : start + length, region, control] += rng.uniform(0.35, 0.85)
    interventions = _smooth_interventions(raw_control)

    initial_infected = rng.uniform(0.0005, 0.004, size=n_regions)
    initial_exposed = initial_infected * rng.uniform(0.5, 1.5, size=n_regions)
    state = np.stack([1.0 - initial_infected - initial_exposed, initial_exposed, initial_infected, np.zeros(n_regions)], axis=1).astype(np.float32)
    state[:, 0] = np.clip(state[:, 0], 0, 1)
    state /= state.sum(axis=1, keepdims=True)

    states = np.empty((total_len, n_regions, 4), dtype=np.float32)
    observed = np.empty((total_len, n_regions), dtype=np.float32)
    for t in range(total_len):
        states[t] = state
        climate = 1.0 + 0.018 * (temperature[t] - 20.0) + 0.006 * (humidity[t] - 65.0) + 0.004 * rainfall[t]
        beta = np.clip(beta0 * climate * (0.9 + 0.25 * mobility[t]), 0.05, 1.2)
        sigma = np.clip(sigma0 * (0.9 + 0.2 * susceptibility[t]), 0.05, 0.95)
        gamma = np.clip(gamma0 * (0.9 + 0.2 * reporting_capacity[t]), 0.03, 0.8)
        state = _step_state(state, beta, sigma, gamma, interventions[t], beta_effect, gamma_effect, adjacency)
        observed[t] = states[t, :, 2] * reporting_capacity[t] * 10000.0

    # One-week reporting delay and mild right-truncation under-ascertainment.
    delayed = observed.copy()
    delayed[1:] = observed[:-1]
    delayed[-2:] *= 0.75
    delayed *= rng.lognormal(mean=0.0, sigma=0.08, size=delayed.shape)
    delayed = np.clip(delayed, 0, None).astype(np.float32)

    cutoff_state = states[history_len - 1].copy()
    cf_interventions = interventions[history_len:].copy()
    cf_interventions = np.clip(cf_interventions * counterfactual_scale + rng.uniform(0.0, 0.08, size=cf_interventions.shape), 0, 1)

    cf_state = cutoff_state.copy()
    cf_observed = []
    for h in range(horizon):
        t = history_len + h
        climate = 1.0 + 0.018 * (temperature[t] - 20.0) + 0.006 * (humidity[t] - 65.0) + 0.004 * rainfall[t]
        beta = np.clip(beta0 * climate * (0.9 + 0.25 * mobility[t]), 0.05, 1.2)
        sigma = np.clip(sigma0 * (0.9 + 0.2 * susceptibility[t]), 0.05, 0.95)
        gamma = np.clip(gamma0 * (0.9 + 0.2 * reporting_capacity[t]), 0.03, 0.8)
        cf_state = _step_state(cf_state, beta, sigma, gamma, cf_interventions[h], beta_effect, gamma_effect, adjacency)
        cf_observed.append(cf_state[:, 2] * reporting_capacity[t] * 10000.0)
    cf_observed = np.asarray(cf_observed, dtype=np.float32)

    control_burden = interventions.mean(axis=2)
    history = np.stack(
        [
            delayed[:history_len],
            temperature[:history_len],
            humidity[:history_len],
            rainfall[:history_len],
            mobility[:history_len],
            susceptibility[:history_len],
            reporting_capacity[:history_len],
            control_burden[:history_len],
        ],
        axis=-1,
    ).astype(np.float32)

    # Sparse missingness teaches the model not to treat absent covariates as zero evidence.
    missing = rng.random(history.shape) < 0.01
    history[missing] = 0.0

    return {
        "history": history,
        "history_interventions": interventions[:history_len].astype(np.float32),
        "future_interventions": interventions[history_len:].astype(np.float32),
        "target": delayed[history_len:].astype(np.float32),
        "counterfactual_interventions": cf_interventions.astype(np.float32),
        "counterfactual_target": cf_observed.astype(np.float32),
    }


def generate_synthetic_dataset(config: SyntheticConfig, output_path: str | Path) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    domains = _domain_assignment(config.n_regions)
    coords, adjacency = make_graph(config.n_regions, domains, rng)

    samples = []
    for _ in range(config.n_samples):
        samples.append(
            simulate_sample(
                rng,
                domains,
                adjacency,
                config.history_len,
                config.horizon,
                config.counterfactual_scale,
            )
        )

    dataset = {key: np.stack([sample[key] for sample in samples]) for key in samples[0]}
    n_regions = config.n_regions
    static = np.zeros((n_regions, 5), dtype=np.float32)
    static[:, :3] = np.eye(3, dtype=np.float32)[domains]
    static[:, 3] = rng.uniform(0.2, 1.0, size=n_regions)
    static[:, 4] = rng.uniform(0.0, 1.0, size=n_regions)

    dataset.update(
        {
            "static": static,
            "adjacency": adjacency.astype(np.float32),
            "domains": domains.astype(np.int64),
            "has_counterfactual": np.asarray(True),
            "region_names": np.asarray([f"region_{i:02d}" for i in range(n_regions)]),
            "feature_names": np.asarray(FEATURE_NAMES),
            "intervention_names": np.asarray(
                json.dumps([INTERVENTION_NAMES[DOMAIN_NAMES[d]] for d in domains], ensure_ascii=False)
            ),
            "dataset_id": np.asarray("epimech-synthetic"),
            "schema_id": np.asarray("epimech.tensor.v1"),
            "target_unit": np.asarray("observed_burden_per_10000"),
            "split_method": np.asarray("time"),
            "data_as_of": np.asarray(datetime.now(timezone.utc).isoformat()),
            "warnings": np.asarray(json.dumps(["Synthetic data are for architecture and pipeline validation, not real-world evidence."], ensure_ascii=False)),
        }
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)
    return dataset


if __name__ == "__main__":
    generate_synthetic_dataset(SyntheticConfig(), "artifacts/demo_data.npz")
