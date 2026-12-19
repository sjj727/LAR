"""LAR channel maps, path aggregation, and ridge fitting."""

from __future__ import annotations

import math
import warnings
from typing import Dict, Sequence, Tuple

import numpy as np

from lar.config import SieveConfig


def hat_basis(nodes: np.ndarray, dimension: int) -> np.ndarray:
    nodes = np.clip(np.asarray(nodes, dtype=np.float64), 0.0, 1.0)
    position = nodes * float(dimension - 1)
    left = np.floor(position).astype(np.int64)
    left = np.minimum(left, dimension - 2)
    fraction = position - left
    output = np.zeros((nodes.size, dimension), dtype=np.float32)
    rows = np.arange(nodes.size, dtype=np.int64)
    output[rows, left] = (1.0 - fraction).astype(np.float32)
    output[rows, left + 1] = fraction.astype(np.float32)
    return output


def likelihood_state(
    tensor: np.ndarray, mask: np.ndarray, specification: str
) -> np.ndarray:
    """Return (text, context, target, channel), adding the finite-difference slope.

    The input stores four channels in (text, channel, context, target) order.
    Vocabulary standardization is already in the saved matrices; training-fold
    scaling is performed separately by state_location_scale().
    """
    raw = np.asarray(tensor[:, 0], dtype=np.float32)
    bos_relative = np.asarray(tensor[:, 1], dtype=np.float32)
    standardized = np.asarray(tensor[:, 2], dtype=np.float32)
    clr_standardized = np.asarray(tensor[:, 3], dtype=np.float32)
    spacing = 1.0 / float(max(raw.shape[1] - 1, 1))
    derivative = np.gradient(
        standardized, spacing, axis=1, edge_order=1
    ).astype(np.float32)
    valid = mask[:, 0]
    specifications = {
        "raw": [raw],
        "raw_bos": [raw, bos_relative],
        "standardized": [
            raw,
            bos_relative,
            standardized,
            clr_standardized,
        ],
        "calibrated": [
            raw,
            bos_relative,
            standardized,
            clr_standardized,
            derivative,
        ],
    }
    if specification not in specifications:
        raise ValueError(f"unknown state specification: {specification}")
    state = np.stack(specifications[specification], axis=-1)
    state[~valid] = 0.0
    state[~np.isfinite(state)] = 0.0
    return state


def state_location_scale(
    state: np.ndarray, valid: np.ndarray, train: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate channel moments on training texts, giving each text equal mass."""
    dimension = state.shape[-1]
    total = np.zeros(dimension, dtype=np.float64)
    total_square = np.zeros(dimension, dtype=np.float64)
    text_count = 0
    for index in train.tolist():
        values = state[index][valid[index]]
        if values.size == 0:
            continue
        total += values.mean(axis=0, dtype=np.float64)
        total_square += np.square(values).mean(axis=0, dtype=np.float64)
        text_count += 1
    if text_count == 0:
        return (
            np.zeros(dimension, dtype=np.float32),
            np.ones(dimension, dtype=np.float32),
        )
    center = total / float(text_count)
    variance = total_square / float(text_count) - np.square(center)
    scale = np.sqrt(np.maximum(variance, 1e-6))
    return center.astype(np.float32), scale.astype(np.float32)


def rff_parameters(
    state_dimension: int,
    frequencies: int,
    bandwidths: Tuple[float, ...],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    blocks = []
    phases = []
    per_bandwidth = max(1, int(math.ceil(frequencies / len(bandwidths))))
    for bandwidth in bandwidths:
        blocks.append(
            rng.normal(size=(state_dimension, per_bandwidth)).astype(np.float32)
            / float(bandwidth)
        )
        phases.append(
            rng.uniform(0.0, 2.0 * math.pi, size=per_bandwidth).astype(
                np.float32
            )
        )
    omega = np.concatenate(blocks, axis=1)[:, :frequencies]
    phase = np.concatenate(phases, axis=0)[:frequencies]
    return omega, phase


def state_features(
    state: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    omega: np.ndarray,
    phase: np.ndarray,
) -> np.ndarray:
    standardized = (state - center) / scale
    nonlinear = math.sqrt(2.0 / omega.shape[1]) * np.cos(
        np.einsum("rud,dm->rum", standardized, omega, optimize=True) + phase
    )
    constant = np.ones((*state.shape[:2], 1), dtype=np.float32)
    return np.concatenate(
        [constant, standardized.astype(np.float32), nonlinear.astype(np.float32)],
        axis=2,
    )


def path_embedding(
    feature: np.ndarray, valid: np.ndarray, r_basis: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Average the channel/context tensor basis within each target-token path.

    Returns (target, context_basis * channel_basis) and a valid-target mask.
    The denominator remains the full grid size in the restricted experiments.
    """
    weighted_basis = r_basis[:, :, None] * valid[:, None, :]
    numerator = np.einsum(
        "rau,rum->uam", weighted_basis, feature, optimize=True
    )
    embedding = numerator / float(r_basis.shape[0])
    token_valid = valid.any(axis=0)
    return embedding.reshape(embedding.shape[0], -1), token_valid


def path_embedding_scale(
    state: np.ndarray,
    valid: np.ndarray,
    train: np.ndarray,
    r_basis: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    omega: np.ndarray,
    phase: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    dimension = r_basis.shape[1] * (
        1 + state.shape[-1] + omega.shape[1]
    )
    total = np.zeros(dimension, dtype=np.float64)
    total_square = np.zeros(dimension, dtype=np.float64)
    text_count = 0
    for index in train.tolist():
        feature = state_features(state[index], center, scale, omega, phase)
        embedding, token_valid = path_embedding(
            feature, valid[index], r_basis
        )
        values = embedding[token_valid]
        if values.size == 0:
            continue
        total += values.mean(axis=0, dtype=np.float64)
        total_square += np.square(values).mean(axis=0, dtype=np.float64)
        text_count += 1
    mean = total / float(max(text_count, 1))
    variance = total_square / float(max(text_count, 1)) - np.square(mean)
    sd = np.sqrt(np.maximum(variance, 1e-6))
    return mean.astype(np.float32), sd.astype(np.float32)


def aggregate_over_position(
    values: np.ndarray, token_valid: np.ndarray, basis_dimension: int
) -> np.ndarray:
    """Weight path vectors by target-position bases and average across targets."""
    indices = np.flatnonzero(token_valid)
    if indices.size == 0:
        return np.zeros(basis_dimension * values.shape[1], dtype=np.float32)
    nodes = (
        np.zeros(1, dtype=np.float32)
        if indices.size == 1
        else np.linspace(0.0, 1.0, indices.size, dtype=np.float32)
    )
    basis = hat_basis(nodes, basis_dimension)
    return (basis.T @ values[indices] / float(indices.size)).reshape(-1)


def restrict_valid(valid: np.ndarray, restriction: str) -> np.ndarray:
    output = valid.copy()
    if restriction == "complete":
        return output
    if restriction == "boundary":
        output[:, :-1, :] = False
    elif restriction == "interior":
        output[:, -1, :] = False
    else:
        raise ValueError(f"unknown restriction: {restriction}")
    return output


def quadratic_path_components(
    feature: np.ndarray,
    valid: np.ndarray,
    r_basis: np.ndarray,
    path_mean: np.ndarray,
    path_sd: np.ndarray,
    projection: np.ndarray,
    standardized_path: np.ndarray,
    modes: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Return complete, distinct-scale, or same-scale quadratic coordinates."""
    requested = set(modes)
    unknown = requested - {"complete", "offdiag", "diagonal"}
    if unknown:
        raise ValueError(f"unknown quadratic modes: {sorted(unknown)}")
    output: Dict[str, np.ndarray] = {}
    if "complete" in requested:
        output["complete"] = np.square(standardized_path @ projection)
    if not requested.intersection({"offdiag", "diagonal"}):
        return output

    n_r, _, n_feature = feature.shape
    n_r_basis = r_basis.shape[1]
    n_projection = projection.shape[1]
    projection_tensor = projection.reshape(
        n_r_basis, n_feature, n_projection
    )
    path_mean_tensor = path_mean.reshape(n_r_basis, n_feature)
    path_sd_tensor = path_sd.reshape(n_r_basis, n_feature)
    scaled_projection = projection_tensor / path_sd_tensor[:, :, None]
    center_offset = np.einsum(
        "ak,akh->h",
        path_mean_tensor / path_sd_tensor,
        projection_tensor,
        optimize=True,
    )
    point_projection = np.einsum(
        "ra,ruk,akh->ruh",
        r_basis,
        feature,
        scaled_projection,
        optimize=True,
    )
    point_projection -= center_offset[None, None, :]
    point_projection *= valid[:, :, None]

    counts = valid.sum(axis=0).astype(np.float32)
    sums = point_projection.sum(axis=0)
    sums_of_squares = np.square(point_projection).sum(axis=0)
    if "diagonal" in requested:
        output["diagonal"] = np.divide(
            sums_of_squares,
            counts[:, None],
            out=np.zeros((valid.shape[1], n_projection), dtype=np.float32),
            where=counts[:, None] > 0.0,
        )
    if "offdiag" in requested:
        denominator = counts * np.maximum(counts - 1.0, 0.0)
        output["offdiag"] = np.divide(
            np.square(sums) - sums_of_squares,
            denominator[:, None],
            out=np.zeros((valid.shape[1], n_projection), dtype=np.float32),
            where=denominator[:, None] > 0.0,
        )
    return output


def build_design_variants(
    state: np.ndarray,
    valid: np.ndarray,
    train: np.ndarray,
    config: SieveConfig,
    seed: int,
    modes: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build LAR-1 and augmented LAR-2 coordinates using training-only scaling.

    Squaring occurs within each path before aggregation across target tokens.
    Each returned second-order design includes the entire LAR-1 block.
    """
    center, scale = state_location_scale(state, valid, train)
    omega, phase = rff_parameters(
        state.shape[-1],
        config.state_frequencies,
        config.bandwidths,
        seed,
    )
    r_basis = hat_basis(
        np.linspace(0.0, 1.0, state.shape[1]), config.r_basis
    )
    if config.standardize_paths:
        path_mean, path_sd = path_embedding_scale(
            state,
            valid,
            train,
            r_basis,
            center,
            scale,
            omega,
            phase,
        )
    else:
        path_dimension = config.r_basis * (
            1 + state.shape[-1] + config.state_frequencies
        )
        path_mean = np.zeros(path_dimension, dtype=np.float32)
        path_sd = np.ones(path_dimension, dtype=np.float32)
    path_dimension = path_mean.size
    rng = np.random.default_rng(seed + 7919)
    projection = rng.normal(
        size=(path_dimension, config.quadratic_rank)
    ).astype(np.float32)
    projection_norm = np.linalg.norm(projection, axis=0, keepdims=True)
    projection *= math.sqrt(path_dimension) / np.maximum(
        projection_norm, 1e-12
    )

    first = np.zeros(
        (state.shape[0], config.u_basis * path_dimension), dtype=np.float32
    )
    second = {
        mode: np.zeros(
            (state.shape[0], config.u_basis * config.quadratic_rank),
            dtype=np.float32,
        )
        for mode in modes
    }
    for index in range(state.shape[0]):
        feature = state_features(state[index], center, scale, omega, phase)
        embedding, token_valid = path_embedding(
            feature, valid[index], r_basis
        )
        standardized_path = (embedding - path_mean) / path_sd
        standardized_path[~token_valid] = 0.0
        first[index] = aggregate_over_position(
            standardized_path, token_valid, config.u_basis
        )
        components = quadratic_path_components(
            feature,
            valid[index],
            r_basis,
            path_mean,
            path_sd,
            projection,
            standardized_path,
            modes,
        )
        for mode in modes:
            second[mode][index] = aggregate_over_position(
                components[mode], token_valid, config.u_basis
            )
    return first, {
        mode: np.concatenate([first, values], axis=1)
        for mode, values in second.items()
    }


def build_design(
    state: np.ndarray,
    valid: np.ndarray,
    train: np.ndarray,
    config: SieveConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    first, variants = build_design_variants(
        state,
        valid,
        train,
        config,
        seed,
        modes=(config.quadratic_mode,),
    )
    return first, variants[config.quadratic_mode]


def standardize_fold(
    design: np.ndarray, train: np.ndarray, test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    x_train = np.asarray(design[train], dtype=np.float32).copy()
    x_test = np.asarray(design[test], dtype=np.float32).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(x_train, axis=0).astype(np.float32)
    median[~np.isfinite(median)] = 0.0
    bad = ~np.isfinite(x_train)
    if np.any(bad):
        x_train[bad] = np.take(median, np.where(bad)[1])
    bad = ~np.isfinite(x_test)
    if np.any(bad):
        x_test[bad] = np.take(median, np.where(bad)[1])
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    keep = np.isfinite(sd) & (sd > 1e-6)
    return (
        ((x_train[:, keep] - mean[keep]) / sd[keep]).astype(np.float32),
        ((x_test[:, keep] - mean[keep]) / sd[keep]).astype(np.float32),
    )


def fit_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    l2: float,
    balance_classes: bool = False,
    max_iter: int = 600,
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    c_value = 1.0 / (max(len(y_train), 1) * float(l2))
    model = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-5,
        class_weight="balanced" if balance_classes else None,
        fit_intercept=True,
        l1_ratio=0.0,
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]
