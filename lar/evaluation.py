"""Fixed splits, paired folds, prediction, and AUC summaries."""

from __future__ import annotations

import re
import time
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from lar.config import DataSpec, SieveConfig
from lar.model import build_design, standardize_fold, fit_ridge

PAIR_PATTERN = re.compile(r"^(?P<domain>[^_]+)_(?:original|sampled)_(?P<pair>[0-9]+)_")


def stratified_folds(
    strata: Sequence[str], n_splits: int, seed: int
) -> np.ndarray:
    strata = np.asarray(strata)
    folds = np.full(strata.size, -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for stratum in np.unique(strata):
        indices = np.flatnonzero(strata == stratum)
        rng.shuffle(indices)
        for position, index in enumerate(indices.tolist()):
            folds[index] = position % n_splits
    if np.any(folds < 0):
        raise ValueError("fold allocation failed")
    return folds


def metadata_vectors(
    spec: DataSpec,
    labels: np.ndarray,
    uids: np.ndarray,
    metadata: Sequence[Mapping[str, str]],
) -> Dict[str, np.ndarray]:
    if spec.task == "wikimia":
        length = np.asarray(
            [
                re.search(r"length([0-9]+)", row["split"]).group(1)
                for row in metadata
            ]
        )
        return {
            "length": length,
            "domain": np.asarray(["WikiMIA"] * labels.size),
            "group": np.asarray([str(uid) for uid in uids]),
        }
    domains = []
    groups = []
    for uid, row in zip(uids, metadata):
        domain = row.get("domain") or row.get("split") or "unknown"
        pair = row.get("pair_index", "")
        if not pair:
            match = PAIR_PATTERN.match(str(uid))
            if match is None:
                raise ValueError(f"cannot identify pair for {uid}")
            pair = match.group("pair")
        domains.append(domain)
        groups.append(f"{domain}:{int(pair)}")
    return {
        "length": np.asarray([row.get("n_tokens", "") for row in metadata]),
        "domain": np.asarray(domains),
        "group": np.asarray(groups),
    }


def primary_folds(
    spec: DataSpec,
    labels: np.ndarray,
    vectors: Mapping[str, np.ndarray],
    n_splits: int = 5,
    seed: int = 20260730,
) -> np.ndarray:
    if spec.task == "wikimia":
        strata = np.asarray(
            [f"{y}:{length}" for y, length in zip(labels, vectors["length"])]
        )
        return stratified_folds(strata, n_splits, seed)
    groups = vectors["group"]
    domains = vectors["domain"]
    unique_groups, first = np.unique(groups, return_index=True)
    group_folds = stratified_folds(domains[first], n_splits, seed)
    mapping = dict(zip(unique_groups.tolist(), group_folds.tolist()))
    folds = np.asarray([mapping[group] for group in groups], dtype=np.int64)
    for group in unique_groups:
        if np.unique(folds[groups == group]).size != 1:
            raise ValueError(f"pair split across folds: {group}")
    return folds


def auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score))


def metric_row(y: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    fpr, tpr, _ = roc_curve(y, score)

    def tpr_at(value: float) -> float:
        eligible = tpr[fpr <= value]
        return float(np.max(eligible)) if eligible.size else 0.0

    x = np.concatenate([fpr[fpr < 0.1], np.asarray([0.1])])
    y_values = np.interp(x, fpr, tpr)
    pauc = float(np.trapezoid(y_values, x) / 0.1)
    return {
        "auc": auc(y, score),
        "pauc_0p10": pauc,
        "tpr_fpr_0p01": tpr_at(0.01),
        "tpr_fpr_0p05": tpr_at(0.05),
        "tpr_fpr_0p10": tpr_at(0.10),
    }


def oof_fit(
    state: np.ndarray,
    valid: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    config: SieveConfig,
    orders: Sequence[str] = ("first", "second"),
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    predictions = {
        order: np.full(labels.size, np.nan, dtype=np.float64)
        for order in orders
    }
    fold_rows: List[Dict[str, object]] = []
    for fold in sorted(np.unique(folds).tolist()):
        test = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        started = time.time()
        first, second = build_design(
            state,
            valid,
            train,
            config,
            seed=config.seed + 1009 * (fold + 1),
        )
        designs = {"first": first, "second": second}
        for order in orders:
            x_train, x_test = standardize_fold(
                designs[order], train, test
            )
            prediction = fit_ridge(
                x_train,
                labels[train],
                x_test,
                config.l2,
                balance_classes=config.balance_classes,
            )
            predictions[order][test] = prediction
            fold_rows.append(
                {
                    "fold": fold + 1,
                    "order": order,
                    "auc": auc(labels[test], prediction),
                    "n_train": train.size,
                    "n_test": test.size,
                    "n_features": x_train.shape[1],
                    "elapsed_sec": time.time() - started,
                }
            )
            print(
                f"fold={fold + 1} order={order} "
                f"auc={fold_rows[-1]['auc']:.4f}",
                flush=True,
            )
    return predictions, fold_rows


def fit_train_test(
    state: np.ndarray,
    valid: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    config: SieveConfig,
    orders: Sequence[str] = ("first", "second"),
    seed_offset: int = 0,
) -> Dict[str, np.ndarray]:
    first, second = build_design(
        state,
        valid,
        train,
        config,
        seed=config.seed + 50021 + seed_offset,
    )
    designs = {"first": first, "second": second}
    output = {}
    for order in orders:
        x_train, x_test = standardize_fold(
            designs[order], train, test
        )
        output[order] = fit_ridge(
            x_train, labels[train], x_test, config.l2
        )
    return output


def balanced_subsample(
    labels: np.ndarray,
    pool: np.ndarray,
    size: int,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    if groups is None:
        selected = []
        per_class = size // 2
        for label in (0, 1):
            candidates = pool[labels[pool] == label]
            selected.append(
                rng.choice(
                    candidates,
                    size=min(per_class, candidates.size),
                    replace=False,
                )
            )
        return np.concatenate(selected)
    available_groups = np.unique(groups[pool])
    number = min(max(1, size // 2), available_groups.size)
    selected_groups = rng.choice(
        available_groups, size=number, replace=False
    )
    return pool[np.isin(groups[pool], selected_groups)]

