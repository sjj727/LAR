"""Read aligned arrays, or construct them from saved likelihood matrices."""

from __future__ import annotations

import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from lar.config import DataSpec


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def resolve_matrix(data_dir: Path, row: Mapping[str, str]) -> Path:
    path = Path(row["matrix_path"])
    return path if path.is_absolute() else data_dir / path


def sample_context_paths(
    matrix: np.ndarray, targets: np.ndarray, r_grid: int
) -> Tuple[np.ndarray, np.ndarray]:
    r_nodes = np.linspace(0.0, 1.0, r_grid, dtype=np.float64)
    output = np.zeros((r_grid, targets.size), dtype=np.float32)
    observed = np.zeros((r_grid, targets.size), dtype=bool)
    for column, target_value in enumerate(targets.tolist()):
        target = int(target_value)
        path = np.asarray(matrix[:target, target], dtype=np.float64)
        finite = np.isfinite(path)
        if not np.any(finite):
            continue
        starts = np.flatnonzero(finite)
        lags = target - starts
        path_nodes = np.log1p(lags) / math.log1p(target)
        order = np.argsort(path_nodes)
        output[:, column] = np.interp(
            r_nodes,
            path_nodes[order],
            path[finite][order],
            left=path[finite][order][0],
            right=path[finite][order][-1],
        ).astype(np.float32)
        observed[:, column] = True
    return output, observed


def primitive_from_archive(
    path: Path, r_grid: int = 24
) -> Tuple[np.ndarray, np.ndarray, int]:
    with np.load(path, allow_pickle=False) as archive:
        raw = np.asarray(archive["suffix_logp"], dtype=np.float32)
        standardized = np.asarray(
            archive["suffix_logp_dist_z"], dtype=np.float32
        )
        clr_standardized = np.asarray(
            archive["suffix_clr_dist_z"], dtype=np.float32
        )
        bos = np.asarray(archive["bos_logp"], dtype=np.float32)
        label = int(archive["label"])

    size = int(raw.shape[0])
    targets = np.arange(1, size, dtype=np.int64)
    bos_matrix = np.broadcast_to(bos[None, :], raw.shape)
    contextual_contrast = raw - bos_matrix
    matrices = [raw, contextual_contrast, standardized, clr_standardized]
    path_values: List[np.ndarray] = []
    path_masks: List[np.ndarray] = []
    for matrix in matrices:
        sampled, observed = sample_context_paths(matrix, targets, r_grid)
        path_values.append(sampled)
        path_masks.append(observed)

    tensor = np.stack(path_values)
    mask = np.logical_and.reduce(path_masks)
    tensor[:, ~mask] = 0.0
    return tensor.astype(np.float32), mask[None, :, :], label


def build_cache(spec: DataSpec, data_dir: Path, workers: int = 8, force: bool = False) -> Path:
    if spec.cache.exists() and not force:
        return spec.cache
    rows = read_rows(data_dir / "features.csv")
    started = time.time()

    def one(row: Mapping[str, str]):
        return primitive_from_archive(resolve_matrix(data_dir, row))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        built = list(pool.map(one, rows))
    tensors, masks, labels = zip(*built)
    uids = [row["uid"] for row in rows]
    width = max(len(uid) for uid in uids)
    max_targets = max(tensor.shape[2] for tensor in tensors)
    padded_tensor = np.zeros(
        (len(tensors), 4, 24, max_targets), dtype=np.float16
    )
    padded_mask = np.zeros(
        (len(tensors), 1, 24, max_targets), dtype=np.uint8
    )
    target_count = np.zeros(len(tensors), dtype=np.int32)
    for index, (tensor, mask) in enumerate(zip(tensors, masks)):
        count = tensor.shape[2]
        padded_tensor[index, :, :, :count] = tensor.astype(np.float16)
        padded_mask[index, :, :, :count] = mask.astype(np.uint8)
        target_count[index] = count
    spec.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        spec.cache,
        tensor=padded_tensor,
        mask=padded_mask,
        target_count=target_count,
        label=np.asarray(labels, dtype=np.int8),
        uid=np.asarray(uids, dtype=f"<U{width}"),
        config_json=np.asarray(
            json.dumps(
                {
                    "r_grid": 24,
                    "target_positions": "all",
                    "path_weight": "1/r_grid",
                    "target_weight": "1/target_count",
                    "channels": ["ell", "c", "z", "z_c"],
                    "version": 3,
                },
                sort_keys=True,
            )
        ),
    )
    metadata_columns = ("uid", "label", "split", "domain", "pair_index", "n_tokens")
    write_rows(spec.metadata, [
        {column: row.get(column, "") for column in metadata_columns}
        for row in rows
    ])
    print(
        f"built {spec.key}: n={len(rows)} in {time.time() - started:.1f}s",
        flush=True,
    )
    return spec.cache


def load_cache(
    spec: DataSpec,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, str]]]:
    with np.load(spec.cache, allow_pickle=False) as archive:
        tensor = np.asarray(archive["tensor"], dtype=np.float32)
        mask = np.asarray(archive["mask"], dtype=bool)
        labels = np.asarray(archive["label"], dtype=np.int64)
        uids = np.asarray(archive["uid"])
    rows = read_rows(spec.metadata)
    row_map = {row["uid"]: row for row in rows}
    metadata = [row_map[str(uid)] for uid in uids]
    if any(int(row["label"]) != int(label) for row, label in zip(metadata, labels)):
        raise ValueError(f"label mismatch in {spec.key}")
    return tensor, mask, labels, uids, metadata
