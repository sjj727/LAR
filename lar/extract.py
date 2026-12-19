"""Token-level likelihood-array extraction from autoregressive language models."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def anchored_starts(length: int, n_anchors: int = 4, local_lags: Tuple[int, ...] = (1, 2, 4, 8)) -> List[int]:
    """Select prefix start indices for O(T) linear-time array construction."""
    starts = {0}
    if n_anchors > 1 and length > 2:
        for k in range(1, n_anchors):
            pos = int(round(k * (length - 1) / float(n_anchors)))
            if 0 <= pos < length - 1:
                starts.add(pos)
    return sorted(starts)


def extract_document_array(
    model,
    token_ids: np.ndarray,
    bos_id: int,
    grid_size: int = 24,
    n_anchors: Optional[int] = 4,
    local_lags: Tuple[int, ...] = (1, 2, 4, 8),
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract the aligned 4-channel likelihood array (ell, delta, z, z_delta) for one document.

    Set ``n_anchors=None`` to evaluate all O(T^2) prefix starts, or an integer
    (e.g. 4 or 8) for the O(T) linear-time subsampled construction.
    """
    import torch

    ids = np.asarray(token_ids, dtype=np.int64)
    T = int(ids.size)
    if T < 2:
        return np.zeros((4, grid_size, 0), dtype=np.float32), np.zeros((1, grid_size, 0), dtype=bool)

    with torch.inference_mode():
        bos_in = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        bos_logits = model(bos_in).logits[0, 0].float()
        bos_logp = torch.log_softmax(bos_logits, dim=-1)

        if n_anchors is None:
            starts = list(range(T - 1))
        else:
            starts = anchored_starts(T, n_anchors=n_anchors, local_lags=local_lags)

        # Collect observed (u, channel_vec) pairs per target position t = 1..T-1
        obs_u: List[List[float]] = [[] for _ in range(T - 1)]
        obs_c: List[List[np.ndarray]] = [[] for _ in range(T - 1)]

        def record_cell(s: int, t: int, logp_vec: torch.Tensor) -> None:
            tok = int(ids[t])
            p = torch.exp(logp_vec)
            ell = float(logp_vec[tok])
            delta_vec = logp_vec - bos_logp
            delta = float(delta_vec[tok])
            mu = float(torch.sum(p * logp_vec))
            sd = math.sqrt(max(float(torch.sum(p * (logp_vec - mu) ** 2)), 1e-8))
            mu_d = float(torch.sum(p * delta_vec))
            sd_d = math.sqrt(max(float(torch.sum(p * (delta_vec - mu_d) ** 2)), 1e-8))
            u_val = math.log(1.0 + float(t - s)) / math.log(float(t + 1))
            obs_u[t - 1].append(u_val)
            obs_c[t - 1].append(np.array([ell, delta, (ell - mu) / sd, (delta - mu_d) / sd_d], dtype=np.float32))

        for s in starts:
            seq = torch.tensor([ids[s:]], dtype=torch.long, device=device)
            logits = model(seq).logits[0, :-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            for offset in range(logp.shape[0]):
                t = s + offset + 1
                record_cell(s, t, logp[offset])

        if n_anchors is not None:
            for lag in local_lags:
                for t in range(lag, T):
                    s = t - lag
                    if s in starts:
                        continue
                    seq = torch.tensor([ids[s:t]], dtype=torch.long, device=device)
                    logp = torch.log_softmax(model(seq).logits[0, -1].float(), dim=-1)
                    record_cell(s, t, logp)

    u_grid = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    tensor = np.zeros((4, grid_size, T - 1), dtype=np.float32)
    mask = np.zeros((1, grid_size, T - 1), dtype=bool)
    for col in range(T - 1):
        if not obs_u[col]:
            continue
        order = np.argsort(obs_u[col])
        us = np.asarray(obs_u[col], dtype=np.float64)[order]
        cs = np.asarray(obs_c[col], dtype=np.float64)[order]
        for ch in range(4):
            tensor[ch, :, col] = np.interp(u_grid, us, cs[:, ch], left=cs[0, ch], right=cs[-1, ch]).astype(np.float32)
        mask[0, :, col] = True
    return tensor, mask
