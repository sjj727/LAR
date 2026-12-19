"""Reproduce Figure S6: Empirical covariance spectra vs. product-spectrum envelope."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import DATA_SPECS, FIG_OUT_DIR, FIXED
from lar.model import hat_basis, likelihood_state, path_embedding, rff_parameters, state_features, state_location_scale
from lar.plots.style import save, setup_style


def _fit_slope(vals: np.ndarray, start: int = 3, end: int = 150) -> float:
    vals = vals[vals > 1e-12]
    idx = np.arange(start, min(end, len(vals)))
    return float(-np.polyfit(np.log(idx + 1.0), np.log(vals[idx]), 1)[0])


def main() -> None:
    missing = [s.cache for s in DATA_SPECS if not s.cache.exists()]
    if missing:
        print("Aligned .npz caches not found in data/aligned/:")
        for p in missing:
            print(f"  {p}")
        print("Place aligned caches in data/aligned/ or generate them with scripts/extract_arrays.py.")
        return

    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    rng = np.random.default_rng(42)

    for row, spec in enumerate(DATA_SPECS):
        d = np.load(spec.cache)
        tensor, mask = d["tensor"], d["mask"].astype(bool)
        n = tensor.shape[0]
        state = likelihood_state(tensor, mask, FIXED.state_spec)
        valid = mask[:, 0]
        center, scale = state_location_scale(state, valid, np.arange(n))
        omega, phase = rff_parameters(state.shape[-1], FIXED.state_frequencies, FIXED.bandwidths, FIXED.seed)
        r_basis = hat_basis(np.linspace(0.0, 1.0, state.shape[1]), FIXED.r_basis)

        mean_paths, sampled = [], []
        for i in range(n):
            feat = state_features(state[i], center, scale, omega, phase)
            emb, tok_valid = path_embedding(feat, valid[i], r_basis)
            vals = emb[tok_valid]
            if vals.shape[0] == 0:
                continue
            mean_paths.append(vals.mean(axis=0))
            sel = rng.choice(vals.shape[0], size=min(20, vals.shape[0]), replace=False)
            sampled.append(vals[sel])

        mean_paths = np.asarray(mean_paths, dtype=np.float64)
        sampled = np.vstack(sampled).astype(np.float64)
        w_mean = sampled.mean(axis=0)

        _, s_path, vt_path = np.linalg.svd(sampled - w_mean, full_matrices=False)
        eig_path = (s_path ** 2) / (sampled.shape[0] - 1)
        _, s_p1, _ = np.linalg.svd(mean_paths - mean_paths.mean(axis=0, keepdims=True), full_matrices=False)
        eig_p1 = (s_p1 ** 2) / (mean_paths.shape[0] - 1)

        K = 35
        V_K = vt_path[:K].T
        iu = np.triu_indices(K)
        sym = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        phi2 = []
        for i in range(n):
            feat = state_features(state[i], center, scale, omega, phase)
            emb, tok_valid = path_embedding(feat, valid[i], r_basis)
            vals = emb[tok_valid].astype(np.float64)
            if vals.shape[0] == 0:
                continue
            coords = (vals - w_mean) @ V_K
            Q = (coords.T @ coords) / float(vals.shape[0])
            phi2.append(Q[iu] * sym)
        phi2 = np.asarray(phi2, dtype=np.float64)
        _, s_p2, _ = np.linalg.svd(phi2 - phi2.mean(axis=0, keepdims=True), full_matrices=False)
        eig_p2 = (s_p2 ** 2) / (phi2.shape[0] - 1)
        prod_eigs = np.sort(np.outer(eig_path[:K], eig_path[:K])[iu])[::-1]

        ax0, ax1 = axes[row, 0], axes[row, 1]
        k1 = np.arange(1, min(200, len(eig_path)) + 1)
        ax0.loglog(k1, eig_path[: len(k1)], label=f"Path $\\Sigma_W$ ($\\hat\\nu={_fit_slope(eig_path):.2f}$)")
        ax0.loglog(k1, eig_p1[: len(k1)], "--", label=f"Text $\\Phi^{{(1)}}$ ($\\hat\\nu={_fit_slope(eig_p1):.2f}$)")
        ax0.set_title(f"{spec.task.upper()} ({spec.model}): 1st-Order Spectrum")
        ax0.set_xlabel("Eigenvalue index $j$")
        ax0.set_ylabel("Eigenvalue")
        ax0.legend(frameon=False)
        ax0.grid(True, which="both", alpha=0.25)

        k2 = np.arange(1, min(250, len(eig_p2)) + 1)
        c_env = float(np.max(eig_p2[: len(k2)] / np.maximum(prod_eigs[: len(k2)], 1e-12)))
        ax1.loglog(k2, eig_p2[: len(k2)], label=f"Empirical $\\mathrm{{Cov}}(\\Phi^{{(2)}})$ (slope $-{_fit_slope(eig_p2, 5, 200):.2f}$)")
        ax1.loglog(k2, prod_eigs[: len(k2)], ":", label=f"Raw product $\\hat\\kappa_j\\hat\\kappa_k$ (slope $-{_fit_slope(prod_eigs, 5, 200):.2f}$)")
        ax1.loglog(k2, c_env * prod_eigs[: len(k2)], "--", label=f"Envelope $C_\\Gamma\\hat\\kappa_j\\hat\\kappa_k$ ($C_\\Gamma={c_env:.2f}$)")
        ax1.set_title(f"{spec.task.upper()} ({spec.model}): 2nd-Order vs Product Envelope")
        ax1.set_xlabel("Ordered pair index $\\ell$")
        ax1.set_ylabel("Eigenvalue")
        ax1.legend(frameon=False)
        ax1.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    save(fig, "spectral_diagnostics", FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'spectral_diagnostics.pdf'}")


if __name__ == "__main__":
    main()
