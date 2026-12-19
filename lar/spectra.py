"""Empirical spectral diagnostics and controlled spectral-rate simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_ridge_logistic_newton(
    X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 25, tol: float = 1e-7
) -> Tuple[float, np.ndarray]:
    """Solve ridge logistic regression with an unpenalized intercept via Newton's method."""
    n, p = X.shape
    alpha = 0.0
    beta = np.zeros(p, dtype=np.float64)
    use_dual = p > n
    G_n = X @ X.T if use_dual else None

    for _ in range(max_iter):
        eta = alpha + X @ beta
        prob = _sigmoid(eta)
        w = np.maximum(prob * (1.0 - prob), 1e-8)
        g_a = float(np.mean(prob - y))
        g_b = (X.T @ (prob - y)) / n + lam * beta
        if max(abs(g_a), float(np.max(np.abs(g_b)))) < tol:
            break

        if not use_dual:
            Xw = X * w[:, None]
            H = np.empty((p + 1, p + 1), dtype=np.float64)
            H[0, 0] = float(np.mean(w))
            h_ab = np.sum(Xw, axis=0) / n
            H[0, 1:] = h_ab
            H[1:, 0] = h_ab
            H[1:, 1:] = (X.T @ Xw) / n + lam * np.eye(p)
            step = np.linalg.solve(H, np.concatenate(([g_a], g_b)))
            d_a, d_b = float(step[0]), step[1:]
        else:
            M = G_n + np.diag((n * lam) / w)
            L_M = np.linalg.cholesky(M)

            def solve_hbb(v: np.ndarray) -> np.ndarray:
                tmp = np.linalg.solve(L_M.T, np.linalg.solve(L_M, X @ v))
                return (v - X.T @ tmp) / lam

            h_ab = (X.T @ w) / n
            h_aa = float(np.mean(w))
            u1 = solve_hbb(h_ab)
            u2 = solve_hbb(g_b)
            d_a = float((g_a - h_ab @ u2) / (h_aa - h_ab @ u1))
            d_b = u2 - u1 * d_a

        cur = float(np.mean(np.logaddexp(0.0, eta) - y * eta)) + 0.5 * lam * float(beta @ beta)
        step_size = 1.0
        for _ in range(10):
            a_new = alpha - step_size * d_a
            b_new = beta - step_size * d_b
            eta_new = a_new + X @ b_new
            nxt = float(np.mean(np.logaddexp(0.0, eta_new) - y * eta_new)) + 0.5 * lam * float(b_new @ b_new)
            if nxt <= cur + 1e-10:
                alpha, beta = a_new, b_new
                break
            step_size *= 0.5
        else:
            alpha -= step_size * d_a
            beta -= step_size * d_b
    return alpha, beta


def _generate_paths(
    n: int, D: int, T: int, nu: float, rho: float, rng: np.random.Generator
) -> np.ndarray:
    sqrt_kappa = np.arange(1, D + 1, dtype=np.float64) ** (-0.5 * nu)
    eps = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(n, T, D))
    xi = np.empty_like(eps)
    xi[:, 0, :] = eps[:, 0, :]
    scale = np.sqrt(1.0 - rho ** 2)
    for t in range(1, T):
        xi[:, t, :] = rho * xi[:, t - 1, :] + scale * eps[:, t, :]
    return xi * sqrt_kappa[None, None, :]


def _build_exact_features(W: np.ndarray) -> np.ndarray:
    _, T, D = W.shape
    phi1 = W.mean(axis=1)
    Q = np.einsum("nti,ntj->nij", W, W) / float(T)
    iu = np.triu_indices(D)
    sym = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    phi2 = Q[:, iu[0], iu[1]] * sym[None, :]
    return np.hstack([phi1, phi2])


def _make_population_theta(D: int, rng: np.random.Generator) -> np.ndarray:
    iu = np.triu_indices(D)
    b1 = rng.choice([-1.0, 1.0], size=D) * (np.arange(1, D + 1) ** (-0.6))
    b2 = rng.choice([-1.0, 1.0], size=iu[0].size) * ((iu[0] + 1.0) * (iu[1] + 1.0)) ** (-0.6)
    theta = np.concatenate([b1, b2])
    return theta / np.linalg.norm(theta) * 3.0


def run_sample_size_simulation(n_rep: int = 15) -> Dict[float, Dict[str, object]]:
    D, T, rho, n_test = 28, 12, 0.5, 4000
    n_grid = [100, 200, 400, 800, 1600, 3200]
    out: Dict[float, Dict[str, object]] = {}

    for nu in (1.5, 2.0):
        rng_pop = np.random.default_rng(100 + int(nu * 10))
        theta0 = _make_population_theta(D, rng_pop)
        X_test_raw = _build_exact_features(_generate_paths(n_test, D, T, nu, rho, rng_pop))
        mu_pop = X_test_raw.mean(axis=0, keepdims=True)
        X_test = X_test_raw - mu_pop
        eta0_test = X_test @ theta0

        means, ses = [], []
        for n in n_grid:
            lam = 0.15 * ((np.log(np.e * n) / n) ** (nu / (nu + 1.0)))
            errs = []
            for r in range(n_rep):
                rng = np.random.default_rng(1000 * int(nu * 10) + n * 31 + r)
                X_tr = _build_exact_features(_generate_paths(n, D, T, nu, rho, rng)) - mu_pop
                y_tr = (rng.uniform(size=n) < _sigmoid(X_tr @ theta0)).astype(np.float64)
                a_hat, b_hat = fit_ridge_logistic_newton(X_tr, y_tr, lam)
                errs.append(float(np.mean((a_hat + X_test @ b_hat - eta0_test) ** 2)))
            means.append(float(np.mean(errs)))
            ses.append(float(np.std(errs, ddof=1) / np.sqrt(n_rep)))

        theo = np.array([(np.log(np.e * n) / n) ** (nu / (nu + 1.0)) for n in n_grid])
        out[nu] = {
            "n_grid": np.array(n_grid),
            "mean": np.array(means),
            "se": np.array(ses),
            "theo": theo,
            "emp_slope": float(-np.polyfit(np.log(n_grid), np.log(means), 1)[0]),
            "theo_slope": float(-np.polyfit(np.log(n_grid), np.log(theo), 1)[0]),
        }
    return out


def run_projection_simulation(n_rep: int = 15) -> Dict[str, object]:
    D, T, nu, rho = 30, 12, 1.5, 0.5
    n_train, n_test = 2000, 4000
    R_grid = [16, 32, 64, 128, 256, 512, 1024]
    lam = 0.15 * ((np.log(np.e * n_train) / n_train) ** (nu / (nu + 1.0)))

    rng_pop = np.random.default_rng(777)
    theta0 = _make_population_theta(D, rng_pop)
    W_test = _generate_paths(n_test, D, T, nu, rho, rng_pop)
    X_test_raw = _build_exact_features(W_test)
    mu_exact = X_test_raw.mean(axis=0, keepdims=True)
    X_test_exact = X_test_raw - mu_exact
    eta0_test = X_test_exact @ theta0

    full_mses: List[float] = []
    proj_mses: Dict[int, List[float]] = {R: [] for R in R_grid}

    for r in range(n_rep):
        rng = np.random.default_rng(9000 + r)
        W_tr = _generate_paths(n_train, D, T, nu, rho, rng)
        X_tr_exact = _build_exact_features(W_tr) - mu_exact
        y_tr = (rng.uniform(size=n_train) < _sigmoid(X_tr_exact @ theta0)).astype(np.float64)

        a_full, b_full = fit_ridge_logistic_newton(X_tr_exact, y_tr, lam)
        full_mses.append(float(np.mean((a_full + X_test_exact @ b_full - eta0_test) ** 2)))

        phi1_tr = W_tr.mean(axis=1)
        phi1_te = W_test.mean(axis=1)
        mu1 = phi1_te.mean(axis=0, keepdims=True)
        phi1_tr_c, phi1_te_c = phi1_tr - mu1, phi1_te - mu1

        for R in R_grid:
            A = rng.normal(size=(D, R))
            A = A / np.linalg.norm(A, axis=0, keepdims=True) * np.sqrt(D)
            sq_tr = np.mean(np.square(np.einsum("ntd,dr->ntr", W_tr, A)), axis=1) / np.sqrt(R)
            sq_te = np.mean(np.square(np.einsum("ntd,dr->ntr", W_test, A)), axis=1) / np.sqrt(R)
            mu_sq = sq_te.mean(axis=0, keepdims=True)
            Z_tr = np.hstack([phi1_tr_c, sq_tr - mu_sq])
            Z_te = np.hstack([phi1_te_c, sq_te - mu_sq])
            a_p, b_p = fit_ridge_logistic_newton(Z_tr, y_tr, lam)
            proj_mses[R].append(float(np.mean((a_p + Z_te @ b_p - eta0_test) ** 2)))

    full_arr = np.array(full_mses)
    return {
        "R_grid": np.array(R_grid),
        "full_mean": float(np.mean(full_arr)),
        "full_se": float(np.std(full_arr, ddof=1) / np.sqrt(n_rep)),
        "proj_mean": np.array([float(np.mean(proj_mses[R])) for R in R_grid]),
        "proj_se": np.array([float(np.std(proj_mses[R], ddof=1) / np.sqrt(n_rep)) for R in R_grid]),
        "excess": np.array([float(np.mean(np.array(proj_mses[R]) - full_arr)) for R in R_grid]),
    }
