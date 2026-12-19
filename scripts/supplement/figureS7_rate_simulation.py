"""Reproduce Figure S7: Controlled spectral-rate and squared-projection simulation."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import FIG_OUT_DIR
from lar.plots.style import save, setup_style
from lar.spectra import run_projection_simulation, run_sample_size_simulation


def main() -> None:
    setup_style()
    res_a = run_sample_size_simulation(n_rep=15)
    res_b = run_projection_simulation(n_rep=15)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    ax = axes[0]
    for nu, color in ((1.5, "#277DA1"), (2.0, "#D1495B")):
        d = res_a[nu]
        ax.errorbar(
            d["n_grid"], d["mean"], yerr=d["se"], fmt="o-", color=color, capsize=3,
            label=f"$\\nu={nu}$ empirical (slope $-{d['emp_slope']:.2f}$)",
        )
        anchor = d["mean"][2] / d["theo"][2]
        ax.loglog(
            d["n_grid"], anchor * d["theo"], "--", color=color, alpha=0.8,
            label=f"$\\nu={nu}$ theory (slope $-{d['theo_slope']:.2f}$)",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample size $n$")
    ax.set_ylabel(r"Squared prediction error $\mathbb{E}\|\widehat{\eta}-\eta_0\|_{P_\Phi}^2$")
    ax.set_title("A. Sample-Size Rate Check (Theorem 2)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    R = res_b["R_grid"]
    ax.errorbar(R, res_b["proj_mean"], yerr=res_b["proj_se"], fmt="s-", color="#2A9D6F", capsize=3, label="Squared-projection LAR-2")
    ax.axhline(res_b["full_mean"], color="black", linestyle="--", label="Unrestricted quadratic fit")
    ax.axhspan(res_b["full_mean"] - res_b["full_se"], res_b["full_mean"] + res_b["full_se"], color="black", alpha=0.12)
    ex0 = max(float(res_b["proj_mean"][0] - res_b["full_mean"]), 1e-4)
    ax.plot(R, res_b["full_mean"] + ex0 * (R[0] / R), ":", color="#D1495B", label=r"Unrestricted $+ c/R$ reference")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of squared projections $R$")
    ax.set_ylabel(r"Squared prediction error $\mathbb{E}\|\widehat{\eta}_{d,R,\lambda}-\eta_0\|_{P_\Phi}^2$")
    ax.set_title("B. Projection Error vs. Unrestricted Fit (Theorem 3)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    save(fig, "rate_simulation", FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'rate_simulation.pdf'}")


if __name__ == "__main__":
    main()
