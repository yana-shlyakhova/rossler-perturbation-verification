#!/usr/bin/env python3
# Copyright 2026 Yana Shlyakhova
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import numpy as np
import matplotlib.pyplot as plt


def rossler_rhs(state, a=0.2, b=0.2, c=5.7):
    """Unperturbed Rossler vector field in R^3."""
    x, y, z = state
    return np.array([
        -y - z,
        x + a * y,
        b + z * (x - c),
    ], dtype=float)


def lorenz_rhs(state, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    """Classical Lorenz vector field in R^3."""
    x, y, z = state
    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z,
    ], dtype=float)


def rk4_step(rhs_fn, state, dt, perturbation=None):
    """Single explicit RK4 step with optional bounded perturbation vector."""
    pert = np.zeros(3, dtype=float) if perturbation is None else perturbation

    def field(s):
        return rhs_fn(s) + pert

    k1 = field(state)
    k2 = field(state + 0.5 * dt * k1)
    k3 = field(state + 0.5 * dt * k2)
    k4 = field(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_comparison(dt=0.04, n_steps=2500, eps=0.05, init_shift=1e-6, out_path="figures/rossler_vs_lorenz_rk4.png"):
    """Integrate Rossler and Lorenz with RK4 at dt=0.04 and save comparison figure."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    time_axis = np.arange(n_steps + 1) * dt

    # Initial states near respective attractors
    r_base = np.array([0.1, 0.0, 0.1], dtype=float)
    r_pert = r_base.copy()
    r_twin = r_base + np.array([init_shift, 0.0, 0.0], dtype=float)

    l_base = np.array([1.0, 1.0, 1.0], dtype=float)
    l_pert = l_base.copy()
    l_twin = l_base + np.array([init_shift, 0.0, 0.0], dtype=float)

    r_base_hist = np.zeros((n_steps + 1, 3), dtype=float)
    r_pert_hist = np.zeros((n_steps + 1, 3), dtype=float)
    r_div = np.zeros(n_steps + 1, dtype=float)

    l_base_hist = np.zeros((n_steps + 1, 3), dtype=float)
    l_pert_hist = np.zeros((n_steps + 1, 3), dtype=float)
    l_div = np.zeros(n_steps + 1, dtype=float)

    r_base_hist[0], r_pert_hist[0] = r_base, r_pert
    l_base_hist[0], l_pert_hist[0] = l_base, l_pert
    r_div[0] = np.linalg.norm(r_twin - r_base)
    l_div[0] = np.linalg.norm(l_twin - l_base)

    for k in range(n_steps):
        tau = k * dt
        # Smooth tanh-bounded perturbation delta(t) in (-1, 1)^3
        raw_signal = np.array([
            1.4 * np.sin(0.7 * tau),
            1.2 * np.cos(0.5 * tau),
            1.1 * np.sin(0.9 * tau + 0.4),
        ], dtype=float)
        delta_t = np.tanh(raw_signal)
        pert_vec = eps * delta_t

        r_base = rk4_step(rossler_rhs, r_base, dt)
        r_pert = rk4_step(rossler_rhs, r_pert, dt, perturbation=pert_vec)
        r_twin = rk4_step(rossler_rhs, r_twin, dt)

        l_base = rk4_step(lorenz_rhs, l_base, dt)
        l_pert = rk4_step(lorenz_rhs, l_pert, dt, perturbation=pert_vec)
        l_twin = rk4_step(lorenz_rhs, l_twin, dt)

        r_base_hist[k + 1], r_pert_hist[k + 1] = r_base, r_pert
        l_base_hist[k + 1], l_pert_hist[k + 1] = l_base, l_pert
        r_div[k + 1] = np.linalg.norm(r_twin - r_base)
        l_div[k + 1] = np.linalg.norm(l_twin - l_base)

    # Normalize drift by characteristic attractor RMS radius
    r_scale = np.sqrt(np.mean(np.sum((r_base_hist - np.mean(r_base_hist, axis=0)) ** 2, axis=1)))
    l_scale = np.sqrt(np.mean(np.sum((l_base_hist - np.mean(l_base_hist, axis=0)) ** 2, axis=1)))

    r_norm_drift = np.linalg.norm(r_pert_hist - r_base_hist, axis=1) / r_scale
    l_norm_drift = np.linalg.norm(l_pert_hist - l_base_hist, axis=1) / l_scale

    threshold_val = 1e4 * init_shift  # 1e-2 when init_shift = 1e-6

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=300)

    # Panel (a): Normalized perturbation drift
    axes[0].plot(time_axis, r_norm_drift, label="Rossler (a=0.2, b=0.2, c=5.7)", linewidth=1.5)
    axes[0].plot(time_axis, l_norm_drift, label="Lorenz (sigma=10, rho=28, beta=8/3)", linewidth=1.4, linestyle="--", alpha=0.85)
    axes[0].set_title(f"(a) Normalized Drift under Bounded Perturbation (dt={dt})")
    axes[0].set_xlabel("Time tau")
    axes[0].set_ylabel("||x_pert - x_base||_2 / R_attractor")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel (b): Logarithmic twin-trajectory divergence
    axes[1].semilogy(time_axis, r_div, label="Rossler twin divergence", linewidth=1.6)
    axes[1].semilogy(time_axis, l_div, label="Lorenz twin divergence", linewidth=1.6, linestyle="--")
    axes[1].axhline(
        threshold_val,
        color="gray",
        linestyle=":",
        linewidth=1.3,
        label=f"10^4x shift ({threshold_val:.0e})",
    )
    axes[1].set_ylim(bottom=init_shift * 0.5, top=max(np.max(l_div), np.max(r_div)) * 3.0)
    axes[1].set_title(f"(b) Local Divergence from 10^-6 Shift (dt={dt})")
    axes[1].set_xlabel("Time tau")
    axes[1].set_ylabel("||x_twin - x_base||_2 (log scale)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

    r_cross = np.argmax(r_div >= threshold_val) * dt if np.any(r_div >= threshold_val) else float("nan")
    l_cross = np.argmax(l_div >= threshold_val) * dt if np.any(l_div >= threshold_val) else float("nan")
    print(f"[SAVED] {out_path}")
    print(f"  Mean normalized drift -> Rossler: {np.mean(r_norm_drift):.4f}, Lorenz: {np.mean(l_norm_drift):.4f}")
    print(f"  Time to reach 10^4x threshold ({threshold_val:.0e}) -> Rossler: {r_cross:.2f}, Lorenz: {l_cross:.2f}")


if __name__ == "__main__":
    run_comparison(dt=0.04, n_steps=2500, eps=0.05, init_shift=1e-6, out_path="figures/rossler_vs_lorenz_rk4.png")
