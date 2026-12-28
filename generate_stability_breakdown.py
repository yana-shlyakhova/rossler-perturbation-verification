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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def rossler_rhs(state, a=0.2, b=0.2, c=5.7):
    """Canonical Rossler vector field in R^3."""
    x, y, z = state
    return np.array([
        -y - z,
        x + a * y,
        b + z * (x - c),
    ], dtype=float)


def rk4_step_time_dependent(state, tau, dt, eps, delta_fn, a=0.2, b=0.2, c=5.7):
    """Explicit RK4 step with time-varying bounded perturbation eps * delta(tau)."""
    def field(s, t_val):
        delta = np.tanh(np.asarray(delta_fn(t_val), dtype=float))
        return rossler_rhs(s, a=a, b=b, c=c) + eps * delta

    k1 = field(state, tau)
    k2 = field(state + 0.5 * dt * k1, tau + 0.5 * dt)
    k3 = field(state + 0.5 * dt * k2, tau + 0.5 * dt)
    k4 = field(state + dt * k3, tau + dt)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_regime(dt, n_steps, burn_in, eps, delta_fn, a=0.2, b=0.2, c=5.7):
    """Simulate perturbed Rossler trajectory and discard transient burn-in."""
    state = np.array([0.1, 0.0, 0.1], dtype=float)
    total_steps = n_steps + burn_in
    traj = np.zeros((n_steps, 3), dtype=float)

    for k in range(total_steps):
        tau = k * dt
        state = rk4_step_time_dependent(state, tau, dt, eps, delta_fn, a=a, b=b, c=c)
        if k >= burn_in:
            traj[k - burn_in] = state
    return traj


def generate_breakdown_figure(
    dt=0.04,
    n_steps=4500,
    burn_in=1500,
    a=0.2,
    b=0.2,
    c=5.7,
    out_path="figures/rossler_stability_breakdown_xy_xz.png",
):
    """Generate paired (x, y) and (x, z) qualitative stability breakdown plots."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Unperturbed baseline reference
    base_traj = simulate_regime(
        dt=dt,
        n_steps=n_steps,
        burn_in=burn_in,
        eps=0.0,
        delta_fn=lambda t: [0.0, 0.0, 0.0],
        a=a,
        b=b,
        c=c,
    )

    # Regime (a): Excessive perturbation scale eps comparable to c
    excess_eps_traj = simulate_regime(
        dt=dt,
        n_steps=n_steps,
        burn_in=burn_in,
        eps=2.4,
        delta_fn=lambda t: [1.5 * np.sin(0.8 * t), 1.5 * np.cos(0.6 * t), 1.2 * np.sin(0.5 * t)],
        a=a,
        b=b,
        c=c,
    )

    # Regime (b): Persistent unidirectional bias shift in delta_i(t)
    bias_traj = simulate_regime(
        dt=dt,
        n_steps=n_steps,
        burn_in=burn_in,
        eps=0.85,
        delta_fn=lambda t: [2.2 + 0.2 * np.sin(0.4 * t), -2.0 + 0.2 * np.cos(0.4 * t), 1.8],
        a=a,
        b=b,
        c=c,
    )

    # Regime (c): High-frequency modulation faster than dissipative relaxation
    hf_traj = simulate_regime(
        dt=dt,
        n_steps=n_steps,
        burn_in=burn_in,
        eps=1.35,
        delta_fn=lambda t: [
            2.5 * np.sin(38.0 * t),
            2.5 * np.cos(41.0 * t),
            2.0 * np.sin(35.0 * t),
        ],
        a=a,
        b=b,
        c=c,
    )

    regimes = [
        ("(a) Excessive Scale (eps = 2.4)", excess_eps_traj, "#d95f02"),
        ("(b) Unidirectional Bias Shift", bias_traj, "#7570b3"),
        ("(c) High-Frequency Modulation", hf_traj, "#e7298a"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(11.5, 11.0), dpi=300)

    for row_idx, (label, traj, color) in enumerate(regimes):
        ax_xy = axes[row_idx, 0]
        ax_xz = axes[row_idx, 1]

        # Left column: (x, y) spiral projection
        ax_xy.plot(base_traj[:, 0], base_traj[:, 1], color="#666666", linewidth=0.7, alpha=0.45, label="Unperturbed baseline")
        ax_xy.plot(traj[:, 0], traj[:, 1], color=color, linewidth=0.85, alpha=0.88, label=label)
        ax_xy.axvline(c, color="black", linestyle="--", linewidth=0.9, alpha=0.7, label=f"Threshold x = c ({c})")
        ax_xy.set_title(f"{label} — (x, y) Projection", fontsize=10)
        ax_xy.set_xlabel("x")
        ax_xy.set_ylabel("y")
        ax_xy.grid(True, alpha=0.25)
        ax_xy.legend(loc="upper left", fontsize=7.5)

        # Right column: (x, z) threshold excursion projection
        ax_xz.plot(base_traj[:, 0], base_traj[:, 2], color="#666666", linewidth=0.7, alpha=0.45, label="Unperturbed baseline")
        ax_xz.plot(traj[:, 0], traj[:, 2], color=color, linewidth=0.85, alpha=0.88, label=label)
        ax_xz.axvline(c, color="black", linestyle="--", linewidth=0.9, alpha=0.7, label=f"Threshold x = c ({c})")
        ax_xz.set_title(f"{label} — (x, z) Excursion Profile", fontsize=10)
        ax_xz.set_xlabel("x")
        ax_xz.set_ylabel("z")
        ax_xz.grid(True, alpha=0.25)
        ax_xz.legend(loc="upper left", fontsize=7.5)

        # Add inset zoom on (x, y) in row (c) to resolve fine-scale spiral ripples
        if row_idx == 2:
            ax_ins = inset_axes(ax_xy, width="36%", height="36%", loc="lower right", borderpad=1.4)
            ax_ins.plot(base_traj[:, 0], base_traj[:, 1], color="#666666", linewidth=0.7, alpha=0.5)
            ax_ins.plot(traj[:, 0], traj[:, 1], color=color, linewidth=0.9, alpha=0.95)
            ax_ins.set_xlim(-6.5, -2.0)
            ax_ins.set_ylim(-5.5, -1.0)
            ax_ins.set_title("Spiral ripple zoom", fontsize=7.5)
            ax_ins.tick_params(labelsize=6.5)
            ax_ins.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    generate_breakdown_figure(
        dt=0.04,
        n_steps=4500,
        burn_in=1500,
        a=0.2,
        b=0.2,
        c=5.7,
        out_path="figures/rossler_stability_breakdown_xy_xz.png",
    )
