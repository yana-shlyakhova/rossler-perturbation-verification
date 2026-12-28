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
import math
import numpy as np


def rossler_rhs(state, a=0.2, b=0.2, c=5.7):
    """Unperturbed Rossler vector field in R^3."""
    x, y, z = state
    return np.array([
        -y - z,
        x + a * y,
        b + z * (x - c),
    ], dtype=float)


def bounded_delta(raw_mismatch):
    """Componentwise tanh mapping into (-1, 1)^3."""
    delta = np.tanh(np.asarray(raw_mismatch, dtype=float))
    assert delta.shape == (3,), "Mismatch vector must have shape (3,)"
    assert np.all(np.abs(delta) < 1.0), "Componentwise bound |delta_i| < 1 violated"
    assert np.linalg.norm(delta, ord=2) < math.sqrt(3.0), "Euclidean bound sqrt(3) violated"
    return delta


def rk4_step(rhs_fn, state, dt, eps=0.0, delta_vec=None):
    """Single explicit RK4 step with optional bounded perturbation eps * delta_vec."""
    delta = np.zeros(3, dtype=float) if delta_vec is None else np.asarray(delta_vec, dtype=float)

    def field(s):
        return rhs_fn(s) + eps * delta

    k1 = field(state)
    k2 = field(state + 0.5 * dt * k1)
    k3 = field(state + 0.5 * dt * k2)
    k4 = field(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rossler_jacobian(x, y, z, a=0.2, c=5.7):
    """Local Jacobian matrix J(x, y, z) and trace a + x - c."""
    jac = np.array([
        [0.0, -1.0, -1.0],
        [1.0, a, 0.0],
        [z, 0.0, x - c],
    ], dtype=float)
    trace = a + x - c
    return jac, trace


def verify_equilibria_and_jacobian(a=0.2, b=0.2, c=5.7):
    """Verify inner E1, outer E2 equilibria, and threshold entry (x = c, z = 0.1)."""
    discriminant = math.sqrt(c * c - 4.0 * a * b)
    z1 = (c - discriminant) / (2.0 * a)
    x1, y1 = a * z1, -z1

    z2 = (c + discriminant) / (2.0 * a)
    x2, y2 = a * z2, -z2

    e1 = np.array([x1, y1, z1], dtype=float)
    e2 = np.array([x2, y2, z2], dtype=float)
    thresh = np.array([c, 0.0, 0.1], dtype=float)

    assert np.linalg.norm(rossler_rhs(e1, a, b, c)) < 1e-12, "E1 residual too large"
    assert np.linalg.norm(rossler_rhs(e2, a, b, c)) < 1e-12, "E2 residual too large"

    jac_e1, tr_e1 = rossler_jacobian(*e1, a=a, c=c)
    jac_e2, tr_e2 = rossler_jacobian(*e2, a=a, c=c)
    jac_th, tr_th = rossler_jacobian(*thresh, a=a, c=c)

    eig_e1 = np.linalg.eigvals(jac_e1)
    eig_e2 = np.linalg.eigvals(jac_e2)
    eig_th = np.linalg.eigvals(jac_th)

    print("[PASS] Equilibria and local Jacobian check:")
    print(f"  E1 = ({x1:.6f}, {y1:.6f}, {z1:.6f}), tr(J) = {tr_e1:.4f}, eig = {np.round(eig_e1, 4)}")
    print(f"  E2 = ({x2:.6f}, {y2:.6f}, {z2:.6f}), tr(J) = {tr_e2:.4f}, eig = {np.round(eig_e2, 4)}")
    print(f"  Threshold (x={c}, z=0.1): tr(J) = {tr_th:.4f}, eig = {np.round(eig_th, 4)}")


def verify_threshold_transition(a=0.2, b=0.2, c=5.7, dt=0.04):
    """Verify Jacobian trace sign flip at x = c - a and z-excursion trigger near x ≈ c."""
    x_div_boundary = c - a  # 5.5 for a=0.2, c=5.7

    # Below divergence boundary (contraction: tr(J) < 0)
    _, tr_below = rossler_jacobian(x_div_boundary - 0.1, 0.0, 0.1, a=a, c=c)
    # Exactly at divergence boundary (zero trace: tr(J) = 0)
    _, tr_boundary = rossler_jacobian(x_div_boundary, 0.0, 0.1, a=a, c=c)
    # Between divergence boundary and threshold c (expansion: tr(J) > 0, z-rate still negative)
    _, tr_pre_thresh = rossler_jacobian(c - 0.05, 0.0, 0.1, a=a, c=c)
    # At threshold entry x = c (tr(J) = a > 0, all eigenvalues have positive real parts)
    jac_at_c, tr_at_c = rossler_jacobian(c, 0.0, 0.1, a=a, c=c)
    eig_at_c = np.linalg.eigvals(jac_at_c)

    assert tr_below < 0.0, f"Expected tr(J) < 0 below x = c - a, got {tr_below}"
    assert abs(tr_boundary) < 1e-12, f"Expected tr(J) = 0 at x = c - a, got {tr_boundary}"
    assert tr_pre_thresh > 0.0, f"Expected tr(J) > 0 above x = c - a, got {tr_pre_thresh}"
    assert math.isclose(tr_at_c, a, rel_tol=1e-12), f"Expected tr(J) = a at x = c, got {tr_at_c}"
    assert np.all(np.real(eig_at_c) > 0.0), f"Expected all positive real parts at x = c, got {eig_at_c}"

    # Verify RK4 trajectory crosses x ≈ c and triggers z-axis excursion
    state = np.array([0.1, 0.0, 0.1], dtype=float)
    z_peaks_after_c = 0
    prev_x = state[0]
    for _ in range(1500):
        state = rk4_step(lambda s: rossler_rhs(s, a=a, b=b, c=c), state, dt)
        if prev_x < c <= state[0]:
            z_peaks_after_c += 1
        prev_x = state[0]

    assert z_peaks_after_c >= 3, f"Expected recurring x ≈ c threshold crossings, got {z_peaks_after_c}"

    print("[PASS] Threshold x ≈ c and trace sign-flip check:")
    print(f"  x < c - a ({x_div_boundary - 0.1:.2f}): tr(J) = {tr_below:.4f} < 0 (volume contraction)")
    print(f"  x = c - a ({x_div_boundary:.2f}): tr(J) = {tr_boundary:.4f} (divergence boundary)")
    print(f"  x = c     ({c:.2f}): tr(J) = {tr_at_c:.4f} > 0, min Re(mu) = {np.min(np.real(eig_at_c)):.6f} > 0")
    print(f"  Upward crossings of x = {c} over 1500 RK4 steps (dt={dt}): {z_peaks_after_c}")


def verify_boundedness_and_rk4_convergence(dt=0.04, eps=0.05, a=0.2, b=0.2, c=5.7):
    """Verify boundedness under eps * delta(t) and RK4 step refinement error decay."""
    x0 = np.array([0.1, 0.0, 0.1], dtype=float)
    delta_sample = bounded_delta([2.5, -4.0, 1.2])

    # Trajectory over horizon T = 4.0 with baseline step dt = 0.04 (100 steps)
    horizon = 4.0
    n_steps = int(round(horizon / dt))
    traj = np.zeros((n_steps + 1, 3), dtype=float)
    traj[0] = x0.copy()
    for k in range(n_steps):
        traj[k + 1] = rk4_step(
            lambda s: rossler_rhs(s, a=a, b=b, c=c),
            traj[k],
            dt,
            eps=eps,
            delta_vec=delta_sample,
        )

    assert np.all(np.isfinite(traj)), "Non-finite state encountered during RK4 integration"
    max_inf_norm = float(np.max(np.abs(traj)))
    assert max_inf_norm < 100.0, f"Unexpectedly large state norm: {max_inf_norm}"

    # Step refinement check: dt, dt/2, dt/4 over horizon = 2.0
    ref_horizon = 2.0
    end_dt = x0.copy()
    for _ in range(int(round(ref_horizon / dt))):
        end_dt = rk4_step(lambda s: rossler_rhs(s, a=a, b=b, c=c), end_dt, dt, eps=eps, delta_vec=delta_sample)

    dt_half = 0.5 * dt
    end_half = x0.copy()
    for _ in range(int(round(ref_horizon / dt_half))):
        end_half = rk4_step(lambda s: rossler_rhs(s, a=a, b=b, c=c), end_half, dt_half, eps=eps, delta_vec=delta_sample)

    dt_quarter = 0.25 * dt
    end_quarter = x0.copy()
    for _ in range(int(round(ref_horizon / dt_quarter))):
        end_quarter = rk4_step(
            lambda s: rossler_rhs(s, a=a, b=b, c=c),
            end_quarter,
            dt_quarter,
            eps=eps,
            delta_vec=delta_sample,
        )

    err_coarse = np.linalg.norm(end_dt - end_quarter)
    err_fine = np.linalg.norm(end_half - end_quarter)
    ratio = err_coarse / err_fine if err_fine > 0 else float("inf")

    assert ratio > 8.0, f"RK4 refinement ratio too low: {ratio:.2f}"
    print("[PASS] Boundedness and RK4 convergence check:")
    print(f"  ||delta||_inf = {np.linalg.norm(delta_sample, np.inf):.6f} < 1.0, "
          f"||delta||_2 = {np.linalg.norm(delta_sample, 2):.6f} < {math.sqrt(3.0):.6f}")
    print(f"  Max |state| over T={horizon:.1f} (dt={dt}): {max_inf_norm:.4f}")
    print(f"  Refinement error ratio (dt -> dt/2 vs dt/4): {ratio:.2f}")


def main():
    verify_equilibria_and_jacobian(a=0.2, b=0.2, c=5.7)
    verify_threshold_transition(a=0.2, b=0.2, c=5.7, dt=0.04)
    verify_boundedness_and_rk4_convergence(dt=0.04, eps=0.05, a=0.2, b=0.2, c=5.7)
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
