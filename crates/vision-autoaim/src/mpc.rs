type Vec2 = [f64; 2];
type Mat2 = [[f64; 2]; 2];
fn mv(m: &Mat2, v: Vec2) -> Vec2 {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}
fn mm(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
fn tr(m: &Mat2) -> Mat2 {
    [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
}
fn dot(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[derive(Debug, Clone)]
pub struct AxisConfig {
    pub dt: f64,
    pub horizon: usize,
    pub q: [f64; 2],
    pub r: f64,
    pub rho: f64,
    pub max_acc: f64,
    pub max_vel: f64,
}
#[derive(Debug, Clone)]
pub struct AxisSolution {
    pub x: Vec<Vec2>,
    pub u: Vec<f64>,
    pub iterations: usize,
}

/// Riccati backward pass plus ADMM on box-constrained states and inputs, the same
/// splitting strategy as TinyMPC. The horizon uses fixed-size 2-state LQI dynamics.
#[derive(Debug, Clone)]
pub struct MpcAxis {
    cfg: AxisConfig,
    a: Mat2,
    b: Vec2,
    p: Vec<Mat2>,
    k: Vec<Vec2>,
    h: Vec<f64>,
}

impl MpcAxis {
    pub fn new(cfg: AxisConfig) -> Option<Self> {
        if cfg.horizon < 3
            || !cfg.dt.is_finite()
            || cfg.dt <= 0.0
            || !cfg.r.is_finite()
            || cfg.r <= 0.0
            || !cfg.rho.is_finite()
            || cfg.rho <= 0.0
            || cfg.q.iter().any(|v| !v.is_finite() || *v < 0.0)
            || !cfg.max_acc.is_finite()
            || cfg.max_acc <= 0.0
            || !cfg.max_vel.is_finite()
            || cfg.max_vel <= 0.0
        {
            return None;
        }
        let dt = cfg.dt;
        let a = [[1.0, dt], [0.0, 1.0]];
        let b = [0.0, dt];
        let q = [[cfg.q[0] + cfg.rho, 0.0], [0.0, cfg.q[1] + cfg.rho]];
        let r = cfg.r + cfg.rho;
        let mut p = vec![[[0.0; 2]; 2]; cfg.horizon];
        let mut k = vec![[0.0; 2]; cfg.horizon - 1];
        let mut h = vec![0.0; cfg.horizon - 1];
        p[cfg.horizon - 1] = q;
        let at = tr(&a);
        for i in (0..cfg.horizon - 1).rev() {
            let pn = p[i + 1];
            let pb = mv(&pn, b);
            let hh = r + dot(b, pb);
            if !hh.is_finite() || hh <= 1e-15 {
                return None;
            }
            let pa = mm(&pn, &a);
            let atpa = mm(&at, &pa);
            let atpb = mv(&at, pb);
            // H^-1 B^T P A is the transpose of the input-dimension column A^T P B.
            let rowk = [atpb[0] / hh, atpb[1] / hh];
            // P_k = Q_eff + A^T P A - (A^T P B) K.
            let v = atpb;
            p[i] = [
                [
                    q[0][0] + atpa[0][0] - v[0] * rowk[0],
                    atpa[0][1] - v[0] * rowk[1],
                ],
                [
                    atpa[1][0] - v[1] * rowk[0],
                    q[1][1] + atpa[1][1] - v[1] * rowk[1],
                ],
            ];
            k[i] = rowk;
            h[i] = hh;
            if !p[i]
                .iter()
                .flatten()
                .chain(k[i].iter())
                .all(|x| x.is_finite())
            {
                return None;
            }
        }
        Some(Self { cfg, a, b, p, k, h })
    }

    pub fn solve(&self, x0: Vec2, xref: &[Vec2]) -> Option<AxisSolution> {
        let n = self.cfg.horizon;
        if xref.len() != n
            || x0.iter().any(|v| !v.is_finite())
            || xref.iter().flatten().any(|v| !v.is_finite())
        {
            return None;
        }
        let rho = self.cfg.rho;
        let qs = [self.cfg.q[0], self.cfg.q[1]];
        let at = tr(&self.a);
        let mut v = vec![[0.0; 2]; n];
        let mut g = vec![[0.0; 2]; n];
        let mut z = vec![0.0; n];
        let mut y = vec![0.0; n];
        let mut p_lin = vec![[0.0; 2]; n];
        let mut d = vec![0.0; n];
        let mut x = vec![[0.0; 2]; n];
        let mut u = vec![0.0; n - 1];
        let mut iterations = 0;
        let mut converged = false;
        let mut previous_v = vec![[0.0; 2]; n];
        let mut previous_z = vec![0.0; n - 1];
        for _ in 0..5000 {
            p_lin[n - 1] = [
                -2.0 * qs[0] * xref[n - 1][0] - rho * (v[n - 1][0] - g[n - 1][0]),
                -2.0 * qs[1] * xref[n - 1][1] - rho * (v[n - 1][1] - g[n - 1][1]),
            ];
            for i in (0..n - 1).rev() {
                let hh = self.h[i];
                let rlin = -rho * (z[i] - y[i]);
                let d_i =
                    0.5 * ((self.b[0] * p_lin[i + 1][0] + self.b[1] * p_lin[i + 1][1]) + rlin) / hh;
                d[i] = d_i;
                let atp = mv(&at, p_lin[i + 1]);
                let atpb = mv(
                    &at,
                    [
                        self.p[i + 1][0][1] * self.b[1],
                        self.p[i + 1][1][1] * self.b[1],
                    ],
                );
                p_lin[i] = [
                    -2.0 * qs[0] * xref[i][0] - rho * (v[i][0] - g[i][0]) + atp[0]
                        - 2.0 * atpb[0] * d_i,
                    -2.0 * qs[1] * xref[i][1] - rho * (v[i][1] - g[i][1]) + atp[1]
                        - 2.0 * atpb[1] * d_i,
                ];
                if !d_i.is_finite() || p_lin[i].iter().any(|x| !x.is_finite()) {
                    return None;
                }
            }
            x[0] = x0;
            for i in 0..n - 1 {
                let kx = self.k[i][0] * x[i][0] + self.k[i][1] * x[i][1];
                let ui = -(kx + d[i]);
                if !ui.is_finite() {
                    return None;
                }
                u[i] = ui;
                x[i + 1] = [x[i][0] + self.cfg.dt * x[i][1], x[i][1] + self.cfg.dt * ui];
            }
            let mut max_res: f64 = 0.0;
            for i in 0..n {
                let vn = [
                    x[i][0] + g[i][0],
                    (x[i][1] + g[i][1]).clamp(-self.cfg.max_vel, self.cfg.max_vel),
                ];
                g[i] = [g[i][0] + x[i][0] - vn[0], g[i][1] + x[i][1] - vn[1]];
                v[i] = vn;
            }
            for i in 0..n - 1 {
                let zn = (u[i] + y[i]).clamp(-self.cfg.max_acc, self.cfg.max_acc);
                y[i] += u[i] - zn;
                z[i] = zn;
                max_res = max_res.max((u[i] - zn).abs());
            }
            for i in 0..n {
                max_res = max_res
                    .max((x[i][0] - v[i][0]).abs())
                    .max((x[i][1] - v[i][1]).abs());
            }
            // Primal feasibility alone is misleading: on iteration one an interior
            // solution projects onto itself and has zero primal residual while its dual
            // variables still equal zero. Require dual stationarity as well.
            let mut max_dual: f64 = 0.0;
            for i in 0..n {
                max_dual = max_dual
                    .max(rho * (v[i][0] - previous_v[i][0]).abs())
                    .max(rho * (v[i][1] - previous_v[i][1]).abs());
                previous_v[i] = v[i];
            }
            for i in 0..n - 1 {
                max_dual = max_dual.max(rho * (z[i] - previous_z[i]).abs());
                previous_z[i] = z[i];
            }
            iterations += 1;
            if !max_res.is_finite() || !max_dual.is_finite() {
                return None;
            }
            if max_res < 1e-9 && max_dual < 1e-12 {
                converged = true;
                break;
            }
        }
        // A fixed-budget, non-converged split is not a trustworthy tracking solution.
        if !converged {
            return None;
        }
        // Never report the ADMM consensus copies as a physically applied trajectory.
        // Integrate the returned acceleration exactly and enforce both the acceleration
        // box and the one-step velocity-reachability interval. This guarantees that the
        // reported x[k+1] == A*x[k] + B*u[k] and that every reported velocity is feasible.
        let mut out_x = vec![[0.0; 2]; n];
        let mut out_u = Vec::with_capacity(n - 1);
        out_x[0] = x0;
        if x0[1].abs() > self.cfg.max_vel + 1e-12 {
            return None;
        }
        for i in 0..n - 1 {
            let velocity = out_x[i][1];
            let upper = ((self.cfg.max_vel - velocity) / self.cfg.dt).min(self.cfg.max_acc);
            let lower = ((-self.cfg.max_vel - velocity) / self.cfg.dt).max(-self.cfg.max_acc);
            if lower > upper {
                return None;
            }
            let applied = z[i].clamp(lower, upper);
            let next = [
                out_x[i][0] + self.cfg.dt * velocity,
                velocity + self.cfg.dt * applied,
            ];
            out_u.push(applied);
            out_x[i + 1] = next;
        }
        if out_x
            .iter()
            .flatten()
            .chain(out_u.iter())
            .all(|x| x.is_finite())
        {
            Some(AxisSolution {
                x: out_x,
                u: out_u,
                iterations,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn riccati_admm_respects_bounds_and_tracks_reference() {
        let cfg = AxisConfig {
            dt: 0.01,
            horizon: 100,
            q: [9e6, 0.0],
            r: 1.0,
            // Tuned for the large tracking weight: small enough for accurate original-cost convergence.
            rho: 5.0,
            max_acc: 50.0,
            max_vel: 8.0,
        };
        let m = MpcAxis::new(cfg).unwrap();
        let xref = vec![[0.2, 0.0]; 100];
        let sol = m.solve([0.0, 0.0], &xref).unwrap();
        assert_eq!(sol.x.len(), 100);
        assert_eq!(sol.u.len(), 99);
        assert!(sol.iterations <= 5000);
        assert!(sol.u.iter().all(|u| u.abs() <= 50.0 + 1e-10));
        assert!(sol.x.iter().all(|x| x[1].abs() <= 8.0 + 1e-10));
        assert!((sol.x.last().unwrap()[0] - 0.2).abs() < (0.0_f64 - 0.2).abs());
        assert!(sol.x.iter().flatten().all(|v| v.is_finite()));
    }
    #[test]
    fn unconstrained_admm_matches_dense_finite_horizon_qp_reference() {
        use nalgebra::{DMatrix, DVector};
        let n = 8;
        let q = [12.0, 1.5];
        let r = 0.8;
        let cfg = AxisConfig {
            dt: 0.01,
            horizon: n,
            q,
            r,
            rho: 1.0,
            max_acc: 1e4,
            max_vel: 1e4,
        };
        let m = MpcAxis::new(cfg).unwrap();
        let x0 = [0.3, -0.2];
        let xref: Vec<Vec2> = (0..n)
            .map(|k| [0.1 + 0.02 * k as f64, -0.03 * k as f64])
            .collect();
        let sol = m.solve(x0, &xref).unwrap();
        let variables = n - 1;
        let mut jx = DMatrix::<f64>::zeros(2 * n, variables);
        let mut free = vec![[0.0; 2]; n];
        free[0] = x0;
        for k in 1..n {
            free[k] = mv(&m.a, free[k - 1]);
        }
        for j in 0..variables {
            let mut effect = m.b;
            for k in (j + 1)..n {
                jx[(2 * k, j)] = effect[0];
                jx[(2 * k + 1, j)] = effect[1];
                effect = mv(&m.a, effect);
            }
        }
        let residual: Vec<f64> = (0..n)
            .flat_map(|k| [free[k][0] - xref[k][0], free[k][1] - xref[k][1]])
            .collect();
        // Build J^T W J + R I independently of the Riccati recursion.
        let mut normal = DMatrix::<f64>::zeros(variables, variables);
        let mut rhs = DVector::<f64>::zeros(variables);
        for a in 0..variables {
            for row in 0..2 * n {
                rhs[a] -= jx[(row, a)] * q[row % 2] * residual[row];
            }
            for b in 0..variables {
                let mut v = 0.0;
                for row in 0..2 * n {
                    v += jx[(row, a)] * q[row % 2] * jx[(row, b)];
                }
                normal[(a, b)] = v;
            }
            normal[(a, a)] += r;
        }
        let reference_u = normal.lu().solve(&rhs).unwrap();
        let mut reference_x = vec![[0.0; 2]; n];
        reference_x[0] = x0;
        for k in 1..n {
            let mut x = free[k][0];
            let mut v = free[k][1];
            for j in 0..variables {
                x += jx[(2 * k, j)] * reference_u[j];
                v += jx[(2 * k + 1, j)] * reference_u[j];
            }
            reference_x[k] = [x, v];
        }
        let max_u_error = sol
            .u
            .iter()
            .zip(reference_u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_x_error = sol
            .x
            .iter()
            .zip(reference_x.iter())
            .flat_map(|(a, b)| [(a[0] - b[0]).abs(), (a[1] - b[1]).abs()])
            .fold(0.0_f64, f64::max);
        assert!(
            max_u_error < 5e-3,
            "ADMM control differs from dense finite-horizon QP optimum: {max_u_error}"
        );
        assert!(
            max_x_error < 5e-3,
            "ADMM state differs from dense finite-horizon QP optimum: {max_x_error}"
        );
    }
    #[test]
    fn returned_bounded_trajectory_obeys_exact_dynamics_and_both_limits() {
        // (max_acc, max_vel, reference): first and third are genuinely acceleration-limited.
        for (max_acc, max_vel, xref_value) in [
            (50.0, 8.0, [0.2, 0.0]),
            (50.0, 8.0, [0.02, 0.4]),
            (100.0, 6.0, [-0.02, 0.0]),
        ] {
            let cfg = AxisConfig {
                dt: 0.01,
                horizon: 100,
                q: [9e6, 0.0],
                r: 1.0,
                rho: 5.0,
                max_acc,
                max_vel,
            };
            let m = MpcAxis::new(cfg).unwrap();
            let sol = m.solve([0.0, 0.0], &vec![xref_value; 100]).unwrap();
            assert_eq!(sol.x[0], [0.0, 0.0]);
            assert!(sol.iterations <= 5000);
            assert!(sol.u.iter().all(|u| u.abs() <= max_acc + 1e-9));
            assert!(sol.x.iter().all(|x| x[1].abs() <= max_vel + 1e-9));
            for i in 0..99 {
                let predicted = [
                    sol.x[i][0] + 0.01 * sol.x[i][1],
                    sol.x[i][1] + 0.01 * sol.u[i],
                ];
                assert!((sol.x[i + 1][0] - predicted[0]).abs() < 1e-12);
                assert!((sol.x[i + 1][1] - predicted[1]).abs() < 1e-12);
            }
            assert!(
                sol.x[99][0] * xref_value[0] > 0.0
                    && sol.x[99][0].abs() > 0.5 * xref_value[0].abs(),
                "feasible case must make progress toward the reference"
            );
            assert!(
                sol.u.iter().any(|u| u.abs() > 1.0),
                "constraints must actually be active in this fixture"
            );
        }
        // Tight velocity limits and distant steps do not truly converge within the budget
        // for this fixed rho. They must report failure, never a feasible-looking detour.
        for (max_vel, xref_value) in [(2.5, [0.2, 0.0]), (0.2, [0.02, 0.4]), (8.0, [1.5, 0.0])] {
            let cfg = AxisConfig {
                dt: 0.01,
                horizon: 100,
                q: [9e6, 0.0],
                r: 1.0,
                rho: 5.0,
                max_acc: 50.0,
                max_vel,
            };
            let m = MpcAxis::new(cfg).unwrap();
            assert!(
                m.solve([0.0, 0.0], &vec![xref_value; 100]).is_none(),
                "non-converged hard case {max_vel} {xref_value:?} must fail closed"
            );
        }
        let cfg = AxisConfig {
            dt: 0.01,
            horizon: 100,
            q: [9e6, 0.0],
            r: 1.0,
            rho: 5.0,
            max_acc: 50.0,
            max_vel: 1.0,
        };
        let m = MpcAxis::new(cfg).unwrap();
        assert!(
            m.solve([0.0, 2.0], &[[0.2, 0.0]; 100]).is_none(),
            "already-infeasible initial velocity must be rejected"
        );
    }

    #[test]
    fn production_scale_solution_approaches_original_cost_not_penalized_surrogate() {
        use nalgebra::{DMatrix, DVector};
        let n = 100;
        let q = [9e6, 0.0];
        let r = 1.0;
        let cfg = AxisConfig {
            dt: 0.01,
            horizon: n,
            q,
            r,
            rho: 5.0,
            max_acc: 50.0,
            max_vel: 8.0,
        };
        let m = MpcAxis::new(cfg).unwrap();
        let x0 = [0.0, 0.0];
        let xref = vec![[0.01, 0.0]; n];
        let sol = m.solve(x0, &xref).unwrap();
        let variables = n - 1;
        let mut jx = DMatrix::<f64>::zeros(2 * n, variables);
        let mut free = vec![[0.0; 2]; n];
        free[0] = x0;
        for k in 1..n {
            free[k] = mv(&m.a, free[k - 1]);
        }
        for j in 0..variables {
            let mut effect = m.b;
            for k in (j + 1)..n {
                jx[(2 * k, j)] = effect[0];
                jx[(2 * k + 1, j)] = effect[1];
                effect = mv(&m.a, effect);
            }
        }
        let mut normal = DMatrix::<f64>::zeros(variables, variables);
        let mut rhs = DVector::<f64>::zeros(variables);
        for a in 0..variables {
            for row in 0..2 * n {
                rhs[a] -=
                    jx[(row, a)] * q[row % 2] * (free[row / 2][row % 2] - xref[row / 2][row % 2]);
            }
            for b in 0..variables {
                let mut v = 0.0;
                for row in 0..2 * n {
                    v += jx[(row, a)] * q[row % 2] * jx[(row, b)];
                }
                normal[(a, b)] = v;
            }
            normal[(a, a)] += r;
        }
        let optimum_u = normal.lu().solve(&rhs).unwrap();
        let mut optimum_x = free.clone();
        for k in 0..n {
            for j in 0..variables {
                optimum_x[k][0] += jx[(2 * k, j)] * optimum_u[j];
                optimum_x[k][1] += jx[(2 * k + 1, j)] * optimum_u[j];
            }
        }
        assert!(
            optimum_u.iter().all(|u| u.abs() < 50.0) && optimum_x.iter().all(|x| x[1].abs() < 8.0)
        );
        let cost = |xs: &[[f64; 2]], us: &[f64]| -> f64 {
            xs.iter()
                .enumerate()
                .map(|(k, x)| {
                    q[0] * (x[0] - xref[k][0]).powi(2) + q[1] * (x[1] - xref[k][1]).powi(2)
                })
                .sum::<f64>()
                + r * us.iter().map(|u| u * u).sum::<f64>()
        };
        let dense_cost = cost(&optimum_x, optimum_u.as_slice());
        let admm_cost = cost(&sol.x, &sol.u);
        assert!(admm_cost <= dense_cost * 1.10, "ADMM original cost {admm_cost} must approach dense finite-horizon optimum {dense_cost} (not the rho-inflated surrogate), iterations {}", sol.iterations);
        assert!(
            sol.iterations > 1,
            "dual stationarity must prevent first-iteration exit"
        );
    }

    #[test]
    fn invalid_configuration_and_reference_are_rejected() {
        let bad = AxisConfig {
            dt: 0.01,
            horizon: 2,
            q: [1.0, 0.0],
            r: 1.0,
            rho: 1.0,
            max_acc: 1.0,
            max_vel: 1.0,
        };
        assert!(MpcAxis::new(bad).is_none());
        let cfg = AxisConfig {
            dt: 0.01,
            horizon: 10,
            q: [1.0, 0.0],
            r: 1.0,
            rho: 1.0,
            max_acc: 1.0,
            max_vel: 1.0,
        };
        let m = MpcAxis::new(cfg).unwrap();
        assert!(m.solve([0.0, 0.0], &[[0.0, 0.0]; 9]).is_none());
        assert!(m.solve([f64::NAN, 0.0], &[[0.0, 0.0]; 10]).is_none());
    }
}
