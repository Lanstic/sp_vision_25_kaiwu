use crate::armor::{Armor, ArmorName, ArmorPriority, ArmorType};
use nalgebra::{DMatrix, DVector, Vector3, Vector4};
use vision_core::{
    ekf::ExtendedKalmanFilter,
    math::{limit_rad, smooth_scale, xyz2ypd, xyz2ypd_jacobian},
    time::Nanos,
};

pub const STATE_DIM: usize = 11;

/// Vehicle-level EKF state: [x,vx,y,vy,z,vz,angle,omega,r,l,h].
#[derive(Debug, Clone)]
pub struct Target {
    pub name: ArmorName,
    pub armor_type: ArmorType,
    pub priority: ArmorPriority,
    pub jumped: bool,
    pub last_id: usize,
    pub armor_num: usize,
    pub frame_time: Nanos,
    pub ekf: ExtendedKalmanFilter,
    switch_count: i32,
    update_count: i32,
    is_switch: bool,
    is_converged: bool,
    seen_armor_ids: u32,
    prediction_failed: bool,
}

impl Target {
    pub fn from_armor(
        armor: &Armor,
        t: Nanos,
        radius: f64,
        armor_num: usize,
        p_diag: &[f64; STATE_DIM],
    ) -> Option<Self> {
        if !armor.solved || armor_num == 0 || !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let xyz = armor.xyz_in_world;
        let ypr = armor.ypr_in_world;
        let r = radius;
        let x0 = DVector::from_vec(vec![
            xyz.x + r * ypr.x.cos(),
            0.0,
            xyz.y + r * ypr.x.sin(),
            0.0,
            xyz.z,
            0.0,
            limit_rad(ypr.x),
            0.0,
            r,
            0.0,
            0.0,
        ]);
        let p = DMatrix::from_diagonal(&DVector::from_row_slice(p_diag));
        Some(Self {
            name: armor.name,
            armor_type: armor.armor_type,
            priority: armor.priority,
            jumped: false,
            last_id: 0,
            armor_num,
            frame_time: t,
            ekf: ExtendedKalmanFilter::new(x0, p),
            switch_count: 0,
            update_count: 0,
            is_switch: false,
            is_converged: false,
            seen_armor_ids: 0,
            prediction_failed: false,
        })
    }

    pub fn manual(x: f64, angular_velocity: f64, radius: f64, h: f64) -> Self {
        let x0 = DVector::from_vec(vec![
            x,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            angular_velocity,
            radius,
            0.0,
            h,
        ]);
        let p = DMatrix::zeros(STATE_DIM, STATE_DIM);
        let high = Target {
            name: ArmorName::One,
            armor_type: ArmorType::Small,
            priority: ArmorPriority::Fifth,
            jumped: false,
            last_id: 0,
            armor_num: 4,
            frame_time: Nanos::default(),
            ekf: ExtendedKalmanFilter::new(x0, p),
            switch_count: 0,
            update_count: 0,
            is_switch: false,
            is_converged: false,
            seen_armor_ids: 0,
            prediction_failed: false,
        };
        Self {
            priority: ArmorPriority::Fifth,
            ..high
        }
    }

    pub fn state(&self) -> &DVector<f64> {
        &self.ekf.x
    }
    pub fn frame_time(&self) -> Nanos {
        self.frame_time
    }

    pub fn predict_dt(&mut self, dt: f64) {
        if !dt.is_finite() || dt.abs() > 2.0 {
            return;
        }
        let mut f_mat = DMatrix::<f64>::identity(STATE_DIM, STATE_DIM);
        f_mat[(0, 1)] = dt;
        f_mat[(2, 3)] = dt;
        f_mat[(4, 5)] = dt;
        f_mat[(6, 7)] = dt;
        let (v1, v2) = if self.name == ArmorName::Outpost {
            (10.0, 0.1)
        } else {
            (100.0, 400.0)
        };
        let a = dt.powi(4) / 4.0;
        let b = dt.powi(3) / 2.0;
        let c = dt * dt;
        let mut q = DMatrix::<f64>::zeros(STATE_DIM, STATE_DIM);
        for (p, v) in [(0usize, v1), (2, v1), (4, v1), (6, v2)] {
            q[(p, p)] = a * v;
            q[(p, p + 1)] = b * v;
            q[(p + 1, p)] = b * v;
            q[(p + 1, p + 1)] = c * v;
        }
        let outpost = self.name == ArmorName::Outpost;
        // The source caps a converged outpost's spin just before propagation. It is a
        // soft physical prior, not a replacement for the EKF or a hard clamp on outputs.
        if outpost && self.is_converged && self.ekf.x[7].abs() > 2.0 {
            self.ekf.x[7] = self.ekf.x[7].signum() * 2.51;
        }
        let ok = self.ekf.predict(&f_mat, &q, |x| {
            let mut next = x.clone();
            next[6] = limit_rad(next[6]);
            next
        });
        self.prediction_failed |= !ok;
    }

    pub fn predict(&mut self, t: Nanos) {
        let dt = (t.0 - self.frame_time.0) as f64 * 1e-9;
        self.predict_dt(dt);
        self.frame_time = t;
    }

    pub fn damp_planning_velocity(
        &mut self,
        linear_deadband: f64,
        linear_full_speed: f64,
        angular_deadband: f64,
        angular_full_speed: f64,
    ) {
        if linear_full_speed <= linear_deadband || angular_full_speed <= angular_deadband {
            return;
        }
        let linear_speed =
            (self.ekf.x[1].powi(2) + self.ekf.x[3].powi(2) + self.ekf.x[5].powi(2)).sqrt();
        let scale = smooth_scale(linear_speed, linear_deadband, linear_full_speed);
        self.ekf.x[1] *= scale;
        self.ekf.x[3] *= scale;
        self.ekf.x[5] *= scale;
        let angular_scale = smooth_scale(self.ekf.x[7].abs(), angular_deadband, angular_full_speed);
        self.ekf.x[7] *= angular_scale;
    }

    fn armor_xyz(&self, id: usize) -> Vector3<f64> {
        let x = &self.ekf.x;
        let angle = limit_rad(x[6] + id as f64 * std::f64::consts::TAU / self.armor_num as f64);
        let second_axis = self.armor_num == 4 && (id == 1 || id == 3);
        let r = x[8] + if second_axis { x[9] } else { 0.0 };
        Vector3::new(
            x[0] - r * angle.cos(),
            x[2] - r * angle.sin(),
            x[4] + if second_axis { x[10] } else { 0.0 },
        )
    }

    pub fn armor_xyza_list(&self) -> Vec<Vector4<f64>> {
        (0..self.armor_num)
            .map(|id| {
                let xyz = self.armor_xyz(id);
                Vector4::new(
                    xyz.x,
                    xyz.y,
                    xyz.z,
                    limit_rad(
                        self.ekf.x[6] + id as f64 * std::f64::consts::TAU / self.armor_num as f64,
                    ),
                )
            })
            .collect()
    }

    fn observation_jacobian(&self, id: usize) -> DMatrix<f64> {
        let x = &self.ekf.x;
        let angle = limit_rad(x[6] + id as f64 * std::f64::consts::TAU / self.armor_num as f64);
        let second_axis = self.armor_num == 4 && (id == 1 || id == 3);
        let r = x[8] + if second_axis { x[9] } else { 0.0 };
        let dx_da = r * angle.sin();
        let dy_da = -r * angle.cos();
        let dx_dr = -angle.cos();
        let dy_dr = -angle.sin();
        let mut h_armor = DMatrix::<f64>::zeros(4, STATE_DIM);
        h_armor[(0, 0)] = 1.0;
        h_armor[(0, 6)] = dx_da;
        h_armor[(0, 8)] = dx_dr;
        h_armor[(1, 2)] = 1.0;
        h_armor[(1, 6)] = dy_da;
        h_armor[(1, 8)] = dy_dr;
        h_armor[(2, 4)] = 1.0;
        h_armor[(3, 6)] = 1.0;
        if second_axis {
            h_armor[(0, 9)] = dx_dr;
            h_armor[(1, 9)] = dy_dr;
            h_armor[(2, 10)] = 1.0;
        }
        let jac3 = xyz2ypd_jacobian(self.armor_xyz(id));
        let mut jac = DMatrix::<f64>::zeros(4, 3);
        for r in 0..3 {
            for c in 0..3 {
                jac[(r, c)] = jac3[(r, c)];
            }
        }
        let mut h = DMatrix::<f64>::zeros(4, STATE_DIM);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..STATE_DIM {
                    h[(i, k)] += jac[(i, j)] * h_armor[(j, k)];
                }
            }
        }
        h[(3, 6)] = 1.0;
        h
    }

    pub fn update(&mut self, armor: &Armor) -> bool {
        if !armor.solved {
            return false;
        }
        let candidates = self.armor_xyza_list();
        if candidates.is_empty() {
            return false;
        }
        let mut ordered: Vec<(usize, Vector4<f64>, f64)> = candidates
            .iter()
            .copied()
            .enumerate()
            .map(|(i, a)| (i, a, xyz2ypd(Vector3::new(a.x, a.y, a.z)).z))
            .collect();
        ordered.sort_by(|a, b| a.2.total_cmp(&b.2));
        let search = ordered.len().min(3);
        let mut id = ordered[0].0;
        let mut min_err = f64::INFINITY;
        for &(i, a, _) in &ordered[..search] {
            let ypd = xyz2ypd(Vector3::new(a.x, a.y, a.z));
            let err = limit_rad(armor.ypr_in_world[0] - a.w).abs()
                + limit_rad(armor.ypd_in_world[0] - ypd.x).abs();
            if err < min_err {
                id = i;
                min_err = err;
            }
        }
        let h_mat = self.observation_jacobian(id);
        let center_yaw = armor.xyz_in_world.y.atan2(armor.xyz_in_world.x);
        let delta_angle = limit_rad(armor.ypr_in_world[0] - center_yaw);
        let r_diag = [
            4e-3,
            4e-3,
            (delta_angle.abs() + 1.0).ln() + 1.0,
            (armor.ypd_in_world.z.abs() + 1.0).ln() / 200.0 + 0.09,
        ];
        let r_mat = DMatrix::from_diagonal(&DVector::from_row_slice(&r_diag));
        let z = DVector::from_vec(vec![
            armor.ypd_in_world.x,
            armor.ypd_in_world.y,
            armor.ypd_in_world.z,
            armor.ypr_in_world[0],
        ]);
        let armor_num = self.armor_num;
        // At rest this is the 99% chi-square gate for four measured coordinates.
        // High estimated angular speed admits larger nonlinear innovation while still
        // rejecting gross outliers (for example a stationary ~0.85 m association jump).
        const REST_GATE: f64 = 13.276_704_170_382_685;
        self.ekf.nis_threshold =
            (REST_GATE + 40.0 * self.ekf.x[7].abs() + 2.9 * self.ekf.x[7].powi(2)).min(40.0);
        // NIS uses a loose yaw/range model. A solved observation that moved tens of
        // centimetres in Cartesian space relative to the predicted same armor is a
        // different association/maneuver, never a valid update to the old track.
        const MAX_POSITION_INNOVATION_M: f64 = 0.4;
        let raw_residual = (armor.xyz_in_world - self.armor_xyz(id)).norm();
        let updated = self.ekf.update_checked(
            &z,
            &h_mat,
            &r_mat,
            |x| {
                let angle = limit_rad(x[6] + id as f64 * std::f64::consts::TAU / armor_num as f64);
                let second = armor_num == 4 && (id == 1 || id == 3);
                let r = x[8] + if second { x[9] } else { 0.0 };
                let ypd = xyz2ypd(Vector3::new(
                    x[0] - r * angle.cos(),
                    x[2] - r * angle.sin(),
                    x[4] + if second { x[10] } else { 0.0 },
                ));
                DVector::from_vec(vec![ypd.x, ypd.y, ypd.z, angle])
            },
            |a, b| {
                let mut r = a - b;
                r[0] = limit_rad(r[0]);
                r[1] = limit_rad(r[1]);
                r[3] = limit_rad(r[3]);
                r
            },
            |x| {
                let mut normalized = x.clone();
                normalized[6] = limit_rad(normalized[6]);
                normalized
            },
            raw_residual <= MAX_POSITION_INNOVATION_M,
        );
        if !updated {
            return false;
        }
        if id != 0 {
            self.jumped = true;
        }
        self.is_switch = id != self.last_id;
        if self.is_switch {
            self.switch_count += 1;
        }
        self.last_id = id;
        self.seen_armor_ids |= 1u32 << id;
        self.update_count += 1;
        true
    }

    pub fn diverged(&self) -> bool {
        let x = &self.ekf.x;
        // Nominal armor radii are 0.2--0.32 m. Treat a collapsed radius/offset as a
        // divergent geometry, not as a healthy filter: downstream planning uses these
        // lengths to place armor centers. The offset is bounded separately from radius.
        let r_ok = x[8] > 0.05 && x[8] < 0.5;
        let seen_multiple =
            self.seen_armor_ids != 0 && (self.seen_armor_ids & (self.seen_armor_ids - 1)) != 0;
        let check_opposite = self.armor_num != 4 || seen_multiple;
        let l_ok = !check_opposite || (x[8] + x[9] > 0.05 && x[8] + x[9] < 0.5);
        self.prediction_failed || !(r_ok && l_ok)
    }

    pub fn converged(&mut self) -> bool {
        if self.name != ArmorName::Outpost && self.update_count > 3 && !self.diverged() {
            self.is_converged = true;
        }
        if self.name == ArmorName::Outpost && self.update_count > 10 && !self.diverged() {
            self.is_converged = true;
        }
        self.is_converged
    }

    pub fn recent_nis_failure_rate(&self) -> f64 {
        self.ekf.recent_nis_failures.iter().filter(|v| **v).count() as f64
            / self.ekf.window_size.max(1) as f64
    }

    /// Lost only when the absolute number of recent failures reaches 40% of the window.
    pub fn nis_gate_exceeded(&self) -> bool {
        self.ekf.recent_nis_failures.iter().filter(|v| **v).count() as f64
            >= 0.4 * self.ekf.window_size.max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{armor::Color, config::AutoAimConfig, solver::Solver};
    fn fixture_armor() -> (Solver, Armor) {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        let xyz = Vector3::new(3.0, 0.05, 0.15);
        let pts = solver
            .project_world_armor(xyz, 0.0, ArmorType::Small, ArmorName::One)
            .unwrap();
        let mut armor = Armor::from_observation(
            Color::Blue,
            ArmorName::One,
            ArmorType::Small,
            1.0,
            pts,
            (1440.0, 1080.0),
        );
        assert!(solver.solve(&mut armor));
        (solver, armor)
    }
    #[test]
    fn constructor_enumerates_the_observed_armor_and_damping_clears_tiny_speeds() {
        let (_, armor) = fixture_armor();
        let p = [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-3, 1e-3, 1.];
        let mut t = Target::from_armor(&armor, Nanos(0), 0.2, 4, &p).unwrap();
        let list = t.armor_xyza_list();
        assert_eq!(list.len(), 4);
        assert!((Vector3::new(list[0].x, list[0].y, list[0].z) - armor.xyz_in_world).norm() < 1e-9);
        t.ekf.x[1] = 0.01;
        t.ekf.x[7] = 0.01;
        t.damp_planning_velocity(0.05, 0.25, 0.08, 0.30);
        assert_eq!(t.ekf.x[1], 0.0);
        assert_eq!(t.ekf.x[7], 0.0);
    }
    #[test]
    fn repeated_updates_remain_finite_and_converge() {
        let (_, armor) = fixture_armor();
        let p = [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-3, 1e-3, 1.];
        let mut t = Target::from_armor(&armor, Nanos(0), 0.2, 4, &p).unwrap();
        for i in 1..=12 {
            t.predict(Nanos(i * 10_000_000));
            assert!(t.update(&armor));
            assert!(t.ekf.x.iter().all(|v| v.is_finite()));
        }
        assert!(t.ekf_x_is_finite());
        assert!(t.converged());
        assert!(!t.diverged());
        assert!(t.recent_nis_failure_rate().is_finite());
    }
    impl Target {
        fn ekf_x_is_finite(&self) -> bool {
            self.ekf.x.iter().all(|v| v.is_finite())
        }
    }
    #[test]
    fn balance_two_armor_update_does_not_index_three_candidates() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        let pts = solver
            .project_world_armor(
                Vector3::new(3.0, 0.0, 0.15),
                0.0,
                ArmorType::Big,
                ArmorName::Three,
            )
            .unwrap();
        let mut armor = Armor::from_observation(
            Color::Blue,
            ArmorName::Three,
            ArmorType::Big,
            1.0,
            pts,
            (1440.0, 1080.0),
        );
        assert!(solver.solve(&mut armor));
        let p = [1., 64., 1., 64., 1., 64., 0.4, 100., 1., 1., 1.];
        let mut t = Target::from_armor(&armor, Nanos(0), 0.2, 2, &p).unwrap();
        assert_eq!(t.armor_xyza_list().len(), 2);
        for _ in 0..6 {
            assert!(t.update(&armor));
        }
        assert!(t.ekf.x.iter().all(|v| v.is_finite()));
        assert!(!t.diverged());
    }

    #[test]
    fn prediction_without_measurement_advances_position_and_turret_angle() {
        let mut t = Target::manual(3.0, 0.5, 0.2, 0.1);
        t.ekf.x[1] = 1.25;
        t.ekf.x[7] = 0.5;
        let before = t.armor_xyza_list()[0];
        t.predict_dt(0.1);
        assert!((t.state()[0] - 3.0).abs() > 0.01);
        assert!((t.state()[6] - 0.05).abs() < 1e-12);
        let after = t.armor_xyza_list()[0];
        assert!((after - before).norm() > 0.01);
    }

    #[test]
    fn nis_window_is_prefilled_and_requires_forty_failures() {
        let mut t = Target::manual(3.0, 0.5, 0.2, 0.1);
        assert_eq!(t.recent_nis_failure_rate(), 0.0);
        for _ in 0..39 {
            t.ekf.recent_nis_failures.pop_front();
            t.ekf.recent_nis_failures.push_back(true);
            assert!(!t.nis_gate_exceeded());
        }
        t.ekf.recent_nis_failures.pop_front();
        t.ekf.recent_nis_failures.push_back(true);
        assert!(t.nis_gate_exceeded());
    }

    #[test]
    fn gross_association_outlier_is_rejected_without_committing_state() {
        let (solver, armor) = fixture_armor();
        let p = [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-3, 1e-3, 1.];
        let mut t = Target::from_armor(&armor, Nanos(0), 0.2, 4, &p).unwrap();
        t.predict(Nanos(10_000_000));
        let pts = solver
            .project_world_armor(
                Vector3::new(3.0, 8.0, 0.15),
                0.0,
                ArmorType::Small,
                ArmorName::One,
            )
            .unwrap();
        let mut shifted = Armor::from_observation(
            Color::Blue,
            ArmorName::One,
            ArmorType::Small,
            1.0,
            pts,
            (1440.0, 1080.0),
        );
        assert!(solver.solve(&mut shifted));
        let before = t.ekf.x.clone();
        let before_p = t.ekf.p.clone();
        let accepted = t.update(&shifted);
        assert!(
            !accepted,
            "gross association outlier accepted: NIS {} threshold {}",
            t.ekf.last_nis, t.ekf.nis_threshold
        );
        assert_eq!(
            t.ekf.x, before,
            "rejected observation must not move the state"
        );
        assert_eq!(t.ekf.p, before_p, "rejection must not inflate covariance");
        assert!(t.ekf.last_nis > 13.0);
        assert_eq!(t.ekf.recent_nis_failures.back(), Some(&true));
        assert!(t.ekf.p.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn collapsed_radius_or_offset_is_divergent_not_healthy() {
        let mut t = Target::manual(3.0, 0.0, 0.2, 0.1);
        t.seen_armor_ids = 0b11;
        assert!(!t.diverged());
        t.ekf.x[8] = 0.0492;
        assert!(t.diverged(), "collapsed nominal radius must fail closed");
        t.ekf.x[8] = 0.2;
        t.ekf.x[9] = -0.1999; // r + l = 0.0001 m light-armor radius
        assert!(
            t.diverged(),
            "collapsed opposite-armor radius must fail closed"
        );
        t.ekf.x[9] = 0.0;
        assert!(!t.diverged());
    }
}
