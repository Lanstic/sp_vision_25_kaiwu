use crate::{
    armor::{Armor, ArmorName, ArmorType},
    config::{AutoAimConfig, CameraConfig},
};
use nalgebra::{DMatrix, DVector, Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};
use vision_core::math::{
    limit_rad, nearest_rotation, rodrigues, rotation_matrix_ypr, xyz2ypd, ypr_from_rotation,
};

pub const LIGHTBAR_LENGTH: f64 = 56e-3;
pub const BIG_ARMOR_WIDTH: f64 = 230e-3;
pub const SMALL_ARMOR_WIDTH: f64 = 135e-3;

fn object_points(kind: ArmorType) -> [(f64, f64, f64); 4] {
    let w = if kind == ArmorType::Big {
        BIG_ARMOR_WIDTH
    } else {
        SMALL_ARMOR_WIDTH
    } / 2.0;
    let h = LIGHTBAR_LENGTH / 2.0;
    [(0.0, w, h), (0.0, -w, h), (0.0, -w, -h), (0.0, w, -h)]
}

#[derive(Debug, Clone)]
pub struct Solver {
    cfg: CameraConfig,
    r_gimbal_to_world: Matrix3<f64>,
}

impl Solver {
    pub fn new(cfg: &AutoAimConfig) -> Self {
        Self {
            cfg: cfg.camera.clone(),
            r_gimbal_to_world: Matrix3::identity(),
        }
    }
    pub fn from_camera(cfg: &CameraConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            r_gimbal_to_world: Matrix3::identity(),
        }
    }
    pub fn camera(&self) -> &CameraConfig {
        &self.cfg
    }
    pub fn r_gimbal_to_world(&self) -> Matrix3<f64> {
        self.r_gimbal_to_world
    }
    pub fn set_identity_gimbal(&mut self) {
        self.r_gimbal_to_world = Matrix3::identity();
    }

    /// IMU quaternion is w,x,y,z in the IMU absolute body frame.
    pub fn set_quaternion_wxyz(&mut self, w: f64, x: f64, y: f64, z: f64) -> bool {
        if ![w, x, y, z].iter().all(|v| v.is_finite()) {
            return false;
        }
        let q = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
        let r_imu = q.to_rotation_matrix().into_inner();
        let rg = self.cfg.r_gimbal_to_imu_body.transpose() * r_imu * self.cfg.r_gimbal_to_imu_body;
        if !rg.iter().all(|v| v.is_finite()) {
            return false;
        }
        self.r_gimbal_to_world = rg;
        true
    }

    pub fn set_yaw_pitch_roll(&mut self, ypr: Vector3<f64>) -> bool {
        if !ypr.iter().all(|v| v.is_finite()) {
            return false;
        }
        let r_imu = rotation_matrix_ypr(ypr);
        self.r_gimbal_to_world =
            self.cfg.r_gimbal_to_imu_body.transpose() * r_imu * self.cfg.r_gimbal_to_imu_body;
        true
    }

    fn distort_normalized(&self, x: f64, y: f64) -> Vector2<f64> {
        let [k1, k2, p1, p2, k3] = self.cfg.distortion;
        let r2 = x * x + y * y;
        let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
        Vector2::new(
            x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )
    }

    fn undistort_normalized(&self, xd: f64, yd: f64) -> Vector2<f64> {
        let [k1, k2, p1, p2, k3] = self.cfg.distortion;
        let (mut x, mut y) = (xd, yd);
        for _ in 0..12 {
            let r2 = x * x + y * y;
            let r4 = r2 * r2;
            let inv = 1.0 / (1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2);
            let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            x = (xd - dx) * inv;
            y = (yd - dy) * inv;
        }
        Vector2::new(x, y)
    }

    pub fn project_camera(&self, point: Vector3<f64>) -> Option<Vector2<f64>> {
        if !point.iter().all(|v| v.is_finite()) || point.z <= 1e-8 {
            return None;
        }
        let d = self.distort_normalized(point.x / point.z, point.y / point.z);
        let k = &self.cfg.matrix;
        let u = k[(0, 0)] * d.x + k[(0, 1)] * d.y + k[(0, 2)];
        let v = k[(1, 0)] * d.x + k[(1, 1)] * d.y + k[(1, 2)];
        let w = k[(2, 0)] * d.x + k[(2, 1)] * d.y + k[(2, 2)];
        if w.abs() < 1e-12 || !u.is_finite() || !v.is_finite() {
            None
        } else {
            Some(Vector2::new(u / w, v / w))
        }
    }

    fn armor_rotation_world(yaw: f64, name: ArmorName) -> Matrix3<f64> {
        let (sy, cy) = (yaw.sin(), yaw.cos());
        let pitch = if name == ArmorName::Outpost {
            -15.0_f64.to_radians()
        } else {
            15.0_f64.to_radians()
        };
        let (sp, cp) = (pitch.sin(), pitch.cos());
        Matrix3::new(cy * cp, -sy, cy * sp, sy * cp, cy, sy * sp, -sp, 0.0, cp)
    }

    /// Project an armor at a world-space center. This is the forward model used to create
    /// noise-free synthetic detections; it follows the source reprojection equations.
    pub fn project_world_armor(
        &self,
        xyz_world: Vector3<f64>,
        yaw: f64,
        kind: ArmorType,
        name: ArmorName,
    ) -> Option<[Vector2<f64>; 4]> {
        let r_armor_world = Self::armor_rotation_world(yaw, name);
        let rg_world = self.r_gimbal_to_world;
        let r_armor_camera =
            self.cfg.r_camera_to_gimbal.transpose() * rg_world.transpose() * r_armor_world;
        let t_armor_camera = self.cfg.r_camera_to_gimbal.transpose()
            * (rg_world.transpose() * xyz_world - self.cfg.t_camera_to_gimbal);
        let obj = object_points(kind);
        let project = |i: usize| {
            let p = r_armor_camera * Vector3::new(obj[i].0, obj[i].1, obj[i].2) + t_armor_camera;
            self.project_camera(p)
        };
        Some([project(0)?, project(1)?, project(2)?, project(3)?])
    }

    pub fn project_world_point(&self, xyz_world: Vector3<f64>) -> Option<Vector2<f64>> {
        let camera = self.cfg.r_camera_to_gimbal.transpose()
            * (self.r_gimbal_to_world.transpose() * xyz_world - self.cfg.t_camera_to_gimbal);
        self.project_camera(camera)
    }

    fn project_with_pose(
        &self,
        r_armor_camera: &Matrix3<f64>,
        t_camera: &Vector3<f64>,
        kind: ArmorType,
        i: usize,
    ) -> Option<Vector2<f64>> {
        let obj = object_points(kind);
        self.project_camera(*r_armor_camera * Vector3::new(obj[i].0, obj[i].1, obj[i].2) + t_camera)
    }

    fn pnp(
        &self,
        pixels: &[Vector2<f64>; 4],
        kind: ArmorType,
    ) -> Option<(Matrix3<f64>, Vector3<f64>)> {
        if pixels.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            return None;
        }
        let inv = self.cfg.matrix.try_inverse()?;
        let obj = object_points(kind);
        let mut a = DMatrix::<f64>::zeros(8, 8);
        let mut b = DVector::<f64>::zeros(8);
        for i in 0..4 {
            let p = pixels[i];
            let h = inv * Vector3::new(p.x, p.y, 1.0);
            let n = self.undistort_normalized(h.x / h.z, h.y / h.z);
            let (u, v) = (obj[i].1, obj[i].2);
            let (r0, r1) = (i * 2, i * 2 + 1);
            a[(r0, 0)] = u;
            a[(r0, 1)] = v;
            a[(r0, 2)] = 1.0;
            a[(r0, 6)] = -n.x * u;
            a[(r0, 7)] = -n.x * v;
            b[r0] = n.x;
            a[(r1, 3)] = u;
            a[(r1, 4)] = v;
            a[(r1, 5)] = 1.0;
            a[(r1, 6)] = -n.y * u;
            a[(r1, 7)] = -n.y * v;
            b[r1] = n.y;
        }
        let sol = a.lu().solve(&b)?;
        let h_a = Vector3::new(sol[0], sol[3], sol[6]);
        let h_b = Vector3::new(sol[1], sol[4], sol[7]);
        let h_t = Vector3::new(sol[2], sol[5], 1.0);
        let scale = 2.0 / (h_a.norm() + h_b.norm());
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let r1 = h_a * scale;
        let r2 = h_b * scale;
        let mut t = h_t * scale;
        // The DLT unknowns use the object's Y/Z axes, so the camera-frame columns are
        // [X,Y,Z] = [Y cross Z, Y, Z]. The previous cyclic permutation rotated every pose.
        let approximate = Matrix3::from_columns(&[r1.cross(&r2), r1, r2]);
        let mut r = nearest_rotation(approximate)?;
        if t.z <= 0.0 || !t.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Levenberg-Marquardt on reprojection error, with pose increments in the camera frame.
        let mut lambda = 1e-3;
        let reproj = |r: &Matrix3<f64>, t: &Vector3<f64>| -> Option<[Vector2<f64>; 4]> {
            Some([
                self.project_with_pose(r, t, kind, 0)?,
                self.project_with_pose(r, t, kind, 1)?,
                self.project_with_pose(r, t, kind, 2)?,
                self.project_with_pose(r, t, kind, 3)?,
            ])
        };
        let residual = |r: &Matrix3<f64>, t: &Vector3<f64>| -> Option<DVector<f64>> {
            let q = reproj(r, t)?;
            let mut v = DVector::zeros(8);
            for i in 0..4 {
                v[i * 2] = q[i].x - pixels[i].x;
                v[i * 2 + 1] = q[i].y - pixels[i].y;
            }
            v.iter().all(|x| x.is_finite()).then_some(v)
        };
        let mut current = residual(&r, &t)?;
        let initial_norm = current.norm();
        for _ in 0..40 {
            if current.norm() < 1e-10 {
                break;
            }
            let mut jac = DMatrix::<f64>::zeros(8, 6);
            let eps = 1e-6;
            for axis in 0..3 {
                let mut e = Vector3::zeros();
                e[axis] = eps;
                let rp = rodrigues(e)? * r;
                let q = reproj(&rp, &t)?;
                for i in 0..4 {
                    jac[(i * 2, axis)] = (q[i].x - (current[i * 2] + pixels[i].x)) / eps;
                    jac[(i * 2 + 1, axis)] = (q[i].y - (current[i * 2 + 1] + pixels[i].y)) / eps;
                }
            }
            for axis in 0..3 {
                let mut dt = Vector3::zeros();
                dt[axis] = eps;
                let q = reproj(&r, &(t + dt))?;
                for i in 0..4 {
                    jac[(i * 2, 3 + axis)] = (q[i].x - (current[i * 2] + pixels[i].x)) / eps;
                    jac[(i * 2 + 1, 3 + axis)] =
                        (q[i].y - (current[i * 2 + 1] + pixels[i].y)) / eps;
                }
            }
            let jt = jac.transpose();
            let mut h = &jt * &jac;
            for i in 0..6 {
                h[(i, i)] += lambda;
            }
            let Some(delta) = h.lu().solve(&(-&jt * &current)) else {
                lambda *= 10.0;
                continue;
            };
            if !delta.iter().all(|x| x.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let candidate_r = rodrigues(Vector3::new(delta[0], delta[1], delta[2]))? * r;
            let candidate_t = t + Vector3::new(delta[3], delta[4], delta[5]);
            if let Some(next) = residual(&candidate_r, &candidate_t) {
                if next.norm() < current.norm() {
                    r = candidate_r;
                    t = candidate_t;
                    current = next;
                    lambda = (lambda * 0.3).max(1e-12);
                } else {
                    lambda = (lambda * 10.0).min(1e12);
                }
            } else {
                lambda = (lambda * 10.0).min(1e12);
            }
        }
        let finite = current.iter().all(|x| x.is_finite())
            && r.iter().all(|x| x.is_finite())
            && t.iter().all(|x| x.is_finite());
        let rms = current.norm() / 8.0_f64.sqrt();
        let max_error = current.iter().map(|x| x.abs()).fold(0.0, f64::max);
        // A bounded local minimum is not a valid pose. Reject both lack of improvement and
        // poor final fit rather than returning a finite, diverged solution as `solved=true`.
        // A 15 px error on one corner of a small far armor can spread into about 2.7 px
        // coordinate RMS while still implying tens of degrees / many centimetres of pose
        // error. Use a sub-pixel-class coordinate budget (not a 3 px permissive budget).
        if finite && current.norm() <= initial_norm + 1e-9 && rms <= 1.25 && max_error <= 3.0 {
            Some((r, t))
        } else {
            None
        }
    }

    /// Fill armor pose fields in place. On an invalid/degenerate observation no pose is written and false is returned.
    pub fn solve(&self, armor: &mut Armor) -> bool {
        let Some((r_armor_camera, t_armor_camera)) = self.pnp(&armor.points, armor.armor_type)
        else {
            // Never leave a previously valid solved flag on an Armor reused for a new,
            // rejected observation. Consumers may rely on the flag after cloning.
            armor.solved = false;
            return false;
        };
        let xyz_gimbal = self.cfg.r_camera_to_gimbal * t_armor_camera + self.cfg.t_camera_to_gimbal;
        let xyz_world = self.r_gimbal_to_world * xyz_gimbal;
        let r_armor_gimbal = self.cfg.r_camera_to_gimbal * r_armor_camera;
        let r_armor_world = self.r_gimbal_to_world * r_armor_gimbal;
        let ypr_gimbal = ypr_from_rotation(&r_armor_gimbal);
        let ypr_world = ypr_from_rotation(&r_armor_world);
        let ypd_world = xyz2ypd(xyz_world);
        let recenter_angle = limit_rad(ypr_world.x);
        armor.xyz_in_gimbal = xyz_gimbal;
        armor.xyz_in_world = xyz_world;
        armor.ypr_in_gimbal = ypr_gimbal;
        armor.ypr_in_world = Vector3::new(recenter_angle, ypr_world.y, ypr_world.z);
        armor.yaw_raw = ypr_world.x;
        armor.ypd_in_world = ypd_world;
        armor.solved = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn noise_free_projection_recovers_world_pose() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        for &(xyz, yaw, kind, name) in &[
            (
                Vector3::new(3.0, 0.1, 0.15),
                0.0,
                ArmorType::Small,
                ArmorName::One,
            ),
            (
                Vector3::new(2.2, -0.3, -0.1),
                0.25,
                ArmorType::Small,
                ArmorName::Three,
            ),
            (
                Vector3::new(4.0, 0.4, 0.3),
                -0.4,
                ArmorType::Big,
                ArmorName::Five,
            ),
        ] {
            let points = solver
                .project_world_armor(xyz, yaw, kind, name)
                .expect("in front of camera");
            let mut armor = Armor::from_observation(
                vision_autoaim_color(),
                name,
                kind,
                1.0,
                points,
                (1440.0, 1080.0),
            );
            assert!(solver.solve(&mut armor));
            let err = (armor.xyz_in_world - xyz).norm();
            let yaw_err = limit_rad(armor.ypr_in_world.x - yaw).abs();
            let pitch_err = (armor.ypr_in_world.y - 15.0_f64.to_radians()).abs();
            let roll_err = armor.ypr_in_world.z.abs();
            assert!(err < 0.002, "position error {err} for {xyz:?}");
            assert!(
                yaw_err < 0.5_f64.to_radians(),
                "yaw error {yaw_err} for {yaw}"
            );
            assert!(pitch_err < 0.5_f64.to_radians(), "pitch error {pitch_err}");
            assert!(roll_err < 0.5_f64.to_radians(), "roll error {roll_err}");
        }
    }

    #[test]
    fn wide_yaw_sweep_and_arbitrary_orientation_recover_correct_rotation() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        for yaw in [-1.2_f64, -0.8, -0.4, 0.0, 0.25, 0.4, 0.8, 1.2] {
            let xyz = Vector3::new(3.0, 0.1, 0.15);
            let points = solver
                .project_world_armor(xyz, yaw, ArmorType::Small, ArmorName::One)
                .unwrap();
            let mut armor = Armor::from_observation(
                crate::armor::Color::Blue,
                ArmorName::One,
                ArmorType::Small,
                1.0,
                points,
                (1440.0, 1080.0),
            );
            assert!(solver.solve(&mut armor), "rejected yaw {yaw}");
            assert!(
                (armor.xyz_in_world - xyz).norm() < 0.002,
                "position at yaw {yaw}"
            );
            assert!(limit_rad(armor.ypr_in_world.x - yaw).abs() < 0.5_f64.to_radians());
            assert!((armor.ypr_in_world.y - 15.0_f64.to_radians()).abs() < 0.5_f64.to_radians());
            assert!(armor.ypr_in_world.z.abs() < 0.5_f64.to_radians());
        }
        let expected = rotation_matrix_ypr(Vector3::new(
            10.0_f64.to_radians(),
            20.0_f64.to_radians(),
            25.0_f64.to_radians(),
        ));
        let truth = Vector3::new(0.0, 0.0, 3.0);
        let pixels = std::array::from_fn(|i| {
            solver
                .project_with_pose(&expected, &truth, ArmorType::Small, i)
                .unwrap()
        });
        let (recovered, translation) = solver.pnp(&pixels, ArmorType::Small).unwrap();
        assert!((recovered - expected).norm() < 1e-4);
        assert!((translation - truth).norm() < 1e-4);
    }

    #[test]
    fn inconsistent_pixels_are_rejected_by_residual_gate() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        let mut points = solver
            .project_world_armor(
                Vector3::new(3.0, 0.1, 0.15),
                0.0,
                ArmorType::Small,
                ArmorName::One,
            )
            .unwrap();
        points[0].x += 100.0;
        let mut armor = Armor::from_observation(
            crate::armor::Color::Blue,
            ArmorName::One,
            ArmorType::Small,
            1.0,
            points,
            (1440.0, 1080.0),
        );
        assert!(!solver.solve(&mut armor));
        assert!(!armor.solved);
    }

    #[test]
    fn moderate_single_corner_outliers_are_rejected_and_failed_reuse_clears_solved() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        for &(xyz, yaw, kind, delta) in &[
            (Vector3::new(3.0, 0.0, 0.15), 0.0, ArmorType::Small, 10.0),
            (Vector3::new(3.0, 0.0, 0.15), 0.0, ArmorType::Small, 15.0),
            (Vector3::new(1.5, 0.0, 0.15), 0.25, ArmorType::Small, 15.0),
            (Vector3::new(5.0, 0.0, 0.15), -0.3, ArmorType::Small, 15.0),
            (Vector3::new(3.0, 0.0, 0.15), 0.2, ArmorType::Big, 15.0),
        ] {
            let clean = solver
                .project_world_armor(xyz, yaw, kind, ArmorName::One)
                .unwrap();
            let mut armor = Armor::from_observation(
                crate::armor::Color::Blue,
                ArmorName::One,
                kind,
                1.0,
                clean,
                (1440.0, 1080.0),
            );
            assert!(solver.solve(&mut armor));
            let mut bad = armor.clone();
            bad.points[0].x += delta;
            assert!(
                !solver.solve(&mut bad),
                "accepted {delta}px single-corner error at {xyz:?}"
            );
            assert!(!bad.solved, "stale solved flag after failed re-solve");
        }
    }
    fn vision_autoaim_color() -> crate::armor::Color {
        crate::armor::Color::Blue
    }
    #[test]
    fn degenerate_input_is_rejected_and_gimbal_transform_is_applied() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let mut solver = Solver::new(&cfg);
        assert!(solver.set_quaternion_wxyz(1.0, 0.0, 0.0, 0.0));
        assert!((solver.r_gimbal_to_world() - Matrix3::identity()).norm() < 1e-12);
        let mut bad = Armor::from_observation(
            crate::armor::Color::Blue,
            ArmorName::One,
            ArmorType::Small,
            1.0,
            [Vector2::new(100.0, 100.0); 4],
            (1440.0, 1080.0),
        );
        assert!(!solver.solve(&mut bad));
        assert!(!bad.solved);
        assert!(!solver.set_quaternion_wxyz(f64::NAN, 0.0, 0.0, 0.0));
    }
}
