use nalgebra::{Matrix3, Vector3};
pub const PI: f64 = std::f64::consts::PI;
pub const TAU: f64 = std::f64::consts::TAU;
pub const DEG: f64 = PI / 180.0;

/// Wrap to (-pi, pi], matching the reference loop including the -pi boundary.
pub fn limit_rad(angle: f64) -> f64 {
    if !angle.is_finite() {
        return angle;
    }
    let mut a = angle % TAU;
    if a > PI {
        a -= TAU;
    }
    if a <= -PI {
        a += TAU;
    }
    a
}

pub fn rotation_matrix_ypr(ypr: Vector3<f64>) -> Matrix3<f64> {
    let (roll, pitch, yaw) = (ypr.z, ypr.y, ypr.x);
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let (cp, sp) = (pitch.cos(), pitch.sin());
    let (cr, sr) = (roll.cos(), roll.sin());
    Matrix3::new(
        cy * cp,
        cy * sp * sr - sy * cr,
        cy * sp * cr + sy * sr,
        sy * cp,
        sy * sp * sr + cy * cr,
        sy * sp * cr - cy * sr,
        -sp,
        cp * sr,
        cp * cr,
    )
}

/// Inverse of `rotation_matrix_ypr`, returned as [yaw, pitch, roll].
pub fn ypr_from_rotation(r: &Matrix3<f64>) -> Vector3<f64> {
    let pitch = (-r[(2, 0)]).clamp(-1.0, 1.0).asin();
    let (yaw, roll) = if pitch.abs() < PI / 2.0 - 1e-10 {
        (r[(1, 0)].atan2(r[(0, 0)]), r[(2, 1)].atan2(r[(2, 2)]))
    } else if pitch > 0.0 {
        // At +pi/2 only yaw-roll is observable; canonicalize roll to zero.
        ((-r[(0, 1)]).atan2(r[(1, 1)]), 0.0)
    } else {
        // At -pi/2 only yaw+roll is observable; canonicalize roll to zero.
        ((-r[(0, 1)]).atan2(r[(1, 1)]), 0.0)
    };
    Vector3::new(limit_rad(yaw), pitch, limit_rad(roll))
}

pub fn xyz2ypd(xyz: Vector3<f64>) -> Vector3<f64> {
    let (x, y, z) = (xyz.x, xyz.y, xyz.z);
    Vector3::new(y.atan2(x), z.atan2(x.hypot(y)), x.hypot(y).hypot(z))
}

/// Analytic Jacobian of [yaw,pitch,distance] with respect to xyz.
pub fn xyz2ypd_jacobian(xyz: Vector3<f64>) -> Matrix3<f64> {
    let (x, y, z) = (xyz.x, xyz.y, xyz.z);
    let r2 = x * x + y * y;
    if r2 <= f64::EPSILON || !r2.is_finite() {
        return Matrix3::zeros();
    }
    let r = r2.sqrt();
    let rho = r.hypot(z);
    if rho <= f64::EPSILON {
        return Matrix3::zeros();
    }
    Matrix3::new(
        -y / r2,
        x / r2,
        0.0,
        -(x * z) / (rho * rho * r),
        -(y * z) / (rho * rho * r),
        r / (rho * rho),
        x / rho,
        y / rho,
        z / rho,
    )
}

pub fn skew(v: Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Exponential map of a rotation vector (Rodrigues).
pub fn rodrigues(w: Vector3<f64>) -> Option<Matrix3<f64>> {
    if !w.iter().all(|x| x.is_finite()) {
        return None;
    }
    let angle = w.norm();
    if angle < 1e-12 {
        return Some(Matrix3::identity() + skew(w));
    }
    let k = w / angle;
    Some(Matrix3::identity() + angle.sin() * skew(k) + (1.0 - angle.cos()) * skew(k) * skew(k))
}

/// Nearest proper rotation matrix.
pub fn nearest_rotation(m: Matrix3<f64>) -> Option<Matrix3<f64>> {
    if !m.iter().all(|x| x.is_finite()) {
        return None;
    }
    let svd = m.svd(true, true);
    let mut u = svd.u?;
    let vt = svd.v_t?;
    let mut r = u * vt;
    if r.determinant() < 0.0 {
        u[(0, 2)] = -u[(0, 2)];
        u[(1, 2)] = -u[(1, 2)];
        u[(2, 2)] = -u[(2, 2)];
        r = u * vt;
    }
    if r.determinant() > 0.0 && r.iter().all(|x| x.is_finite()) {
        Some(r)
    } else {
        None
    }
}

pub fn smooth_scale(speed: f64, deadband: f64, full_speed: f64) -> f64 {
    if speed <= deadband {
        return 0.0;
    }
    if speed >= full_speed {
        return 1.0;
    }
    let t = (speed - deadband) / (full_speed - deadband);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;
    #[test]
    fn angle_wrap_handles_boundary_and_large_inputs() {
        assert_eq!(limit_rad(PI), PI);
        assert!((limit_rad(-PI) - PI).abs() < 1e-12);
        assert!((limit_rad(PI + 0.1) + PI - 0.1).abs() < 1e-12);
        assert!(limit_rad(1e9).is_finite());
    }
    #[test]
    fn singular_pitch_gimbal_lock_preserves_the_rotation() {
        for &(y, p, r) in &[(0.7, PI / 2.0, -0.4), (0.7, -PI / 2.0, -0.4)] {
            let matrix = rotation_matrix_ypr(Vector3::new(y, p, r));
            let recovered = ypr_from_rotation(&matrix);
            let rebuilt = rotation_matrix_ypr(recovered);
            assert!((matrix - rebuilt).norm() < 1e-12, "{recovered:?}");
            assert!(recovered.z.abs() < 1e-12);
        }
        let plus = ypr_from_rotation(&rotation_matrix_ypr(Vector3::new(0.7, PI / 2.0, -0.4)));
        let minus = ypr_from_rotation(&rotation_matrix_ypr(Vector3::new(0.7, -PI / 2.0, -0.4)));
        assert!((plus.x - 1.1).abs() < 1e-10);
        assert!((minus.x - 0.3).abs() < 1e-10);
    }
    #[test]
    fn ypr_matrix_round_trip() {
        for &(y, p, r) in &[(0.7, 0.2, -0.1), (-2.5, -0.4, 0.3), (3.0, 0.1, 0.2)] {
            let a = Vector3::new(y, p, r);
            let b = ypr_from_rotation(&rotation_matrix_ypr(a));
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() < 1e-10, "{a:?} != {b:?}");
            }
        }
    }
    #[test]
    fn ypd_round_trip_and_finite_jacobian() {
        let p = Vector3::new(2.3, -0.7, 0.44);
        let ypd = xyz2ypd(p);
        let q = Vector3::new(
            ypd.z * ypd.y.cos() * ypd.x.cos(),
            ypd.z * ypd.y.cos() * ypd.x.sin(),
            ypd.z * ypd.y.sin(),
        );
        assert!((p - q).norm() < 1e-12);
        assert!(xyz2ypd_jacobian(p).iter().all(|x| x.is_finite()));
        assert!(xyz2ypd_jacobian(Vector3::zeros())
            .iter()
            .all(|x| x.is_finite()));
    }
}
