/// Low-arc ballistic solution used by both aimer and planner.
pub const G: f64 = 9.7833;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trajectory {
    pub unsolvable: bool,
    pub pitch: f64,
    pub fly_time: f64,
}

impl Trajectory {
    pub fn solve(v0: f64, distance: f64, height: f64) -> Self {
        let bad = Self {
            unsolvable: true,
            pitch: 0.0,
            fly_time: 0.0,
        };
        if !v0.is_finite()
            || !distance.is_finite()
            || !height.is_finite()
            || v0 <= 0.0
            || distance <= 1e-9
        {
            return bad;
        }
        let a = G * distance * distance / (2.0 * v0 * v0);
        let c = a + height;
        let delta = distance * distance - 4.0 * a * c;
        if !delta.is_finite() || delta < 0.0 {
            return bad;
        }
        // Low-arc root tan(theta) = (d - sqrt(delta)) / (2a), rationalized
        // to avoid catastrophic cancellation (and division by tiny a).
        let tan_pitch = 2.0 * c / (distance + delta.sqrt());
        if !tan_pitch.is_finite() {
            return bad;
        }
        let pitch = tan_pitch.atan();
        let cos = pitch.cos();
        if cos.abs() < 1e-9 {
            return bad;
        }
        let t = distance / (v0 * cos);
        if t.is_finite() && t > 0.0 && pitch.is_finite() {
            Self {
                unsolvable: false,
                pitch,
                fly_time: t,
            }
        } else {
            bad
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ballistic_solution_reaches_height() {
        for &(v, d, h) in &[(22.0, 3.0, 0.2), (15.0, 4.0, -0.3), (25.0, 1.0, 0.0)] {
            let t = Trajectory::solve(v, d, h);
            assert!(!t.unsolvable);
            let x = v * t.fly_time;
            let z = v * t.fly_time * t.pitch.sin() - 0.5 * G * t.fly_time.powi(2);
            assert!((x * t.pitch.cos() - d).abs() < 1e-8);
            assert!((z - h).abs() < 1e-8);
        }
        assert!(Trajectory::solve(22.0, 0.0, 0.0).unsolvable);
        assert!(Trajectory::solve(f64::NAN, 2.0, 0.0).unsolvable);
        let tiny = Trajectory::solve(22.0, 1e-8, 0.0);
        assert!(!tiny.unsolvable);
        assert!(tiny.pitch.abs() < 1e-8);
        assert!(tiny.fly_time > 0.0);
    }
}
