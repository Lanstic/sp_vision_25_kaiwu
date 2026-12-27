use nalgebra::{DMatrix, DVector};
use std::collections::VecDeque;

/// 95% quantile of chi-square with four degrees of freedom (the armor measurement).
pub const DEFAULT_NIS_THRESHOLD: f64 = 9.487_729_036_781_154;

/// Dynamic-dimension EKF using Joseph-form covariance updates.
#[derive(Debug, Clone)]
pub struct ExtendedKalmanFilter {
    pub x: DVector<f64>,
    pub p: DMatrix<f64>,
    pub recent_nis_failures: VecDeque<bool>,
    pub window_size: usize,
    pub last_nis: f64,
    pub nis_threshold: f64,
}

impl ExtendedKalmanFilter {
    pub fn new(x: DVector<f64>, p: DMatrix<f64>) -> Self {
        Self {
            x,
            p,
            recent_nis_failures: std::iter::repeat_n(false, 100).collect(),
            window_size: 100,
            last_nis: 0.0,
            nis_threshold: DEFAULT_NIS_THRESHOLD,
        }
    }

    pub fn predict<F>(&mut self, f_mat: &DMatrix<f64>, q: &DMatrix<f64>, f: F) -> bool
    where
        F: Fn(&DVector<f64>) -> DVector<f64>,
    {
        let next_p = f_mat * &self.p * f_mat.transpose() + q;
        // The caller's closure only normalizes angle coordinates; it is not the process model.
        let next_x = f(&(f_mat * &self.x));
        if !next_p.iter().all(|v| v.is_finite()) || !next_x.iter().all(|v| v.is_finite()) {
            return false;
        }
        self.p = next_p;
        self.x = next_x;
        true
    }

    /// Standard prior-innovation NIS, normalized by `x_add` after the linear update.
    pub fn update<H, S, A>(
        &mut self,
        z: &DVector<f64>,
        h_mat: &DMatrix<f64>,
        r: &DMatrix<f64>,
        h: H,
        z_subtract: S,
        x_add: A,
    ) -> bool
    where
        H: Fn(&DVector<f64>) -> DVector<f64>,
        S: Fn(&DVector<f64>, &DVector<f64>) -> DVector<f64>,
        A: Fn(&DVector<f64>) -> DVector<f64>,
    {
        self.update_checked(z, h_mat, r, h, z_subtract, x_add, true)
    }

    /// As `update`, but an additional caller-supplied physical plausibility gate can
    /// reject a measurement even when its NIS is within the statistical threshold.
    /// A rejected measurement records the gate event and commits neither x nor P.
    // The standard update plus one boolean follows its existing seven-parameter generic form.
    #[allow(clippy::too_many_arguments)]
    pub fn update_checked<H, S, A>(
        &mut self,
        z: &DVector<f64>,
        h_mat: &DMatrix<f64>,
        r: &DMatrix<f64>,
        h: H,
        z_subtract: S,
        x_add: A,
        physical_gate_passed: bool,
    ) -> bool
    where
        H: Fn(&DVector<f64>) -> DVector<f64>,
        S: Fn(&DVector<f64>, &DVector<f64>) -> DVector<f64>,
        A: Fn(&DVector<f64>) -> DVector<f64>,
    {
        let n = self.x.len();
        let z_pred = h(&self.x);
        let innovation = z_subtract(z, &z_pred);
        let s_mat = h_mat * &self.p * h_mat.transpose() + r;
        let Some(s_inv) = s_mat.clone().try_inverse() else {
            return false;
        };
        let k = &self.p * h_mat.transpose() * &s_inv;
        let i_kh = DMatrix::identity(n, n) - &k * h_mat;
        let next_p = &i_kh * &self.p * i_kh.transpose() + &k * r * k.transpose();
        let next_x = x_add(&(&self.x + &k * &innovation));
        if !next_p.iter().all(|v| v.is_finite()) || !next_x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let nis = innovation.clone().transpose() * &s_inv * &innovation;
        let nis = nis[(0, 0)];
        // Positive infinity is a failed gate, while NaN (an invalid statistic) is not a
        // finite gate exceedance. The caller separately rejects invalid covariance/state.
        let failed = !physical_gate_passed || (!nis.is_nan() && nis > self.nis_threshold);
        self.recent_nis_failures.push_back(failed);
        while self.recent_nis_failures.len() > self.window_size.max(1) {
            self.recent_nis_failures.pop_front();
        }
        self.last_nis = nis;
        // A statistical outlier is not a measurement update. Record the gate event but
        // leave x/P at their predicted values so an associated target cannot be pulled
        // into an outlier association. The caller sees false and must not count success.
        if failed {
            // Do not inflate covariance on rejection: that would make the same rejected
            // association easier to accept on the next frame instead of remaining gated.
            return false;
        }
        self.p = next_p;
        self.x = next_x;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_multiplies_state_by_transition_matrix() {
        let mut kf =
            ExtendedKalmanFilter::new(DVector::from_vec(vec![3.0, 1.25]), DMatrix::identity(2, 2));
        let f = DMatrix::from_row_slice(2, 2, &[1.0, 0.1, 0.0, 1.0]);
        let q = DMatrix::identity(2, 2) * 1e-6;
        assert!(kf.predict(&f, &q, |x| x.clone()));
        assert!((kf.x[0] - 3.125).abs() < 1e-12);
        assert!((kf.x[1] - 1.25).abs() < 1e-12);
        // A second prediction without any update must advance again.
        assert!(kf.predict(&f, &q, |x| x.clone()));
        assert!((kf.x[0] - 3.25).abs() < 1e-12);
    }

    #[test]
    fn standard_nis_is_prior_and_uses_chi_square_threshold_and_full_window() {
        let mut kf = ExtendedKalmanFilter::new(DVector::zeros(4), DMatrix::identity(4, 4));
        assert_eq!(kf.recent_nis_failures.len(), 100);
        assert!(!kf.recent_nis_failures.iter().any(|failed| *failed));
        let h = DMatrix::identity(4, 4);
        let r = DMatrix::identity(4, 4) * 0.1;
        for nis in [8.0_f64, 10.0] {
            // Each case begins from the same prior so its innovation covariance is I + R.
            kf.x = DVector::zeros(4);
            kf.p = DMatrix::identity(4, 4);
            let z = DVector::from_vec(vec![(nis * 1.1).sqrt(), 0.0, 0.0, 0.0]);
            let accepted = kf.update(&z, &h, &r, |x| x.clone(), |a, b| a - b, |x| x.clone());
            assert_eq!(accepted, nis < kf.nis_threshold);
            assert!((kf.last_nis - nis).abs() < 1e-9);
            assert_eq!(
                kf.recent_nis_failures.back().copied(),
                Some(nis > kf.nis_threshold)
            );
        }
        assert_eq!(kf.recent_nis_failures.iter().filter(|v| **v).count(), 1);
        // The rejected NIS=10 attempt did not change the prior x/P.
        assert!(kf.x.iter().all(|v| *v == 0.0));
        assert_eq!(
            kf.p,
            DMatrix::identity(4, 4),
            "rejection mutates neither x nor P"
        );
    }

    #[test]
    fn repeated_statistical_outlier_never_becomes_an_accepted_update() {
        let mut kf = ExtendedKalmanFilter::new(DVector::zeros(4), DMatrix::identity(4, 4));
        kf.nis_threshold = 13.276_704_170_382_685;
        let h = DMatrix::identity(4, 4);
        let r = DMatrix::identity(4, 4) * 0.1;
        // NIS 13.38: just outside the rest gate, analogous to the 0.85 m outlier.
        let z = DVector::from_vec(vec![(13.38_f64 * 1.1).sqrt(), 0.0, 0.0, 0.0]);
        for _ in 0..80 {
            assert!(!kf.update(&z, &h, &r, |x| x.clone(), |a, b| a - b, |x| x.clone()));
            assert!(kf.x.iter().all(|v| *v == 0.0));
            assert_eq!(kf.p, DMatrix::identity(4, 4));
        }
        assert_eq!(kf.recent_nis_failures.iter().filter(|v| **v).count(), 80);
        assert!(kf.last_nis > kf.nis_threshold);
    }
}
