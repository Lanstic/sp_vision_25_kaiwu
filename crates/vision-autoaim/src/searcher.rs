use crate::plan::Plan;
use vision_core::{math::limit_rad, time::Nanos};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearcherPhase {
    Idle,
    Hold,
    Search,
}
const REVOLUTION_S: f64 = 4.0;
const PITCH_PERIOD_S: f64 = 2.0;
const PITCH_AMPLITUDE: f64 = 25.0 / 57.3;

#[derive(Debug, Clone)]
pub struct Searcher {
    delay_s: f64,
    searching: bool,
    missing_since: Option<Nanos>,
    in_missing_flow: bool,
    search_start: Option<Nanos>,
    base_yaw: f64,
    base_pitch: f64,
}
impl Searcher {
    pub fn new(delay_s: f64) -> Self {
        Self {
            delay_s: delay_s.max(0.0),
            searching: false,
            missing_since: None,
            in_missing_flow: false,
            search_start: None,
            base_yaw: 0.0,
            base_pitch: 0.0,
        }
    }
    pub fn phase(&self) -> SearcherPhase {
        if self.searching {
            SearcherPhase::Search
        } else if self.in_missing_flow {
            SearcherPhase::Hold
        } else {
            SearcherPhase::Idle
        }
    }
    pub fn reset(&mut self) {
        *self = Self::new(self.delay_s);
    }
    pub fn observe_target(&mut self, plan: &Plan, now: Nanos) {
        if plan.control {
            self.searching = false;
            self.in_missing_flow = false;
            self.missing_since = Some(now);
            self.base_yaw = plan.yaw as f64;
        }
    }
    fn hold(yaw: f64, pitch: f64) -> Plan {
        let mut p = Plan::none();
        p.control = true;
        let y = limit_rad(yaw) as f32;
        p.target_yaw = y;
        p.yaw = y;
        p.target_pitch = pitch as f32;
        p.pitch = pitch as f32;
        p
    }
    pub fn search(&mut self, now: Nanos, current_yaw: f64, current_pitch: f64) -> Plan {
        if self.missing_since.is_none() {
            self.missing_since = Some(now);
        }
        let missing_ns = now.0.saturating_sub(self.missing_since.unwrap().0);
        let delay_ns = (self.delay_s * 1e9).round() as i64;
        self.in_missing_flow = true;
        if !self.searching && missing_ns < delay_ns {
            return Self::hold(current_yaw, current_pitch);
        }
        if !self.searching {
            self.searching = true;
            self.search_start = Some(now);
            self.base_yaw = current_yaw;
            self.base_pitch = current_pitch;
        }
        let elapsed = (now.0 - self.search_start.unwrap().0) as f64 * 1e-9;
        let revolutions = (elapsed / REVOLUTION_S).floor();
        let phase = (elapsed % REVOLUTION_S) / REVOLUTION_S;
        let search_yaw = self.base_yaw - std::f64::consts::TAU * (revolutions + phase);
        let search_pitch = self.base_pitch
            + PITCH_AMPLITUDE * (std::f64::consts::TAU * elapsed / PITCH_PERIOD_S).sin();
        let mut p = Plan::none();
        p.control = true;
        let y = limit_rad(search_yaw) as f32;
        let pp = search_pitch.clamp(-1.2, 1.2) as f32;
        p.target_yaw = y;
        p.yaw = y;
        p.target_pitch = pp;
        p.pitch = pp;
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn unwrap_delta(a: f64, b: f64) -> f64 {
        limit_rad(b - a)
    }
    #[test]
    fn hold_two_seconds_then_continuous_reverse_revolution() {
        let mut s = Searcher::new(2.0);
        let start = Nanos(10_000_000_000);
        let mut target = Plan::none();
        target.control = true;
        target.fire = true;
        target.yaw = 0.35;
        target.target_yaw = 0.35;
        target.pitch = 0.22;
        target.target_pitch = 0.22;
        s.observe_target(&target, start);
        assert_eq!(s.phase(), SearcherPhase::Idle);
        for dt_ms in [200, 1500] {
            let p = s.search(Nanos(start.0 + dt_ms * 1_000_000), -0.10, 0.14);
            assert_eq!(s.phase(), SearcherPhase::Hold);
            assert!(p.control && !p.fire && !p.fric_on);
            assert!((p.yaw as f64 + 0.10).abs() < 1e-5);
            assert!((p.pitch as f64 - 0.14).abs() < 1e-5);
        }
        let scan_start = Nanos(start.0 + 2_000_000_000);
        let initial = s.search(scan_start, -0.10, 0.30);
        assert_eq!(s.phase(), SearcherPhase::Search);
        assert!(initial.control && !initial.fire && !initial.fric_on);
        let mut previous = initial;
        let mut unwrapped = initial.yaw as f64;
        let mut min_pitch = f64::INFINITY;
        let mut max_pitch = f64::NEG_INFINITY;
        let mut max_step: f64 = 0.0;
        let mut quarter = 0.0;
        for i in 1..=400 {
            let now = Nanos(scan_start.0 + i * 10_000_000);
            let p = s.search(now, 0.0, 0.0);
            let step = unwrap_delta(previous.yaw as f64, p.yaw as f64);
            assert!(step <= 1e-4);
            max_step = max_step.max(step.abs());
            unwrapped += step;
            let pp = p.pitch as f64;
            min_pitch = min_pitch.min(pp);
            max_pitch = max_pitch.max(pp);
            if i == 50 {
                quarter = pp;
            }
            assert!(!p.fire && !p.fric_on && p.control);
            previous = p;
        }
        assert!((unwrapped - initial.yaw as f64 + std::f64::consts::TAU).abs() < 0.03);
        assert!(max_step < 0.02);
        assert!(quarter > initial.pitch as f64 + 0.4);
        assert!(max_pitch - min_pitch > 0.82);
    }
}
