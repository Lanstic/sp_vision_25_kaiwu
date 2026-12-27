use crate::{
    armor::{set_priorities, Armor, ArmorName, ArmorType, Color},
    config::AutoAimConfig,
    solver::Solver,
    target::Target,
};
use vision_core::time::Nanos;

const MAX_FRAME_DT: f64 = 0.2;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerState {
    Lost,
    Detecting,
    Tracking,
    TempLost,
}

#[derive(Debug, Clone)]
pub struct Tracker {
    solver: Solver,
    enemy_color: Color,
    min_detect_count: i32,
    max_temp_lost_count: i32,
    outpost_max_temp_lost_count: i32,
    priority_mode: i32,
    min_confidence: f64,
    detect_count: i32,
    temp_lost_count: i32,
    state: TrackerState,
    last_timestamp: Option<Nanos>,
    target: Option<Target>,
    pending: Option<(ArmorName, ArmorType)>,
    pending_count: i32,
}

fn center_distance(a: &Armor) -> f64 {
    (a.center_norm.x - 0.5).hypot(a.center_norm.y - 0.5)
}
fn same_target(armor: &Armor, target: &Target) -> bool {
    armor.name == target.name && armor.armor_type == target.armor_type
}

impl Tracker {
    pub fn new(config: &AutoAimConfig, solver: Solver) -> Self {
        Self {
            solver,
            enemy_color: config.enemy_color,
            min_detect_count: config.min_detect_count,
            max_temp_lost_count: config.max_temp_lost_count,
            outpost_max_temp_lost_count: config.outpost_max_temp_lost_count,
            priority_mode: config.priority_mode,
            min_confidence: config.min_confidence,
            detect_count: 0,
            temp_lost_count: 0,
            state: TrackerState::Lost,
            last_timestamp: None,
            target: None,
            pending: None,
            pending_count: 0,
        }
    }
    pub fn state(&self) -> TrackerState {
        self.state
    }
    pub fn state_name(&self) -> &'static str {
        match self.state {
            TrackerState::Lost => "lost",
            TrackerState::Detecting => "detecting",
            TrackerState::Tracking => "tracking",
            TrackerState::TempLost => "temp_lost",
        }
    }
    pub fn target(&self) -> Option<&Target> {
        self.target.as_ref()
    }
    pub fn solver_mut(&mut self) -> &mut Solver {
        &mut self.solver
    }
    pub fn reset(&mut self) {
        self.state = TrackerState::Lost;
        self.detect_count = 0;
        self.temp_lost_count = 0;
        self.target = None;
        self.last_timestamp = None;
        self.reset_pending();
    }
    fn reset_pending(&mut self) {
        self.pending = None;
        self.pending_count = 0;
    }
    fn confirm_candidate(&mut self, armor: &Armor, required: i32) -> bool {
        let key = Some((armor.name, armor.armor_type));
        if key == self.pending {
            self.pending_count += 1;
        } else {
            self.pending = key;
            self.pending_count = 1;
        }
        self.pending_count >= required
    }

    fn set_target(&mut self, armor: &Armor, t: Nanos) -> bool {
        let mut solved = armor.clone();
        if !self.solver.solve(&mut solved) {
            return false;
        }
        let (count, radius) = solved.model();
        let is_outpost = solved.name == ArmorName::Outpost;
        let p = if solved.is_balance() {
            [1., 64., 1., 64., 1., 64., 0.4, 100., 1., 1., 1.]
        } else if is_outpost {
            [1., 64., 1., 64., 1., 81., 0.4, 100., 1e-4, 0., 0.]
        } else if solved.name == ArmorName::Base {
            [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-4, 0., 0.]
        } else {
            [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-3, 1e-3, 1.]
        };
        let Some(target) = Target::from_armor(&solved, t, radius, count as usize, &p) else {
            self.target = None;
            return false;
        };
        self.target = Some(target);
        true
    }

    fn update_target(&mut self, armors: &[Armor], t: Nanos) -> bool {
        let Some(mut target) = self.target.take() else {
            return false;
        };
        target.predict(t);
        let matching: Vec<&Armor> = armors.iter().filter(|a| same_target(a, &target)).collect();
        let mut successful_updates = 0;
        for armor in matching {
            let mut solved = armor.clone();
            if self.solver.solve(&mut solved) && target.update(&solved) {
                successful_updates += 1;
            }
        }
        self.target = Some(target);
        // Failed PnP or rejected EKF updates are never "found"; predicted state may only coast.
        successful_updates > 0
    }

    fn state_machine(&mut self, found: bool) {
        use TrackerState::*;
        match self.state {
            Lost => {
                if found {
                    self.state = Detecting;
                    self.detect_count = 1;
                }
            }
            Detecting => {
                if found {
                    self.detect_count += 1;
                    if self.detect_count >= self.min_detect_count {
                        self.state = Tracking;
                    }
                } else {
                    self.detect_count = 0;
                    self.state = Lost;
                }
            }
            Tracking => {
                if !found {
                    self.temp_lost_count = 1;
                    self.state = TempLost;
                }
            }
            TempLost => {
                if found {
                    self.state = Tracking;
                    self.temp_lost_count = 0;
                } else {
                    self.temp_lost_count += 1;
                    let max = if self
                        .target
                        .as_ref()
                        .is_some_and(|t| t.name == ArmorName::Outpost)
                    {
                        self.outpost_max_temp_lost_count
                    } else {
                        self.max_temp_lost_count
                    };
                    if self.temp_lost_count > max {
                        self.state = Lost;
                    }
                }
            }
        }
    }

    /// Update with one camera frame. The returned vector is empty while detecting, lost, or
    /// temporarily missing; callers therefore never steer along a stale target prediction.
    pub fn track(&mut self, armors: &mut Vec<Armor>, t: Nanos) -> Vec<Target> {
        if let Some(last) = self.last_timestamp {
            let dt = (t.0 - last.0) as f64 * 1e-9;
            if self.state != TrackerState::Lost && (dt < 0.0 || dt > MAX_FRAME_DT) {
                self.state = TrackerState::Lost;
                self.target = None;
            }
        }
        self.last_timestamp = Some(t);
        armors.retain(|a| {
            a.color == self.enemy_color
                && a.confidence.is_finite()
                && a.confidence > self.min_confidence
        });
        set_priorities(armors, self.priority_mode);
        armors.sort_by(|a, b| {
            a.near_edge()
                .cmp(&b.near_edge())
                .then(a.priority.cmp(&b.priority))
                .then(center_distance(a).total_cmp(&center_distance(b)))
        });
        let found;
        if self.state == TrackerState::Lost {
            found = if armors.is_empty() {
                false
            } else {
                self.set_target(&armors[0], t)
            };
            self.reset_pending();
        } else {
            let current_index = self.target.as_ref().and_then(|target| {
                armors
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| same_target(a, target))
                    .min_by(|(_, a), (_, b)| center_distance(a).total_cmp(&center_distance(b)))
                    .map(|(i, _)| i)
            });
            if let Some(idx) = current_index {
                let current_near = armors[idx].near_edge();
                let mut switch: Option<usize> = None;
                if current_near {
                    if let Some((i, _)) = armors.iter().enumerate().find(|(_, a)| {
                        self.target.as_ref().is_none_or(|t| !same_target(a, t)) && !a.near_edge()
                    }) {
                        switch = Some(i);
                    }
                }
                if switch.is_none() {
                    if let Some((i, _)) = armors.iter().enumerate().find(|(_, a)| {
                        !a.near_edge()
                            && self
                                .target
                                .as_ref()
                                .is_some_and(|t| !same_target(a, t) && a.priority < t.priority)
                    }) {
                        switch = Some(i);
                    }
                }
                if let Some(i) = switch {
                    let candidate = armors[i].clone();
                    if self.confirm_candidate(&candidate, 2) {
                        found = self.set_target(&candidate, t);
                        self.reset_pending();
                    } else {
                        found = self.update_target(armors, t);
                    }
                } else {
                    self.reset_pending();
                    found = self.update_target(armors, t);
                }
            } else if !armors.is_empty() {
                let chosen = armors[0].clone();
                found = self.set_target(&chosen, t);
                self.reset_pending();
            } else {
                if let Some(target) = self.target.as_mut() {
                    target.predict(t);
                }
                found = false;
                self.reset_pending();
            }
        }
        self.state_machine(found);
        if self.state == TrackerState::Lost {
            return Vec::new();
        }
        if let Some(target) = self.target.as_mut() {
            if target.diverged() || target.nis_gate_exceeded() {
                self.state = TrackerState::Lost;
                return Vec::new();
            }
        }
        if self.state == TrackerState::TempLost && !found {
            return Vec::new();
        }
        self.target.clone().into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector3;
    fn fixture() -> (AutoAimConfig, Solver) {
        let mut cfg =
            AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        cfg.min_detect_count = 2;
        cfg.max_temp_lost_count = 3;
        cfg.enemy_color = Color::Blue;
        let s = Solver::new(&cfg);
        (cfg, s)
    }
    fn obs(solver: &Solver, name: ArmorName, kind: ArmorType, y: f64) -> Armor {
        let pts = solver
            .project_world_armor(Vector3::new(3.0, y, 0.15), 0.0, kind, name)
            .unwrap();
        Armor::from_observation(Color::Blue, name, kind, 0.95, pts, (1440.0, 1080.0))
    }
    fn time(ms: i64) -> Nanos {
        Nanos(ms * 1_000_000)
    }
    #[test]
    fn confirmation_missing_tolerance_and_loss() {
        let (cfg, solver) = fixture();
        let mut tracker = Tracker::new(&cfg, solver);
        let base = obs(
            tracker.solver_for_test(),
            ArmorName::One,
            ArmorType::Small,
            0.0,
        );
        let mut a = vec![base.clone()];
        let out = tracker.track(&mut a, time(0));
        assert_eq!(out.len(), 1);
        assert_eq!(tracker.state(), TrackerState::Detecting);
        let mut a = vec![base.clone()];
        let out = tracker.track(&mut a, time(33));
        assert_eq!(tracker.state(), TrackerState::Tracking);
        assert_eq!(out.len(), 1);
        for i in 1..=3 {
            let out = tracker.track(&mut vec![], time(33 + i * 33));
            assert!(out.is_empty());
            assert_eq!(tracker.state(), TrackerState::TempLost);
        }
        let out = tracker.track(&mut vec![], time(33 + 4 * 33));
        assert!(out.is_empty());
        assert_eq!(tracker.state(), TrackerState::Lost);
        let mut wrong_color = base.clone();
        wrong_color.color = Color::Red;
        assert!(tracker.track(&mut vec![wrong_color], time(400)).is_empty());
        assert_eq!(tracker.state(), TrackerState::Lost);
    }
    #[test]
    fn fallback_is_immediate_and_priority_switch_requires_two_frames() {
        let (cfg, mut solver) = fixture();
        solver.set_identity_gimbal();
        let target_one = obs(&solver, ArmorName::One, ArmorType::Small, 0.3);
        let target_two = obs(&solver, ArmorName::One, ArmorType::Small, 0.34);
        let target_three = obs(&solver, ArmorName::Three, ArmorType::Small, -0.25);
        let mut tracker = Tracker::new(&cfg, Solver::new(&cfg));
        for ms in [0, 33] {
            let mut v = vec![target_one.clone()];
            tracker.track(&mut v, time(ms));
        }
        assert_eq!(tracker.state(), TrackerState::Tracking);
        assert_eq!(tracker.target().unwrap().name, ArmorName::One);
        // Both current and a higher-priority candidate are visible: first frame does not switch. Wait for lock context by direct state already Tracking.
        let mut both = vec![target_two.clone(), target_three.clone()];
        let out = tracker.track(&mut both, time(66));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, ArmorName::One);
        let mut both = vec![target_two.clone(), target_three.clone()];
        let out = tracker.track(&mut both, time(99));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, ArmorName::Three);
        // Primary disappears while another target remains: take the available target in this frame, not HOLD/search.
        let mut available = vec![target_one.clone()];
        let out = tracker.track(&mut available, time(132));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, ArmorName::One);
        let mut other = vec![target_three.clone()];
        let out = tracker.track(&mut other, time(165));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, ArmorName::Three);
        assert_eq!(tracker.state(), TrackerState::Tracking);
    }
    #[test]
    fn persistent_shifted_association_is_repeatedly_rejected_then_reacquired_as_new() {
        let (cfg, _) = fixture();
        let mut tracker = Tracker::new(&cfg, Solver::new(&cfg));
        let good = obs(
            tracker.solver_for_test(),
            ArmorName::One,
            ArmorType::Small,
            0.05,
        );
        for ms in 0..60 {
            let mut frame = vec![good.clone()];
            tracker.track(&mut frame, time(ms * 33));
        }
        assert_eq!(tracker.state(), TrackerState::Tracking);
        // Ordinary rotation well above the stationary gate: NIS relaxation must not
        // waive the independent Cartesian association check.
        tracker.target.as_mut().unwrap().ekf.x[7] = 2.0;
        let before = tracker.target().unwrap().state().clone();
        let shifted = obs(
            tracker.solver_for_test(),
            ArmorName::One,
            ArmorType::Small,
            0.90,
        );
        let mut reacquired = 0;
        for i in 0..20 {
            let mut frame = vec![shifted.clone()];
            let out = tracker.track(&mut frame, time(1980 + i * 33));
            if i < 3 {
                assert!(out.is_empty(), "same-track outlier must never be emitted");
                let target = tracker
                    .target()
                    .expect("old target retained for gating history");
                assert!(
                    target.ekf.last_nis < target.ekf.nis_threshold,
                    "this regression uses NIS-acceptable but physically implausible jump"
                );
                assert!((target.state()[2] - before[2]).abs() < 1e-3);
            } else if i == 3 {
                assert_eq!(tracker.state(), TrackerState::Lost);
                assert!(out.is_empty());
                assert_eq!(
                    tracker
                        .target()
                        .unwrap()
                        .ekf
                        .recent_nis_failures
                        .iter()
                        .filter(|v| **v)
                        .count(),
                    4
                );
                assert!((tracker.target().unwrap().state()[2] - before[2]).abs() < 1e-3);
            } else if i == 4 {
                // The persistent new location is finally acquired as a fresh candidate,
                // never committed into the old rejected track after four failed frames.
                assert_eq!(tracker.state(), TrackerState::Detecting);
                assert_eq!(out.len(), 1);
                assert!((out[0].state()[2] - 0.9).abs() < 0.1);
                reacquired += 1;
            } else if i == 5 {
                assert_eq!(tracker.state(), TrackerState::Tracking);
            }
        }
        assert_eq!(reacquired, 1);
    }

    #[test]
    fn temp_lost_budget_resets_after_a_recovery_so_later_glitches_survive() {
        let (cfg, _) = fixture();
        let mut tracker = Tracker::new(&cfg, Solver::new(&cfg));
        let base = obs(
            tracker.solver_for_test(),
            ArmorName::One,
            ArmorType::Small,
            0.0,
        );
        for ms in [0, 33] {
            let mut frame = vec![base.clone()];
            tracker.track(&mut frame, time(ms));
        }
        assert_eq!(tracker.state(), TrackerState::Tracking);
        for (round, offset) in [0, 132].into_iter().enumerate() {
            for j in 1..=3 {
                let out = tracker.track(&mut vec![], time(offset + 33 * (j + 2)));
                assert!(out.is_empty());
                assert_eq!(tracker.state(), TrackerState::TempLost);
                assert_eq!(tracker.temp_lost_count, j as i32);
            }
            let mut frame = vec![base.clone()];
            let out = tracker.track(&mut frame, time(offset + 33 * 6));
            assert_eq!(tracker.state(), TrackerState::Tracking, "round {round}");
            assert_eq!(out.len(), 1);
            assert_eq!(tracker.temp_lost_count, 0, "recovery clears the old streak");
        }
    }

    impl Tracker {
        fn solver_for_test(&self) -> &Solver {
            &self.solver
        }
    }
}
