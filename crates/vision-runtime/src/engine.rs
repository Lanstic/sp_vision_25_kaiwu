use crate::sim::Telemetry;
use nalgebra::Vector2;
use serde::Serialize;
use thiserror::Error;
use vision_autoaim::{
    armor::{Armor, ArmorName, ArmorType, Color},
    config::{usable_bullet_speed, AutoAimConfig},
    plan::Plan,
    planner::{Planner, PlannerError},
    searcher::{Searcher, SearcherPhase},
    shooter::Shooter,
    tracker::{Tracker, TrackerState},
};
use vision_core::time::{is_fresh, Nanos};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GimbalMode {
    Idle,
    AutoAim,
    SmallBuff,
    BigBuff,
}

#[derive(Debug, Clone)]
pub struct ArmorInput {
    pub color: Color,
    pub name: ArmorName,
    pub armor_type: ArmorType,
    pub confidence: f64,
    pub points: [[f64; 2]; 4],
}
#[derive(Debug, Clone)]
pub struct FrameObservation {
    pub stamp: Nanos,
    pub width: u32,
    pub height: u32,
    pub armors: Vec<ArmorInput>,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("configuration is not usable for MPC: {0}")]
    Planner(#[from] PlannerError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputReason {
    ModeNotAutoAim,
    NoTelemetry,
    TelemetryInvalid,
    TelemetryStale,
    InvalidBulletSpeed,
    NoFrame,
    FrameInvalid,
    FrameStale,
    ClockRegression,
    SampleTimeRegression,
    NoConfirmedTarget,
    TrackingConfirming,
    PlannerUnavailable,
    Tracking,
    FireRequested,
    HoldAfterLoss,
    Searching,
}
#[derive(Debug, Clone, Serialize)]
pub struct TargetSnapshot {
    pub name: ArmorName,
    pub state: Vec<f64>,
    pub jumped: bool,
    pub diverged: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct EngineOutput {
    pub now: Nanos,
    pub reason: OutputReason,
    pub tracker_state: &'static str,
    pub plan: Plan,
    pub target: Option<TargetSnapshot>,
}
pub fn safe_output(now: Nanos, reason: OutputReason, tracker_state: &'static str) -> EngineOutput {
    EngineOutput {
        now,
        reason,
        tracker_state,
        plan: Plan::none(),
        target: None,
    }
}

/// Owns the complete auto-aim decision pipeline. All time enters explicitly; no thread,
/// wall clock, hardware handle or inference runtime is hidden inside the engine.
/// Clock high-water marks survive every fail-safe reset on purpose.
pub struct AutoAimEngine {
    config: AutoAimConfig,
    tracker: Tracker,
    planner: Planner,
    shooter: Shooter,
    searcher: Searcher,
    ever_tracked: bool,
    last_now: Option<Nanos>,
    last_frame_stamp: Option<Nanos>,
    last_telemetry_stamp: Option<Nanos>,
}
impl AutoAimEngine {
    pub fn new(config: AutoAimConfig) -> Result<Self, EngineError> {
        let planner = Planner::new(&config)?;
        let tracker = Tracker::new(&config, vision_autoaim::solver::Solver::new(&config));
        let shooter = Shooter::new(config.shooter.clone());
        let searcher = Searcher::new(config.search_delay_s);
        Ok(Self {
            config,
            tracker,
            planner,
            shooter,
            searcher,
            ever_tracked: false,
            last_now: None,
            last_frame_stamp: None,
            last_telemetry_stamp: None,
        })
    }
    pub fn config(&self) -> &AutoAimConfig {
        &self.config
    }
    fn reset(&mut self) {
        self.tracker.reset();
        self.planner.reset();
        self.shooter.reset();
        self.searcher.reset();
        self.ever_tracked = false;
    }
    fn fail(&mut self, now: Nanos, reason: OutputReason) -> EngineOutput {
        self.reset();
        safe_output(now, reason, "lost")
    }

    pub fn step(
        &mut self,
        now: Nanos,
        mode: GimbalMode,
        telemetry: Option<&Telemetry>,
        frame: Option<&FrameObservation>,
    ) -> EngineOutput {
        if self.last_now.is_some_and(|last| now < last) {
            return self.fail(now, OutputReason::ClockRegression);
        }
        // High-water marks are never lowered by reset/fail.
        self.last_now = Some(self.last_now.map_or(now, |last| last.max(now)));
        if mode != GimbalMode::AutoAim {
            return self.fail(now, OutputReason::ModeNotAutoAim);
        }
        let Some(tel) = telemetry else {
            return self.fail(now, OutputReason::NoTelemetry);
        };
        if !tel.valid
            || !tel.quaternion_wxyz.iter().all(|v| v.is_finite())
            || !tel.yaw.is_finite()
            || !tel.pitch.is_finite()
        {
            return self.fail(now, OutputReason::TelemetryInvalid);
        }
        if !is_fresh(now, tel.stamp, self.config.imu_timeout_ns) {
            return self.fail(now, OutputReason::TelemetryStale);
        }
        let Some(tel_stamp) = tel.stamp else {
            return self.fail(now, OutputReason::TelemetryStale);
        };
        // An old-but-not-yet-stale sample is still an out-of-order sample.
        if self
            .last_telemetry_stamp
            .is_some_and(|last| tel_stamp <= last)
        {
            return self.fail(now, OutputReason::SampleTimeRegression);
        }
        // Each independently valid, newer stream advances its own seen-sample watermark
        // even if the other stream or the payload later fails this tick.
        self.last_telemetry_stamp = Some(tel_stamp);
        let Some(bullet) = usable_bullet_speed(tel.bullet_speed as f64) else {
            return self.fail(now, OutputReason::InvalidBulletSpeed);
        };
        let q = tel.quaternion_wxyz;
        if !self
            .tracker
            .solver_mut()
            .set_quaternion_wxyz(q[0], q[1], q[2], q[3])
        {
            return self.fail(now, OutputReason::TelemetryInvalid);
        }
        let Some(frame) = frame else {
            return self.fail(now, OutputReason::NoFrame);
        };
        if !is_fresh(now, Some(frame.stamp), self.config.frame_timeout_ns) {
            return self.fail(now, OutputReason::FrameStale);
        }
        if self
            .last_frame_stamp
            .is_some_and(|last| frame.stamp <= last)
        {
            return self.fail(now, OutputReason::SampleTimeRegression);
        }
        self.last_frame_stamp = Some(frame.stamp);
        if frame.width == 0 || frame.height == 0 {
            return self.fail(now, OutputReason::FrameInvalid);
        }
        let mut armors: Vec<Armor> = frame
            .armors
            .iter()
            .filter_map(|a| {
                let pts = [a.points[0], a.points[1], a.points[2], a.points[3]];
                if pts.iter().flatten().any(|v| !v.is_finite()) || !a.confidence.is_finite() {
                    return None;
                }
                Some(Armor::from_observation(
                    a.color,
                    a.name,
                    a.armor_type,
                    a.confidence,
                    [
                        Vector2::new(pts[0][0], pts[0][1]),
                        Vector2::new(pts[1][0], pts[1][1]),
                        Vector2::new(pts[2][0], pts[2][1]),
                        Vector2::new(pts[3][0], pts[3][1]),
                    ],
                    (frame.width as f64, frame.height as f64),
                ))
            })
            .collect();
        let targets = self.tracker.track(&mut armors, frame.stamp);
        let tracker_state = self.tracker.state_name();
        if targets.is_empty() {
            self.planner.reset();
            self.shooter.reset();
            // Before the first confirmed track, never take ownership of the gimbal. This
            // includes startup empty frames and failed detections.
            if !self.ever_tracked {
                return safe_output(now, OutputReason::NoConfirmedTarget, tracker_state);
            }
            let mut plan = self.searcher.search(now, tel.yaw as f64, tel.pitch as f64);
            plan.fire = false;
            plan.fric_on = false;
            plan.control = true;
            let reason = if self.searcher.phase() == SearcherPhase::Search {
                OutputReason::Searching
            } else {
                OutputReason::HoldAfterLoss
            };
            return EngineOutput {
                now,
                reason,
                tracker_state,
                plan,
                target: None,
            };
        }
        if self.tracker.state() != TrackerState::Tracking {
            // A long frame gap makes Tracker restart in Detecting while the frame is still
            // present. Its old planner and tactical command history must not survive into
            // the first control tick after re-confirmation.
            self.planner.reset();
            self.shooter.reset();
            self.searcher.reset();
            return safe_output(now, OutputReason::TrackingConfirming, tracker_state);
        }
        self.ever_tracked = true;
        let target = targets[0].clone();
        let snapshot = TargetSnapshot {
            name: target.name,
            state: target.state().iter().copied().collect(),
            jumped: target.jumped,
            diverged: target.diverged(),
        };
        if snapshot.diverged {
            self.planner.reset();
            self.shooter.reset();
            return safe_output(now, OutputReason::PlannerUnavailable, tracker_state);
        }
        let mut plan = self.planner.plan_at(Some(target.clone()), bullet, now);
        if !plan.control || !plan.yaw.is_finite() || !plan.pitch.is_finite() {
            // A visible but unsolvable target follows the same hold-then-search flow as a
            // missing target, with no fire/friction request. The missing clock starts at the
            // last successful plan and is never allowed to skip the hold interval.
            self.planner.reset();
            self.shooter.reset();
            let mut fallback = self.searcher.search(now, tel.yaw as f64, tel.pitch as f64);
            fallback.fire = false;
            fallback.fric_on = false;
            fallback.control = true;
            let reason = if self.searcher.phase() == SearcherPhase::Search {
                OutputReason::Searching
            } else {
                OutputReason::HoldAfterLoss
            };
            return EngineOutput {
                now,
                reason,
                tracker_state,
                plan: fallback,
                target: Some(snapshot),
            };
        }
        self.searcher.observe_target(&plan, now);
        // Fire is gated against this exact planner output, including measured pitch. No
        // independently evolving Aimer armor lock can disagree with the dispatched plan.
        let tactical_fire =
            self.shooter
                .update(&plan, Some(&target), tel.yaw as f64, tel.pitch as f64);
        plan.fire = plan.fire && tactical_fire;
        plan.fric_on = plan.fric_on && plan.control;
        plan.control = true;
        let reason = if plan.fire {
            OutputReason::FireRequested
        } else {
            OutputReason::Tracking
        };
        EngineOutput {
            now,
            reason,
            tracker_state,
            plan,
            target: Some(snapshot),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> AutoAimEngine {
        AutoAimEngine::new(
            AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn rejected_telemetry_payload_still_advances_its_own_sample_watermark() {
        let mut e = engine();
        let first = Nanos(1_000_000_000);
        let mut t = Telemetry::fresh(first, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0);
        t.bullet_speed = 0.0; // valid timestamp/payload, unusable later in the validation chain
        assert_eq!(
            e.step(first, GimbalMode::AutoAim, Some(&t), None).reason,
            OutputReason::InvalidBulletSpeed
        );
        // Still inside the freshness timeout, but the rejected sample already set the mark.
        let now = Nanos(1_010_000_000);
        let mut older = Telemetry::fresh(now, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0);
        older.stamp = Some(first);
        assert_eq!(
            e.step(now, GimbalMode::AutoAim, Some(&older), None).reason,
            OutputReason::SampleTimeRegression
        );
    }

    #[test]
    fn invalid_frame_payload_still_advances_its_own_sample_watermark() {
        let mut e = engine();
        let first = Nanos(1_000_000_000);
        let tel = Telemetry::fresh(first, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0);
        let invalid = FrameObservation {
            stamp: first,
            width: 0,
            height: 1080,
            armors: Vec::new(),
        };
        assert_eq!(
            e.step(first, GimbalMode::AutoAim, Some(&tel), Some(&invalid))
                .reason,
            OutputReason::FrameInvalid
        );
        let now = Nanos(1_010_000_000);
        let tel = Telemetry::fresh(now, [1.0, 0.0, 0.0, 0.0], 0.0, 0.0);
        let older = FrameObservation {
            stamp: first,
            width: 1440,
            ..invalid
        };
        assert_eq!(
            e.step(now, GimbalMode::AutoAim, Some(&tel), Some(&older))
                .reason,
            OutputReason::SampleTimeRegression
        );
    }
}
