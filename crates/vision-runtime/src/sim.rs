use crate::engine::{
    ArmorInput, AutoAimEngine, EngineOutput, FrameObservation, GimbalMode, OutputReason,
};
use nalgebra::{UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};
use vision_autoaim::{
    armor::{ArmorName, ArmorType, Color},
    config::AutoAimConfig,
    solver::Solver,
};
use vision_core::{math::limit_rad, time::Nanos};

const STEP_NS: i64 = 10_000_000;
const START_NS: i64 = 1_000_000_000;
pub const SCENARIOS: [&str; 8] = [
    "static",
    "moving",
    "spinning",
    "loss_recovery",
    "safety",
    "auto_fire_disabled",
    "low_confidence",
    "long_gap_recovery",
];
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Telemetry {
    pub valid: bool,
    pub stamp: Option<Nanos>,
    pub quaternion_wxyz: [f64; 4],
    pub yaw: f32,
    pub pitch: f32,
    pub yaw_vel: f32,
    pub pitch_vel: f32,
    pub bullet_speed: f32,
}
impl Telemetry {
    pub fn fresh(now: Nanos, q: [f64; 4], yaw: f64, pitch: f64) -> Self {
        Self {
            valid: true,
            stamp: Some(now),
            quaternion_wxyz: q,
            yaw: yaw as f32,
            pitch: pitch as f32,
            yaw_vel: 0.0,
            pitch_vel: 0.0,
            bullet_speed: 22.0,
        }
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Step {
    pub index: usize,
    pub now: Nanos,
    pub output: EngineOutput,
}
#[derive(Debug, Clone)]
pub struct Simulation {
    pub name: String,
    pub steps: Vec<Step>,
    pub failures: Vec<String>,
    pub fire_requests: usize,
}
impl Simulation {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

fn quat(yaw: f64, pitch: f64) -> [f64; 4] {
    let q = UnitQuaternion::from_euler_angles(0.0, pitch, yaw);
    let q = q.quaternion();
    [q.w, q.i, q.j, q.k]
}
fn stamp(i: usize) -> Nanos {
    Nanos(START_NS + i as i64 * STEP_NS)
}

struct Harness {
    cfg: AutoAimConfig,
    engine: AutoAimEngine,
    generator: Solver,
    yaw: f64,
    pitch: f64,
    sim: Simulation,
}
impl Harness {
    fn new(name: &str, cfg: AutoAimConfig) -> Self {
        let generator = Solver::new(&cfg);
        let engine = AutoAimEngine::new(cfg.clone()).expect("validated config");
        Self {
            cfg,
            engine,
            generator,
            yaw: 0.0,
            pitch: 0.0,
            sim: Simulation {
                name: name.into(),
                steps: Vec::new(),
                failures: Vec::new(),
                fire_requests: 0,
            },
        }
    }
    fn telemetry(&self, now: Nanos) -> Telemetry {
        Telemetry::fresh(now, quat(self.yaw, self.pitch), self.yaw, self.pitch)
    }
    fn render(
        &mut self,
        world: [f64; 3],
        orientation: f64,
        name: ArmorName,
        kind: ArmorType,
    ) -> FrameObservation {
        let q = quat(self.yaw, self.pitch);
        assert!(self.generator.set_quaternion_wxyz(q[0], q[1], q[2], q[3]));
        let pts = self
            .generator
            .project_world_armor(
                Vector3::new(world[0], world[1], world[2]),
                orientation,
                kind,
                name,
            )
            .expect("synthetic target in front of camera");
        FrameObservation {
            stamp: Nanos(0),
            width: 1440,
            height: 1080,
            armors: vec![ArmorInput {
                color: Color::Blue,
                name,
                armor_type: kind,
                confidence: 0.98,
                points: [
                    [pts[0].x, pts[0].y],
                    [pts[1].x, pts[1].y],
                    [pts[2].x, pts[2].y],
                    [pts[3].x, pts[3].y],
                ],
            }],
        }
    }
    fn follow(&mut self, out: &EngineOutput, dt: f64) {
        if !out.plan.control {
            return;
        }
        let dy = limit_rad(out.plan.yaw as f64 - self.yaw).clamp(-4.0 * dt, 4.0 * dt);
        let dp = (out.plan.pitch as f64 - self.pitch).clamp(-3.0 * dt, 3.0 * dt);
        self.yaw += dy;
        self.pitch += dp;
    }
    fn push(&mut self, i: usize, out: EngineOutput) {
        let p = &out.plan;
        if [
            p.yaw,
            p.pitch,
            p.yaw_vel,
            p.pitch_vel,
            p.yaw_acc,
            p.pitch_acc,
            p.target_yaw,
            p.target_pitch,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            self.sim
                .failures
                .push(format!("{i}: non-finite plan fields: {p:?}"));
        }
        if p.fire && (!p.control || !p.fric_on) {
            self.sim
                .failures
                .push(format!("{i}: fire without control/friction request"));
        }
        let non_actuating = matches!(
            out.reason,
            OutputReason::ModeNotAutoAim
                | OutputReason::NoTelemetry
                | OutputReason::TelemetryInvalid
                | OutputReason::TelemetryStale
                | OutputReason::InvalidBulletSpeed
                | OutputReason::NoFrame
                | OutputReason::FrameInvalid
                | OutputReason::FrameStale
                | OutputReason::ClockRegression
                | OutputReason::SampleTimeRegression
                | OutputReason::NoConfirmedTarget
                | OutputReason::TrackingConfirming
                | OutputReason::PlannerUnavailable
        );
        if non_actuating && (p.control || p.fire || p.fric_on) {
            self.sim
                .failures
                .push(format!("{i}: actuation in non-actuating {:?}", out.reason));
        }
        if matches!(
            out.reason,
            OutputReason::Tracking | OutputReason::FireRequested
        ) && !p.control
        {
            self.sim
                .failures
                .push(format!("{i}: tracking output without control"));
        }
        if p.fire != (out.reason == OutputReason::FireRequested) {
            self.sim.failures.push(format!(
                "{i}: fire reason/flag mismatch at {:?}",
                out.reason
            ));
        }
        if p.fric_on
            && !matches!(
                out.reason,
                OutputReason::Tracking | OutputReason::FireRequested
            )
        {
            self.sim
                .failures
                .push(format!("{i}: friction request outside tracking"));
        }
        if let Some(target) = &out.target {
            if target.state.len() != 11 || target.state.iter().any(|v| !v.is_finite()) {
                self.sim
                    .failures
                    .push(format!("{i}: invalid target snapshot"));
            }
            if target.diverged {
                self.sim
                    .failures
                    .push(format!("{i}: diverged target used for aim"));
            }
        }
        if matches!(
            out.reason,
            OutputReason::HoldAfterLoss | OutputReason::Searching
        ) && (p.fire || p.fric_on)
        {
            self.sim
                .failures
                .push(format!("{i}: search/hold requested fire or friction"));
        }
        if p.control {
            if p.yaw_acc.abs() > self.cfg.planner.max_yaw_acc as f32 + 1e-2 {
                self.sim
                    .failures
                    .push(format!("{i}: yaw acceleration bound violated"));
            }
            if p.pitch_acc.abs() > self.cfg.planner.max_pitch_acc as f32 + 1e-2 {
                self.sim
                    .failures
                    .push(format!("{i}: pitch acceleration bound violated"));
            }
            if p.yaw_vel.abs() > self.cfg.planner.max_yaw_vel as f32 + 1e-2 {
                self.sim
                    .failures
                    .push(format!("{i}: yaw velocity bound violated"));
            }
            if p.pitch_vel.abs() > self.cfg.planner.max_pitch_vel as f32 + 1e-2 {
                self.sim
                    .failures
                    .push(format!("{i}: pitch velocity bound violated"));
            }
        }
        if p.fire {
            self.sim.fire_requests += 1;
        }
        self.sim.steps.push(Step {
            index: i,
            now: out.now,
            output: out,
        });
    }
}

fn run_motion(
    name: &str,
    cfg: AutoAimConfig,
    frames: usize,
    motion: impl Fn(f64) -> ([f64; 3], f64, ArmorType, ArmorName),
) -> Simulation {
    let mut h = Harness::new(name, cfg);
    for i in 0..frames {
        let now = stamp(i);
        let t = i as f64 * 1e-2;
        let (world, orientation, kind, armor_name) = motion(t);
        let telemetry = h.telemetry(now);
        let mut frame = h.render(world, orientation, armor_name, kind);
        frame.stamp = now;
        let out = h
            .engine
            .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
        h.follow(&out, 1e-2);
        h.push(i, out);
    }
    let mut sim = h.sim;
    let tracking = |s: &Step| {
        matches!(
            s.output.reason,
            OutputReason::Tracking | OutputReason::FireRequested
        )
    };
    let dynamic = sim
        .steps
        .iter()
        .filter(|s| tracking(s))
        .filter(|s| s.output.plan.yaw_vel.abs() > 1e-3 || s.output.plan.pitch_vel.abs() > 1e-3)
        .count();
    let track_count = sim.steps.iter().filter(|s| tracking(s)).count();
    let first_tracking = sim.steps.iter().position(tracking);
    match name {
        "static" | "moving" | "auto_fire_disabled" => {
            if track_count < 210 {
                sim.failures
                    .push(format!("only {track_count} tracking ticks"));
            }
            if first_tracking.is_some_and(|i| sim.steps[i].output.plan.fire) {
                sim.failures.push("fired on first tracking tick".into());
            }
            if name == "auto_fire_disabled" {
                if sim.fire_requests != 0 || sim.steps.iter().any(|s| s.output.plan.fric_on) {
                    sim.failures
                        .push("auto_fire=false requested fire or friction".into());
                }
            } else if sim.fire_requests < 205 {
                sim.failures
                    .push(format!("only {} fire requests", sim.fire_requests));
            }
            if name == "moving" {
                if dynamic < 100 {
                    sim.failures
                        .push(format!("only {dynamic} nonzero dynamic plans"));
                }
                let max_vel = sim
                    .steps
                    .iter()
                    .map(|s| s.output.plan.yaw_vel.abs())
                    .fold(0.0f32, f32::max);
                if max_vel < 0.02 {
                    sim.failures
                        .push(format!("moving yaw velocity only {max_vel}"));
                }
            }
        }
        "spinning" => {
            if track_count < 250 {
                sim.failures
                    .push(format!("spinning continuity {track_count}/260"));
            }
            if sim.fire_requests < 240 {
                sim.failures
                    .push(format!("spinning fire requests {}", sim.fire_requests));
            }
            if dynamic < 240 {
                sim.failures
                    .push(format!("spinning only {dynamic} dynamic plans"));
            }
            if sim
                .steps
                .iter()
                .skip(10)
                .any(|s| s.output.reason == OutputReason::TrackingConfirming)
            {
                sim.failures
                    .push("spinning restarted confirmation after initial lock".into());
            }
            let max_vel = sim
                .steps
                .iter()
                .map(|s| s.output.plan.yaw_vel.abs())
                .fold(0.0f32, f32::max);
            if max_vel < 0.05 {
                sim.failures
                    .push(format!("spinning yaw velocity only {max_vel}"));
            }
        }
        _ => {}
    }
    sim
}

fn run_low_confidence(name: &str, cfg: AutoAimConfig) -> Simulation {
    let mut h = Harness::new(name, cfg);
    for i in 0..220 {
        let now = stamp(i);
        let telemetry = h.telemetry(now);
        let mut frame = h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small);
        frame.stamp = now;
        // The reference detector uses confidence > min_confidence (0.8 here).
        frame.armors[0].confidence = 0.79;
        let out = h
            .engine
            .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
        h.follow(&out, 1e-2);
        h.push(i, out);
    }
    let mut sim = h.sim;
    if sim
        .steps
        .iter()
        .any(|s| s.output.plan.control || s.output.reason != OutputReason::NoConfirmedTarget)
    {
        sim.failures
            .push("low-confidence detections acquired or controlled".into());
    }
    sim
}

/// A 250 ms frame interval exceeds Tracker's 200 ms coasting limit but is still inside
/// the 300 ms freshness timeout. The same armor is visible again, so tracking restarts
/// Detecting in that frame. Old control history must be discarded during re-confirmation.
fn run_long_gap(name: &str, cfg: AutoAimConfig) -> Simulation {
    let mut h = Harness::new(name, cfg);
    let mut now = Nanos(0);
    for i in 0..181 {
        now = if i == 90 {
            Nanos(stamp(89).0 + 250_000_000)
        } else if i > 90 {
            Nanos(now.0 + STEP_NS)
        } else {
            stamp(i)
        };
        let telemetry = h.telemetry(now);
        let mut frame = h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small);
        frame.stamp = now;
        let out = h
            .engine
            .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
        h.follow(&out, 1e-2);
        h.push(i, out);
    }
    let mut sim = h.sim;
    if sim.steps[90].output.reason != OutputReason::TrackingConfirming
        || sim.steps[90].output.plan.control
    {
        sim.failures
            .push("long frame gap did not return to safe re-confirmation".into());
    }
    if sim.steps[90..94]
        .iter()
        .any(|s| s.output.plan.control || s.output.plan.fire)
    {
        sim.failures
            .push("control/fire during re-confirmation after long frame gap".into());
    }
    let first_tracking = sim
        .steps
        .iter()
        .skip(90)
        .find(|s| {
            matches!(
                s.output.reason,
                OutputReason::Tracking | OutputReason::FireRequested
            )
        })
        .map(|s| s.index);
    let first_fire = sim
        .steps
        .iter()
        .skip(90)
        .filter(|s| s.output.plan.fire)
        .map(|s| s.index)
        .next();
    if first_tracking != Some(94) {
        sim.failures.push(format!(
            "post-gap tracking at {first_tracking:?}, expected 94"
        ));
    }
    if first_tracking.is_some_and(|i| sim.steps[i].output.plan.fire) {
        sim.failures
            .push("fired on first tracking tick after long gap".into());
    }
    if first_fire != Some(95) {
        sim.failures.push(format!(
            "post-gap fire at {first_fire:?}, expected one tick after tracking 95"
        ));
    }
    if sim.fire_requests < 150 {
        sim.failures.push(format!(
            "post-gap recovery tracked/fired too little: {}",
            sim.fire_requests
        ));
    }
    sim
}

pub fn run_named(name: &str, cfg: AutoAimConfig) -> Result<Simulation, String> {
    match name {
        "static" => Ok(run_motion(name, cfg, 220, |_| {
            ([3.0, 0.08, 0.12], 0.0, ArmorType::Small, ArmorName::One)
        })),
        "moving" => Ok(run_motion(name, cfg, 220, |t| {
            (
                [3.0, 0.32 * (0.9 * t).sin(), 0.12 + 0.03 * (0.6 * t).cos()],
                0.0,
                ArmorType::Small,
                ArmorName::One,
            )
        })),
        "spinning" => Ok(run_motion(name, cfg, 260, |t| {
            let a = 2.4 * t;
            let r = 0.2;
            (
                [3.0 + r * a.cos(), r * a.sin(), 0.12],
                a,
                ArmorType::Small,
                ArmorName::Three,
            )
        })),
        "loss_recovery" | "safety" => run_special(name, cfg),
        "auto_fire_disabled" => {
            let mut no_auto = cfg;
            no_auto.planner.auto_fire = false;
            no_auto.shooter.auto_fire = false;
            Ok(run_motion(name, no_auto, 220, |_| {
                ([3.0, 0.08, 0.12], 0.0, ArmorType::Small, ArmorName::One)
            }))
        }
        "low_confidence" => Ok(run_low_confidence(name, cfg)),
        "long_gap_recovery" => Ok(run_long_gap(name, cfg)),
        _ => Err(format!("unknown scenario {name}")),
    }
}

fn run_special(name: &str, cfg: AutoAimConfig) -> Result<Simulation, String> {
    let mut h = Harness::new(name, cfg);
    if name == "loss_recovery" {
        let mut saved_pose = (0.0, 0.0);
        for i in 0..420 {
            // During a search the camera turns away. On the return tick the synthetic target
            // is placed back in the saved view, modelling a vehicle re-entering the field of view.
            if i == 340 {
                h.yaw = saved_pose.0;
                h.pitch = saved_pose.1;
            }
            let now = stamp(i);
            let telemetry = h.telemetry(now);
            let mut frame = if !(40..340).contains(&i) {
                h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small)
            } else {
                FrameObservation {
                    stamp: now,
                    width: 1440,
                    height: 1080,
                    armors: Vec::new(),
                }
            };
            frame.stamp = now;
            let out = h
                .engine
                .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
            h.follow(&out, 1e-2);
            if i == 39 {
                saved_pose = (h.yaw, h.pitch);
            }
            h.push(i, out);
        }
        let first_hold = h
            .sim
            .steps
            .iter()
            .position(|s| s.output.reason == OutputReason::HoldAfterLoss);
        let first_search = h
            .sim
            .steps
            .iter()
            .position(|s| s.output.reason == OutputReason::Searching);
        let first_confirm = first_search.and_then(|i| {
            h.sim
                .steps
                .iter()
                .skip(i)
                .find(|s| s.output.reason == OutputReason::TrackingConfirming)
                .map(|s| s.index)
        });
        let first_tracking = first_search.and_then(|i| {
            h.sim
                .steps
                .iter()
                .skip(i)
                .find(|s| {
                    matches!(
                        s.output.reason,
                        OutputReason::Tracking | OutputReason::FireRequested
                    )
                })
                .map(|s| s.index)
        });
        let first_fire = h
            .sim
            .steps
            .iter()
            .filter(|s| s.output.plan.fire && s.index >= 344)
            .map(|s| s.index)
            .next();
        if first_hold != Some(40) {
            h.sim
                .failures
                .push(format!("hold began at {first_hold:?}, expected 40"));
        }
        // Hold begins on the first tick after the last successful plan (index 39);
        // search starts exactly 2.000 s after that last success.
        if first_search != Some(239) {
            h.sim.failures.push(format!(
                "search began at {first_search:?}, expected 239 after full 2s hold"
            ));
        }
        if first_confirm != Some(340) {
            h.sim.failures.push(format!(
                "re-confirmation began at {first_confirm:?}, expected 340"
            ));
        }
        if first_tracking != Some(344) {
            h.sim.failures.push(format!(
                "tracking recovered at {first_tracking:?}, expected 344"
            ));
        }
        // First recovered fire must strictly follow recovered tracking, never on its first tick.
        if first_fire != Some(345) {
            h.sim.failures.push(format!(
                "recovered fire index {first_fire:?} violates confirmation/onset order"
            ));
        }
    } else {
        for case in [
            "no_telemetry",
            "invalid_telemetry",
            "stale_telemetry",
            "future_telemetry",
            "no_frame",
            "stale_frame",
            "future_frame",
            "idle_mode",
            "buff_mode",
            "clock_regression",
            "telemetry_regression",
            "frame_regression",
            "zero_frame_width",
            "bullet_speed_zero",
            "bullet_speed_high",
            "bullet_speed_nan",
        ] {
            let block_start = h.sim.steps.len();
            for _ in 0..90 {
                let idx = h.sim.steps.len();
                let now = stamp(idx);
                let telemetry = h.telemetry(now);
                let mut frame = h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small);
                frame.stamp = now;
                let out = h
                    .engine
                    .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
                h.follow(&out, 1e-2);
                h.push(idx, out);
            }
            if !h.sim.steps[block_start..]
                .iter()
                .any(|s| s.output.plan.fire)
            {
                h.sim.failures.push(format!(
                    "{case}: following normal block never recovered/fired (started {block_start})"
                ));
            }
            let idx = h.sim.steps.len();
            let now = stamp(idx);
            let mut event_now = now;
            let mut telemetry = h.telemetry(now);
            let mut frame = h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small);
            frame.stamp = now;
            let mut mode = GimbalMode::AutoAim;
            let mut tel_opt = Some(telemetry.clone());
            let mut frame_opt = Some(frame.clone());
            let expected = match case {
                "no_telemetry" => {
                    tel_opt = None;
                    OutputReason::NoTelemetry
                }
                "invalid_telemetry" => {
                    telemetry.valid = false;
                    tel_opt = Some(telemetry.clone());
                    OutputReason::TelemetryInvalid
                }
                "stale_telemetry" => {
                    telemetry.stamp = Some(Nanos(now.0 - 300_000_001));
                    tel_opt = Some(telemetry.clone());
                    OutputReason::TelemetryStale
                }
                "future_telemetry" => {
                    telemetry.stamp = Some(Nanos(now.0 + 1));
                    tel_opt = Some(telemetry.clone());
                    OutputReason::TelemetryStale
                }
                "no_frame" => {
                    frame_opt = None;
                    OutputReason::NoFrame
                }
                "stale_frame" => {
                    frame.stamp = Nanos(now.0 - 300_000_001);
                    frame_opt = Some(frame.clone());
                    OutputReason::FrameStale
                }
                "future_frame" => {
                    frame.stamp = Nanos(now.0 + 1);
                    frame_opt = Some(frame.clone());
                    OutputReason::FrameStale
                }
                "idle_mode" => {
                    mode = GimbalMode::Idle;
                    OutputReason::ModeNotAutoAim
                }
                "buff_mode" => {
                    mode = GimbalMode::SmallBuff;
                    OutputReason::ModeNotAutoAim
                }
                "clock_regression" => {
                    event_now = Nanos(now.0 - 100_000_000);
                    telemetry = h.telemetry(event_now);
                    frame.stamp = event_now;
                    tel_opt = Some(telemetry.clone());
                    frame_opt = Some(frame.clone());
                    OutputReason::ClockRegression
                }
                "telemetry_regression" => {
                    telemetry.stamp = Some(Nanos(now.0 - 100_000_000));
                    tel_opt = Some(telemetry.clone());
                    OutputReason::SampleTimeRegression
                }
                "frame_regression" => {
                    frame.stamp = Nanos(now.0 - 100_000_000);
                    frame_opt = Some(frame.clone());
                    OutputReason::SampleTimeRegression
                }
                "zero_frame_width" => {
                    frame.width = 0;
                    frame_opt = Some(frame.clone());
                    OutputReason::FrameInvalid
                }
                "bullet_speed_zero" => {
                    telemetry.bullet_speed = 0.0;
                    tel_opt = Some(telemetry.clone());
                    OutputReason::InvalidBulletSpeed
                }
                "bullet_speed_high" => {
                    telemetry.bullet_speed = 27.0;
                    tel_opt = Some(telemetry.clone());
                    OutputReason::InvalidBulletSpeed
                }
                "bullet_speed_nan" => {
                    telemetry.bullet_speed = f32::NAN;
                    tel_opt = Some(telemetry.clone());
                    OutputReason::InvalidBulletSpeed
                }
                _ => unreachable!(),
            };
            let out = h
                .engine
                .step(event_now, mode, tel_opt.as_ref(), frame_opt.as_ref());
            if out.reason != expected {
                h.sim.failures.push(format!(
                    "{case}: expected {expected:?}, got {:?}",
                    out.reason
                ));
            }
            h.push(idx, out);
        }
        let block_start = h.sim.steps.len();
        for _ in 0..90 {
            let idx = h.sim.steps.len();
            let now = stamp(idx);
            let telemetry = h.telemetry(now);
            let mut frame = h.render([3.0, 0.08, 0.12], 0.0, ArmorName::One, ArmorType::Small);
            frame.stamp = now;
            let out = h
                .engine
                .step(now, GimbalMode::AutoAim, Some(&telemetry), Some(&frame));
            h.follow(&out, 1e-2);
            h.push(idx, out);
        }
        if !h.sim.steps[block_start..]
            .iter()
            .any(|s| s.output.plan.fire)
        {
            h.sim
                .failures
                .push("final normal block did not recover/fire".into());
        }
        for s in &h.sim.steps {
            if matches!(
                s.output.reason,
                OutputReason::NoTelemetry
                    | OutputReason::TelemetryInvalid
                    | OutputReason::TelemetryStale
                    | OutputReason::NoFrame
                    | OutputReason::FrameStale
                    | OutputReason::ModeNotAutoAim
                    | OutputReason::ClockRegression
                    | OutputReason::SampleTimeRegression
                    | OutputReason::FrameInvalid
                    | OutputReason::InvalidBulletSpeed
            ) && (s.output.plan.control || s.output.plan.fire || s.output.plan.fric_on)
            {
                h.sim.failures.push(format!(
                    "{}: unsafe control in {:?}",
                    s.index, s.output.reason
                ));
            }
        }
        if h.sim.fire_requests == 0 {
            h.sim
                .failures
                .push("steady closed-loop tracking never reached a fire request".into());
        }
    }
    Ok(h.sim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::AutoAimEngine;
    fn cfg() -> AutoAimConfig {
        AutoAimConfig::parse_yaml(include_str!("../../../configs/simulation.yaml")).unwrap()
    }
    #[test]
    fn safe_reasons_never_emit_control() {
        let c = cfg();
        let mut e = AutoAimEngine::new(c.clone()).unwrap();
        let now = Nanos(1_000_000_000);
        let t = Telemetry::fresh(now, quat(0.0, 0.0), 0.0, 0.0);
        let o = e.step(now, GimbalMode::Idle, Some(&t), None);
        assert_eq!(o.reason, OutputReason::ModeNotAutoAim);
        assert!(!o.plan.control && !o.plan.fire && !o.plan.fric_on);
        let o = e.step(now, GimbalMode::AutoAim, None, None);
        assert_eq!(o.reason, OutputReason::NoTelemetry);
        assert!(!o.plan.control);
        let o = e.step(now, GimbalMode::AutoAim, Some(&t), None);
        assert_eq!(o.reason, OutputReason::NoFrame);
        assert!(!o.plan.control);
        let mut old = t.clone();
        old.stamp = Some(Nanos(now.0 - 300_000_001));
        let frame = FrameObservation {
            stamp: now,
            width: 1440,
            height: 1080,
            armors: Vec::new(),
        };
        let o = e.step(now, GimbalMode::AutoAim, Some(&old), Some(&frame));
        assert_eq!(o.reason, OutputReason::TelemetryStale);
        assert!(!o.plan.control && !o.plan.fire && !o.plan.fric_on);
    }
    #[test]
    fn static_closed_loop_is_finite_and_requests_fire_after_lock() {
        let s = run_named("static", cfg()).unwrap();
        assert!(s.passed(), "{:?}", s.failures);
        assert!(s.fire_requests > 0);
        assert!(
            s.steps
                .iter()
                .any(|s| s.output.reason == OutputReason::TrackingConfirming
                    && !s.output.plan.control)
        );
    }
    #[test]
    fn every_synthetic_scenario_satisfies_safety_contract() {
        for name in SCENARIOS {
            let s = run_named(name, cfg()).unwrap();
            assert!(s.passed(), "{name}: {:?}", s.failures);
            assert!(s.steps.len() > 100);
        }
    }
}
