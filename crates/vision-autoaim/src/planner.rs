use crate::{
    config::AutoAimConfig,
    mpc::{AxisConfig, MpcAxis},
    plan::Plan,
    target::Target,
};
use nalgebra::Vector4;
use thiserror::Error;
use vision_core::{math::limit_rad, time::Nanos, trajectory::Trajectory};

pub const DT: f64 = 0.01;
pub const HALF_HORIZON: usize = 50;
pub const HORIZON: usize = HALF_HORIZON * 2;
type ReferencePair = (Vec<[f64; 2]>, Vec<[f64; 2]>);
#[derive(Debug, Error)]
pub enum PlannerError {
    #[error("invalid MPC parameters")]
    InvalidConfig,
    #[error("MPC has not been initialized")]
    SolverMissing,
}

#[derive(Debug, Clone)]
pub struct Planner {
    cfg: AutoAimConfig,
    yaw_mpc: MpcAxis,
    pitch_mpc: MpcAxis,
    locked_armor_id: Option<usize>,
    debug_xyza: Vector4<f64>,
}

impl Planner {
    pub fn new(cfg: &AutoAimConfig) -> Result<Self, PlannerError> {
        let mk = |q: [f64; 2], r: f64, max_acc: f64, max_vel: f64| AxisConfig {
            dt: DT,
            horizon: HORIZON,
            q,
            r,
            // Low penalty for accurate unconstrained convergence; tuned against the
            // production Q/R scale with an explicit dual-residual stopping rule.
            rho: 5.0,
            max_acc,
            max_vel,
        };
        let yaw_mpc = MpcAxis::new(mk(
            cfg.planner.q_yaw,
            cfg.planner.r_yaw,
            cfg.planner.max_yaw_acc,
            cfg.planner.max_yaw_vel,
        ))
        .ok_or(PlannerError::InvalidConfig)?;
        let pitch_mpc = MpcAxis::new(mk(
            cfg.planner.q_pitch,
            cfg.planner.r_pitch,
            cfg.planner.max_pitch_acc,
            cfg.planner.max_pitch_vel,
        ))
        .ok_or(PlannerError::InvalidConfig)?;
        Ok(Self {
            cfg: cfg.clone(),
            yaw_mpc,
            pitch_mpc,
            locked_armor_id: None,
            debug_xyza: Vector4::zeros(),
        })
    }
    pub fn debug_xyza(&self) -> Vector4<f64> {
        self.debug_xyza
    }
    pub fn reset(&mut self) {
        self.locked_armor_id = None;
    }

    /// Delay-compensated entry point used by the runtime. Both a camera timestamp and
    /// a processing time are explicit, so replay never consults a wall clock.
    pub fn plan_at(&mut self, target: Option<Target>, bullet_speed: f64, now: Nanos) -> Plan {
        let Some(mut target) = target else {
            self.locked_armor_id = None;
            return Plan::none();
        };
        let delay = if target.state()[7].abs() > self.cfg.planner.decision_speed {
            self.cfg.planner.high_speed_delay
        } else {
            self.cfg.planner.low_speed_delay
        };
        let frame_time = target.frame_time().0;
        if now.0 < frame_time {
            return Plan::none();
        }
        let dt = (now.0 - frame_time) as f64 * 1e-9 + delay;
        let advance = (dt * 1e9).round();
        if !dt.is_finite()
            || dt < 0.0
            || !advance.is_finite()
            || advance < 0.0
            || advance > i64::MAX as f64
        {
            return Plan::none();
        }
        let Some(future) = frame_time.checked_add(advance as i64) else {
            return Plan::none();
        };
        target.predict(Nanos(future));
        self.plan_target(target, bullet_speed)
    }

    pub fn plan(&mut self, target: Option<Target>, bullet_speed: f64) -> Plan {
        let Some(target) = target else {
            self.locked_armor_id = None;
            return Plan::none();
        };
        self.plan_target(target, bullet_speed)
    }

    fn plan_target(&mut self, mut target: Target, bullet_speed: f64) -> Plan {
        let Some(bullet_speed) = crate::config::usable_bullet_speed(bullet_speed) else {
            return Plan::none();
        };
        let c = self.cfg.planner.clone();
        target.damp_planning_velocity(
            c.linear_deadband,
            c.linear_full_speed,
            c.angular_deadband,
            c.angular_full_speed,
        );
        let id = self.armor_id(&target);
        if id >= target.armor_num {
            return Plan::none();
        }
        let mut fly_time = 0.0;
        for _ in 0..3 {
            let mut predicted = target.clone();
            predicted.predict_dt(fly_time);
            let xyza = predicted.armor_xyza_list()[id];
            let distance = xyza.x.hypot(xyza.y);
            let traj = Trajectory::solve(bullet_speed, distance, xyza.z);
            if traj.unsolvable {
                return Plan::none();
            }
            fly_time = traj.fly_time;
        }
        let mut predicted = target.clone();
        predicted.predict_dt(fly_time);
        let aim_xyza = predicted.armor_xyza_list()[id];
        self.debug_xyza = aim_xyza;
        let Some((yaw0, _)) = self.aim_at(&predicted, id, bullet_speed) else {
            return Plan::none();
        };
        let Some((yaw_ref, pitch_ref)) = self.get_trajectory(&predicted, id, yaw0, bullet_speed)
        else {
            return Plan::none();
        };
        let Some(yaw_sol) = self.yaw_mpc.solve([yaw_ref[0][0], yaw_ref[0][1]], &yaw_ref) else {
            return Plan::none();
        };
        let Some(pitch_sol) = self
            .pitch_mpc
            .solve([pitch_ref[0][0], pitch_ref[0][1]], &pitch_ref)
        else {
            return Plan::none();
        };
        let half = HALF_HORIZON;
        if half + 2 >= HORIZON || half >= yaw_sol.u.len() {
            return Plan::none();
        }
        let target_yaw = limit_rad(yaw_ref[half][0] + yaw0);
        let target_pitch = pitch_ref[half][0];
        let mut plan = Plan::none();
        plan.control = true;
        plan.target_yaw = target_yaw as f32;
        plan.target_pitch = target_pitch as f32;
        plan.yaw = (limit_rad(yaw_sol.x[half][0] + yaw0)) as f32;
        plan.yaw_vel = yaw_sol.x[half][1] as f32;
        plan.yaw_acc = yaw_sol.u[half] as f32;
        plan.pitch = pitch_sol.x[half][0] as f32;
        plan.pitch_vel = pitch_sol.x[half][1] as f32;
        plan.pitch_acc = pitch_sol.u[half] as f32;
        let offset = 2;
        let yaw_error = limit_rad(yaw_ref[half + offset][0] - yaw_sol.x[half + offset][0]);
        let pitch_error = pitch_ref[half + offset][0] - pitch_sol.x[half + offset][0];
        plan.fire = c.auto_fire && yaw_error.hypot(pitch_error) < c.fire_thresh;
        plan.fric_on = c.auto_fire;
        const MAX_CORRECTION: f64 = 0.2 / 57.3;
        let yc = limit_rad(plan.yaw as f64 - plan.target_yaw as f64)
            .clamp(-MAX_CORRECTION, MAX_CORRECTION);
        let pc =
            (plan.pitch as f64 - plan.target_pitch as f64).clamp(-MAX_CORRECTION, MAX_CORRECTION);
        plan.yaw = (limit_rad(plan.target_yaw as f64 + yc)) as f32;
        plan.pitch = (plan.target_pitch as f64 + pc) as f32;
        if [
            plan.yaw,
            plan.yaw_vel,
            plan.yaw_acc,
            plan.pitch,
            plan.pitch_vel,
            plan.pitch_acc,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            plan
        } else {
            Plan::none()
        }
    }

    fn aim_at(&self, target: &Target, id: usize, bullet_speed: f64) -> Option<(f64, f64)> {
        let a = *target.armor_xyza_list().get(id)?;
        let distance = a.x.hypot(a.y);
        let azim = a.y.atan2(a.x);
        let traj = Trajectory::solve(bullet_speed, distance, a.z);
        if traj.unsolvable {
            return None;
        }
        let c = &self.cfg.planner;
        let parallax = c.camera_muzzle_offset.atan2(distance.max(0.5));
        Some((
            limit_rad(azim + c.yaw_offset),
            -traj.pitch - c.pitch_offset - parallax,
        ))
    }

    fn get_trajectory(
        &self,
        target: &Target,
        id: usize,
        yaw0: f64,
        bullet_speed: f64,
    ) -> Option<ReferencePair> {
        let mut work = target.clone();
        work.predict_dt(-DT * (HALF_HORIZON as f64 + 1.0));
        let mut last = self.aim_at(&work, id, bullet_speed)?;
        work.predict_dt(DT);
        let mut current = self.aim_at(&work, id, bullet_speed)?;
        let mut reference = limit_rad(current.0 - yaw0);
        let mut yaw_ref = vec![[0.0; 2]; HORIZON];
        let mut pitch_ref = vec![[0.0; 2]; HORIZON];
        for i in 0..HORIZON {
            work.predict_dt(DT);
            let next = self.aim_at(&work, id, bullet_speed)?;
            let yv = limit_rad(next.0 - last.0) / (2.0 * DT);
            let pv = (next.1 - last.1) / (2.0 * DT);
            yaw_ref[i] = [reference, yv];
            pitch_ref[i] = [current.1, pv];
            reference += limit_rad(next.0 - current.0);
            last = current;
            current = next;
        }
        Some((yaw_ref, pitch_ref))
    }

    fn armor_id(&mut self, target: &Target) -> usize {
        let armors = target.armor_xyza_list();
        if armors.is_empty() {
            return 0;
        }
        let state = target.state();
        let center_yaw = state[2].atan2(state[0]);
        let score = |id: usize| limit_rad(armors[id].w - center_yaw).abs();
        let mut best = 0;
        let mut best_score = score(0);
        for i in 1..armors.len() {
            let sc = score(i);
            if sc < best_score {
                best = i;
                best_score = sc;
            }
        }
        let Some(locked) = self.locked_armor_id.filter(|&id| id < armors.len()) else {
            self.locked_armor_id = Some(best);
            return best;
        };
        let locked_score = score(locked);
        if locked_score > 55.0_f64.to_radians() || best_score + 6.0_f64.to_radians() < locked_score
        {
            self.locked_armor_id = Some(best);
            best
        } else {
            locked
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        armor::{Armor, ArmorName, ArmorType, Color},
        solver::Solver,
    };
    fn cfg() -> AutoAimConfig {
        AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap()
    }
    #[test]
    fn planner_returns_no_control_without_target_or_for_invalid_speed_input() {
        let c = cfg();
        let mut p = Planner::new(&c).unwrap();
        assert_eq!(p.plan(None, 22.0), Plan::none());
        let t = Target::manual(0.0, 0.0, 0.2, 0.15);
        for speed in [f64::NAN, f64::INFINITY, 0.0, -1.0, 9.9, 25.1, 27.0, 30.0] {
            let invalid = p.plan(Some(t.clone()), speed);
            assert_eq!(invalid, Plan::none(), "speed {speed}");
        }
    }
    #[test]
    fn static_target_plan_is_finite_bounded_and_requests_friction_wheels_only_when_auto() {
        let c = cfg();
        let solver = Solver::new(&c);
        let pts = solver
            .project_world_armor(
                nalgebra::Vector3::new(3.0, 0.0, 0.12),
                0.0,
                ArmorType::Small,
                ArmorName::One,
            )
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
        let p = [1., 64., 1., 64., 1., 64., 0.4, 100., 1e-3, 1e-3, 1.];
        let mut target = Target::from_armor(&armor, Nanos(0), 0.2, 4, &p).unwrap();
        for _ in 0..5 {
            target.update(&armor);
        }
        target.frame_time = Nanos(100_000_000);
        let mut planner = Planner::new(&c).unwrap();
        let plan = planner.plan_at(Some(target.clone()), 22.0, Nanos(100_000_000));
        assert!(plan.control, "finite finite-target plan expected: {plan:?}");
        assert!(plan.fric_on);
        assert!(
            plan.yaw.is_finite()
                && plan.pitch.is_finite()
                && plan.yaw_acc.abs() <= c.planner.max_yaw_acc as f32 + 1e-2
                && plan.pitch_acc.abs() <= c.planner.max_pitch_acc as f32 + 1e-2
        );
        assert!(plan.yaw.to_degrees().abs() < 20.0);
        let mut t = target.clone();
        t.update(&armor);
        for _ in 0..5 {
            t.update(&armor);
        }
        t.frame_time = Nanos(500_000_000);
        assert_eq!(
            planner.plan_at(Some(t.clone()), 22.0, Nanos(400_000_000)),
            Plan::none()
        );
        planner.reset();
        let mut no_auto = c.clone();
        no_auto.planner.auto_fire = false;
        no_auto.shooter.auto_fire = false;
        let mut p2 = Planner::new(&no_auto).unwrap();
        let out = p2.plan_at(Some(t), 22.0, Nanos(500_000_000));
        assert!(out.control && !out.fire && !out.fric_on, "{out:?}");
    }
}
