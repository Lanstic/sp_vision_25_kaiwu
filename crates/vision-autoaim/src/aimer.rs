use crate::{
    armor::ArmorName,
    config::{usable_bullet_speed, AimerConfig},
    plan::AimCommand,
    target::Target,
};
use nalgebra::{Vector3, Vector4};
use vision_core::{math::limit_rad, time::Nanos, trajectory::Trajectory};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AimPoint {
    pub valid: bool,
    pub xyza: Vector4<f64>,
}

#[derive(Debug, Clone)]
pub struct Aimer {
    cfg: AimerConfig,
    lock_id: Option<usize>,
    pub debug_aim_point: AimPoint,
}

impl Aimer {
    pub fn new(cfg: AimerConfig) -> Self {
        Self {
            cfg,
            lock_id: None,
            debug_aim_point: AimPoint::default(),
        }
    }

    pub fn reset(&mut self) {
        self.lock_id = None;
        self.debug_aim_point = AimPoint::default();
    }

    /// `timestamp` is the camera frame time and `now` the processing deadline; both are explicit.
    pub fn aim(
        &mut self,
        targets: &[Target],
        timestamp: Nanos,
        now: Nanos,
        bullet_speed: f64,
        to_now: bool,
    ) -> AimCommand {
        let Some(original) = targets.first().cloned() else {
            self.debug_aim_point = AimPoint::default();
            return AimCommand::NONE;
        };
        let mut target = original;
        let omega = target.state()[7];
        let delay = if omega.abs() > self.cfg.decision_speed {
            self.cfg.high_speed_delay
        } else {
            self.cfg.low_speed_delay
        };
        let Some(bullet_speed) = usable_bullet_speed(bullet_speed) else {
            self.debug_aim_point = AimPoint::default();
            return AimCommand::NONE;
        };
        let processing = if to_now {
            if now.0 < timestamp.0 {
                self.debug_aim_point = AimPoint::default();
                return AimCommand::NONE;
            }
            (now.0 - timestamp.0) as f64 * 1e-9 + delay
        } else {
            0.005 + delay
        };
        if !processing.is_finite() || processing < 0.0 {
            return AimCommand::NONE;
        }
        let future = timestamp.saturating_add((processing * 1e9) as i64);
        target.predict(future);
        let first = self.choose_aim_point(&target);
        self.debug_aim_point = first;
        if !first.valid {
            return AimCommand::NONE;
        }
        let xyz0 = first.xyza.fixed_rows::<3>(0).into_owned();
        let distance0 = xyz0.x.hypot(xyz0.y);
        let trajectory0 = Trajectory::solve(bullet_speed, distance0, xyz0.z);
        if trajectory0.unsolvable {
            self.debug_aim_point.valid = false;
            return AimCommand::NONE;
        }
        let mut prev_fly = trajectory0.fly_time;
        let mut current = trajectory0;
        let mut converged = false;
        for _ in 0..10 {
            let mut predicted = target.clone();
            predicted.predict(future.saturating_add((prev_fly * 1e9) as i64));
            let aim = self.choose_aim_point(&predicted);
            self.debug_aim_point = aim;
            if !aim.valid {
                return AimCommand::NONE;
            }
            let xyz = Vector3::new(aim.xyza.x, aim.xyza.y, aim.xyza.z);
            current = Trajectory::solve(bullet_speed, xyz.x.hypot(xyz.y), xyz.z);
            if current.unsolvable {
                self.debug_aim_point.valid = false;
                return AimCommand::NONE;
            }
            if (current.fly_time - prev_fly).abs() < 0.001 {
                converged = true;
                break;
            }
            prev_fly = current.fly_time;
        }
        let _ = converged;
        if !converged {
            self.debug_aim_point.valid = false;
            return AimCommand::NONE;
        }
        let xyz = Vector3::new(
            self.debug_aim_point.xyza.x,
            self.debug_aim_point.xyza.y,
            self.debug_aim_point.xyza.z,
        );
        AimCommand {
            control: true,
            yaw: limit_rad(xyz.y.atan2(xyz.x) + self.cfg.yaw_offset),
            pitch: -(current.pitch + self.cfg.pitch_offset),
        }
    }

    fn choose_aim_point(&mut self, target: &Target) -> AimPoint {
        let state = target.state();
        let list = target.armor_xyza_list();
        let count = list.len();
        if count == 0 {
            return AimPoint::default();
        }
        if !target.jumped {
            return AimPoint {
                valid: true,
                xyza: list[0],
            };
        }
        let center_yaw = state[2].atan2(state[0]);
        let delta: Vec<f64> = list.iter().map(|a| limit_rad(a.w - center_yaw)).collect();
        if state[7].abs() <= 2.0 && target.name != ArmorName::Outpost {
            let ids: Vec<usize> = (0..count)
                .filter(|&i| delta[i].abs() <= 60.0_f64.to_radians())
                .collect();
            if ids.is_empty() {
                return AimPoint {
                    valid: false,
                    xyza: list[0],
                };
            }
            if ids.len() > 1 {
                let (id0, id1) = (ids[0], ids[1]);
                if self.lock_id != Some(id0) && self.lock_id != Some(id1) {
                    self.lock_id = Some(if delta[id0].abs() < delta[id1].abs() {
                        id0
                    } else {
                        id1
                    });
                }
                let id = self.lock_id.unwrap_or(id0);
                return AimPoint {
                    valid: id < count,
                    xyza: list[id.min(count - 1)],
                };
            }
            self.lock_id = None;
            return AimPoint {
                valid: true,
                xyza: list[ids[0]],
            };
        }
        let (coming, leaving) = if target.name == ArmorName::Outpost {
            (70.0_f64.to_radians(), 30.0_f64.to_radians())
        } else {
            (self.cfg.coming_angle, self.cfg.leaving_angle)
        };
        for i in 0..count {
            if delta[i].abs() > coming {
                continue;
            }
            if state[7] > 0.0 && delta[i] < leaving || state[7] < 0.0 && delta[i] > -leaving {
                return AimPoint {
                    valid: true,
                    xyza: list[i],
                };
            }
        }
        AimPoint {
            valid: false,
            xyza: list[0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        armor::{Armor, ArmorName, ArmorType, Color},
        config::AutoAimConfig,
        solver::Solver,
        target::Target,
    };
    #[test]
    fn aim_is_finite_and_respects_config_offsets_and_empty_input() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let solver = Solver::new(&cfg);
        let pts = solver
            .project_world_armor(
                Vector3::new(3.0, 0.2, 0.1),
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
        let target = Target::from_armor(&armor, Nanos(1_000_000_000), 0.2, 4, &p).unwrap();
        let mut aimer = Aimer::new(cfg.aimer.clone());
        assert_eq!(
            aimer.aim(&[], Nanos(1_000_000_000), Nanos(1_000_000_000), 22.0, true),
            AimCommand::NONE
        );
        let c = aimer.aim(
            &[target],
            Nanos(1_000_000_000),
            Nanos(1_000_000_000),
            22.0,
            true,
        );
        assert!(c.control && c.yaw.is_finite() && c.pitch.is_finite());
        assert!(aimer.debug_aim_point.valid);
        let likely = 0.2_f64.atan2(3.0) + cfg.aimer.yaw_offset;
        assert!((limit_rad(c.yaw - likely)).abs() < 0.05);
        assert!(c.pitch < 0.0);
    }

    #[test]
    fn high_omega_uses_spin_branch_not_radius_and_rejects_future_or_unsupported_speed() {
        let cfg = AutoAimConfig::parse_yaml(include_str!("../../../configs/demo.yaml")).unwrap();
        let mut target = Target::manual(3.0, 3.0, 0.2, 0.1);
        target.name = ArmorName::One;
        target.jumped = true;
        target.ekf.x[6] = 30.0_f64.to_radians();
        let mut aimer = Aimer::new(cfg.aimer.clone());
        // With omega>0 the spin branch admits the -60 degree face (delta < +20).
        // Old code read radius 0.2 and took the slow branch, locking +30 degrees.
        let chosen = aimer.choose_aim_point(&target);
        assert!(chosen.valid);
        assert!((limit_rad(chosen.xyza.w - (-60.0_f64).to_radians())).abs() < 1e-6);
        // Negative high angular speed must take the same spin branch (never the slow
        // radius-delay branch): the planned face must differ from the +omega choice.
        target.ekf.x[7] = -30.0_f64.to_radians();
        let reverse = aimer.choose_aim_point(&target);
        assert!(reverse.valid);
        assert!(
            (limit_rad(reverse.xyza.w - chosen.xyza.w)).abs() > 1e-3,
            "negative omega must not use the positive-spin selection"
        );
        let mut target = Target::manual(3.0, 0.0, 0.2, 0.1);
        target.frame_time = Nanos(2_000_000_000);
        for speed in [f64::NAN, f64::INFINITY, 0.0, 9.9, 25.1, 27.0, 30.0] {
            assert_eq!(
                aimer.aim(
                    &[target.clone()],
                    Nanos(2_000_000_000),
                    Nanos(2_000_000_000),
                    speed,
                    true
                ),
                AimCommand::NONE
            );
        }
        assert_eq!(
            aimer.aim(
                &[target],
                Nanos(2_000_000_000),
                Nanos(1_000_000_000),
                22.0,
                true
            ),
            AimCommand::NONE
        );
    }
}
