use crate::{config::ShooterConfig, plan::Plan, target::Target};
use vision_core::math::limit_rad;

/// Tactical fire gate over the **same plan that will be sent to the gimbal**.
/// The first valid cycle establishes history only; firing requires a previous
/// controlled command, command stability, and measured yaw/pitch alignment.
#[derive(Debug, Clone)]
pub struct Shooter {
    cfg: ShooterConfig,
    last_command: Option<(f32, f32)>,
    pub last_requested_fire: bool,
}
impl Shooter {
    pub fn new(cfg: ShooterConfig) -> Self {
        Self {
            cfg,
            last_command: None,
            last_requested_fire: false,
        }
    }
    pub fn reset(&mut self) {
        self.last_command = None;
        self.last_requested_fire = false;
    }
    pub fn update(
        &mut self,
        plan: &Plan,
        target: Option<&Target>,
        gimbal_yaw: f64,
        gimbal_pitch: f64,
    ) -> bool {
        self.last_requested_fire = false;
        if !plan.control
            || !self.cfg.auto_fire
            || !plan.yaw.is_finite()
            || !plan.pitch.is_finite()
            || !gimbal_yaw.is_finite()
            || !gimbal_pitch.is_finite()
        {
            self.reset();
            return false;
        }
        let Some(target) = target else {
            self.reset();
            return false;
        };
        let distance = target.state()[0].hypot(target.state()[2]);
        let tolerance = if distance > self.cfg.judge_distance {
            self.cfg.second_tolerance
        } else {
            self.cfg.first_tolerance
        };
        let Some((last_yaw, last_pitch)) = self.last_command else {
            self.last_command = Some((plan.yaw, plan.pitch));
            return false;
        };
        let stable = limit_rad((plan.yaw - last_yaw) as f64).abs() < tolerance * 2.0
            && ((plan.pitch - last_pitch) as f64).abs() < tolerance * 2.0;
        let aligned = limit_rad(gimbal_yaw - plan.yaw as f64).abs() < tolerance
            && (gimbal_pitch - plan.pitch as f64).abs() < tolerance;
        self.last_command = Some((plan.yaw, plan.pitch));
        self.last_requested_fire = plan.fire && plan.fric_on && stable && aligned;
        self.last_requested_fire
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        armor::{ArmorName, ArmorType},
        config::AutoAimConfig,
    };
    fn setup(auto: bool) -> (Shooter, Plan, Target) {
        let text = include_str!("../../../configs/demo.yaml").replace(
            "auto_fire: true",
            if auto {
                "auto_fire: true"
            } else {
                "auto_fire: false"
            },
        );
        let cfg = AutoAimConfig::parse_yaml(&text).unwrap();
        let mut target = Target::manual(1.0, 0.0, 0.2, 0.1);
        target.name = ArmorName::One;
        target.armor_type = ArmorType::Small;
        let mut plan = Plan::none();
        plan.control = true;
        plan.fire = true;
        plan.fric_on = true;
        plan.yaw = 0.02;
        plan.pitch = 0.1;
        (Shooter::new(cfg.shooter.clone()), plan, target)
    }
    #[test]
    fn first_cycle_only_learns_history_then_both_axes_must_align() {
        let (mut s, plan, t) = setup(true);
        assert!(
            !s.update(&plan, Some(&t), 0.02, 0.1),
            "first command must never fire"
        );
        assert!(!s.last_requested_fire);
        assert!(s.update(&plan, Some(&t), 0.02, 0.1));
        s.reset();
        assert!(
            !s.update(&plan, Some(&t), 0.02, 0.1),
            "reset forgets history"
        );
        assert!(
            !s.update(&plan, Some(&t), 0.02, 0.1 + 0.2),
            "pitch misaligned"
        );
        assert!(
            !s.update(&plan, Some(&t), 0.02 + 0.2, 0.1),
            "yaw misaligned"
        );
        let (mut off, plan, t) = setup(false);
        assert!(!off.update(&plan, Some(&t), 0.02, 0.1));
        assert!(!off.update(&plan, Some(&t), 0.02, 0.1));
        let (mut s, mut p, t) = setup(true);
        p.control = false;
        assert!(!s.update(&p, Some(&t), 0.02, 0.1));
        let (mut s, mut p, t) = setup(true);
        p.fire = false;
        assert!(!s.update(&p, Some(&t), 0.02, 0.1));
        assert!(!s.update(&p, Some(&t), 0.02, 0.1));
    }
    #[test]
    fn wrapped_command_equivalence_is_stable_and_aligned() {
        let (mut s, mut p, t) = setup(true);
        p.yaw = std::f32::consts::PI - 0.01;
        p.pitch = 0.0;
        assert!(!s.update(&p, Some(&t), p.yaw as f64, 0.0));
        p.yaw = -std::f32::consts::PI + 0.01;
        assert!(s.update(&p, Some(&t), p.yaw as f64, 0.0));
        assert!(s.last_requested_fire);
    }
}
