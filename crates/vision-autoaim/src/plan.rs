#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimCommand {
    pub control: bool,
    pub yaw: f64,
    pub pitch: f64,
}
impl AimCommand {
    pub const NONE: Self = Self {
        control: false,
        yaw: 0.0,
        pitch: 0.0,
    };
}

/// Internal planning output. `fire` here is only a candidate; runtime applies actual fire gates.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Plan {
    pub control: bool,
    pub fire: bool,
    pub target_yaw: f32,
    pub target_pitch: f32,
    pub yaw: f32,
    pub yaw_vel: f32,
    pub yaw_acc: f32,
    pub pitch: f32,
    pub pitch_vel: f32,
    pub pitch_acc: f32,
    pub fric_on: bool,
}
impl Default for Plan {
    fn default() -> Self {
        Self {
            control: false,
            fire: false,
            target_yaw: 0.0,
            target_pitch: 0.0,
            yaw: 0.0,
            yaw_vel: 0.0,
            yaw_acc: 0.0,
            pitch: 0.0,
            pitch_vel: 0.0,
            pitch_acc: 0.0,
            fric_on: false,
        }
    }
}
impl Plan {
    pub fn none() -> Self {
        Self::default()
    }
}
