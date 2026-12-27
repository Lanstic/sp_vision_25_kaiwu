use crate::armor::Color;
use nalgebra::{Matrix3, Vector3};
use serde_yaml::Value;
use std::path::Path;
use thiserror::Error;

/// The single supported muzzle-speed range shared by all runtime consumers.
pub const BULLET_SPEED_MIN: f64 = 10.0;
pub const BULLET_SPEED_MAX: f64 = 25.0;
pub fn usable_bullet_speed(speed: f64) -> Option<f64> {
    (speed.is_finite() && (BULLET_SPEED_MIN..=BULLET_SPEED_MAX).contains(&speed)).then_some(speed)
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("invalid YAML: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("invalid or missing configuration field `{0}`")]
    Field(String),
}

#[derive(Debug, Clone)]
pub struct CameraConfig {
    pub matrix: Matrix3<f64>,
    pub distortion: [f64; 5],
    pub r_gimbal_to_imu_body: Matrix3<f64>,
    pub r_camera_to_gimbal: Matrix3<f64>,
    pub t_camera_to_gimbal: Vector3<f64>,
}

#[derive(Debug, Clone)]
pub struct AimerConfig {
    pub yaw_offset: f64,
    pub pitch_offset: f64,
    pub coming_angle: f64,
    pub leaving_angle: f64,
    pub decision_speed: f64,
    pub high_speed_delay: f64,
    pub low_speed_delay: f64,
}

#[derive(Debug, Clone)]
pub struct PlannerConfig {
    pub fire_thresh: f64,
    pub auto_fire: bool,
    pub camera_muzzle_offset: f64,
    pub yaw_offset: f64,
    pub pitch_offset: f64,
    pub decision_speed: f64,
    pub high_speed_delay: f64,
    pub low_speed_delay: f64,
    pub max_yaw_acc: f64,
    pub max_yaw_vel: f64,
    pub q_yaw: [f64; 2],
    pub r_yaw: f64,
    pub max_pitch_acc: f64,
    pub max_pitch_vel: f64,
    pub q_pitch: [f64; 2],
    pub r_pitch: f64,
    pub linear_deadband: f64,
    pub linear_full_speed: f64,
    pub angular_deadband: f64,
    pub angular_full_speed: f64,
}

#[derive(Debug, Clone)]
pub struct ShooterConfig {
    pub first_tolerance: f64,
    pub second_tolerance: f64,
    pub judge_distance: f64,
    pub auto_fire: bool,
}

#[derive(Debug, Clone)]
pub struct AutoAimConfig {
    pub camera: CameraConfig,
    pub enemy_color: Color,
    pub min_detect_count: i32,
    pub max_temp_lost_count: i32,
    pub outpost_max_temp_lost_count: i32,
    pub priority_mode: i32,
    pub min_confidence: f64,
    pub frame_timeout_ns: i64,
    pub imu_timeout_ns: i64,
    pub search_delay_s: f64,
    pub aimer: AimerConfig,
    pub planner: PlannerConfig,
    pub shooter: ShooterConfig,
}

fn field(name: &str) -> ConfigError {
    ConfigError::Field(name.to_string())
}
fn finite(root: &Value, name: &str) -> Result<f64, ConfigError> {
    let v = root
        .get(name)
        .and_then(Value::as_f64)
        .ok_or_else(|| field(name))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(field(name))
    }
}
fn optional_finite(root: &Value, name: &str) -> Result<Option<f64>, ConfigError> {
    match root.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let x = v.as_f64().ok_or_else(|| field(name))?;
            if x.is_finite() {
                Ok(Some(x))
            } else {
                Err(field(name))
            }
        }
    }
}
fn sequence(root: &Value, name: &str, expected: usize) -> Result<Vec<f64>, ConfigError> {
    let values = root
        .get(name)
        .and_then(Value::as_sequence)
        .ok_or_else(|| field(name))?;
    if values.len() != expected {
        return Err(field(name));
    }
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| field(name))
        })
        .collect()
}
fn matrix3(root: &Value, name: &str) -> Result<Matrix3<f64>, ConfigError> {
    Ok(Matrix3::from_row_slice(&sequence(root, name, 9)?))
}
fn vector3(root: &Value, name: &str) -> Result<Vector3<f64>, ConfigError> {
    let v = sequence(root, name, 3)?;
    Ok(Vector3::new(v[0], v[1], v[2]))
}
fn positive_time_ns(root: &Value, name: &str, default_s: f64) -> Result<i64, ConfigError> {
    let seconds = optional_finite(root, name)?.unwrap_or(default_s);
    if seconds <= 0.0 {
        return Err(field(name));
    }
    let ns = (seconds * 1e9).round();
    if !ns.is_finite() || ns < 1.0 || ns >= i64::MAX as f64 {
        return Err(field(name));
    }
    Ok(ns as i64)
}
fn i32_field(root: &Value, name: &str) -> Result<i32, ConfigError> {
    let raw = root
        .get(name)
        .and_then(Value::as_i64)
        .ok_or_else(|| field(name))?;
    i32::try_from(raw).map_err(|_| field(name))
}
fn nonnegative(value: f64, name: &str) -> Result<f64, ConfigError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(field(name))
    }
}
fn positive(value: f64, name: &str) -> Result<f64, ConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(field(name))
    }
}

/// yaml-cpp accepts duplicate mapping keys and keeps the last value; serde_yaml rejects them.
/// Match the readable reference configs by dropping an earlier top-level entry and its block.
fn dedup_top_level(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut spans: Vec<(String, usize, usize)> = Vec::new();
    let mut current: Option<(String, usize)> = None;
    for (i, line) in lines.iter().enumerate() {
        if line.starts_with(char::is_whitespace) || line.starts_with('#') || line.is_empty() {
            continue;
        }
        if let Some(colon) = line.find(':') {
            if let Some((key, start)) = current.take() {
                spans.push((key, start, i));
            }
            current = Some((line[..colon].trim().to_string(), i));
        }
    }
    if let Some((key, start)) = current {
        spans.push((key, start, lines.len()));
    }
    let Some(first) = spans.first().map(|s| s.1) else {
        return text.to_string();
    };
    let last_for: std::collections::HashMap<&str, usize> = spans
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0.as_str(), i))
        .collect();
    let mut out: Vec<&str> = lines[..first].to_vec();
    for (i, (_, start, end)) in spans.iter().enumerate() {
        if last_for.get(spans[i].0.as_str()) == Some(&i) {
            out.extend_from_slice(&lines[*start..*end]);
        }
    }
    out.join("\n") + if text.ends_with('\n') { "\n" } else { "" }
}

impl AutoAimConfig {
    pub fn parse_yaml(text: &str) -> Result<Self, ConfigError> {
        let normalized = dedup_top_level(text);
        let root: Value = serde_yaml::from_str(&normalized)?;
        if !root.is_mapping() {
            return Err(field("<root>"));
        }
        let camera = CameraConfig {
            matrix: matrix3(&root, "camera_matrix")?,
            distortion: sequence(&root, "distort_coeffs", 5)?
                .try_into()
                .map_err(|_| field("distort_coeffs"))?,
            r_gimbal_to_imu_body: matrix3(&root, "R_gimbal2imubody")?,
            r_camera_to_gimbal: matrix3(&root, "R_camera2gimbal")?,
            t_camera_to_gimbal: vector3(&root, "t_camera2gimbal")?,
        };
        if camera.matrix.determinant().abs() < 1e-9 || camera.matrix[(2, 2)].abs() < 1e-9 {
            return Err(field("camera_matrix"));
        }
        let enemy_color = match root
            .get("enemy_color")
            .and_then(Value::as_str)
            .ok_or_else(|| field("enemy_color"))?
        {
            "red" => Color::Red,
            "blue" => Color::Blue,
            _ => return Err(field("enemy_color")),
        };
        let min_detect_count = i32_field(&root, "min_detect_count")?;
        let max_temp_lost_count = i32_field(&root, "max_temp_lost_count")?;
        let outpost_max_temp_lost_count = i32_field(&root, "outpost_max_temp_lost_count")?;
        if min_detect_count < 1 || max_temp_lost_count < 0 || outpost_max_temp_lost_count < 0 {
            return Err(field("tracker counts"));
        }
        let priority_mode = match root.get("mode") {
            None => 1,
            Some(_) => i32_field(&root, "mode")?,
        };
        if !matches!(priority_mode, 1 | 2) {
            return Err(field("mode"));
        }
        let min_confidence = finite(&root, "min_confidence")?;
        if !(0.0..=1.0).contains(&min_confidence) {
            return Err(field("min_confidence"));
        }
        let d2r = std::f64::consts::PI / 180.0;
        let decision_speed = positive(finite(&root, "decision_speed")?, "decision_speed")?;
        let high_speed_delay = nonnegative(
            finite(&root, "high_speed_delay_time")?,
            "high_speed_delay_time",
        )?;
        let low_speed_delay = nonnegative(
            finite(&root, "low_speed_delay_time")?,
            "low_speed_delay_time",
        )?;
        let aimer = AimerConfig {
            yaw_offset: finite(&root, "yaw_offset")? * d2r,
            pitch_offset: finite(&root, "pitch_offset")? * d2r,
            coming_angle: positive(finite(&root, "comming_angle")?, "comming_angle")? * d2r,
            leaving_angle: positive(finite(&root, "leaving_angle")?, "leaving_angle")? * d2r,
            decision_speed,
            high_speed_delay,
            low_speed_delay,
        };
        let camera_muzzle_offset = nonnegative(
            optional_finite(&root, "camera_muzzle_vertical_offset_m")?
                .or(optional_finite(&root, "muzzle_drop_residual_m")?)
                .unwrap_or(0.0),
            "camera_muzzle_offset",
        )?;
        let q_yaw: [f64; 2] = sequence(&root, "Q_yaw", 2)?.try_into().unwrap();
        let q_pitch: [f64; 2] = sequence(&root, "Q_pitch", 2)?.try_into().unwrap();
        if q_yaw.iter().any(|v| *v < 0.0) || q_pitch.iter().any(|v| *v < 0.0) {
            return Err(field("Q_yaw/Q_pitch"));
        }
        let r_yaw = positive(sequence(&root, "R_yaw", 1)?[0], "R_yaw")?;
        let r_pitch = positive(sequence(&root, "R_pitch", 1)?[0], "R_pitch")?;
        let auto_fire = match root.get("auto_fire") {
            None => false,
            Some(Value::Bool(v)) => *v,
            _ => return Err(field("auto_fire")),
        };
        let planner = PlannerConfig {
            fire_thresh: nonnegative(finite(&root, "fire_thresh")?, "fire_thresh")?,
            auto_fire,
            camera_muzzle_offset,
            yaw_offset: aimer.yaw_offset,
            pitch_offset: aimer.pitch_offset,
            decision_speed,
            high_speed_delay,
            low_speed_delay,
            max_yaw_acc: positive(finite(&root, "max_yaw_acc")?, "max_yaw_acc")?,
            max_yaw_vel: positive(
                optional_finite(&root, "max_yaw_vel")?.unwrap_or(999.0),
                "max_yaw_vel",
            )?,
            q_yaw,
            r_yaw,
            max_pitch_acc: positive(finite(&root, "max_pitch_acc")?, "max_pitch_acc")?,
            max_pitch_vel: positive(
                optional_finite(&root, "max_pitch_vel")?.unwrap_or(999.0),
                "max_pitch_vel",
            )?,
            q_pitch,
            r_pitch,
            linear_deadband: nonnegative(
                optional_finite(&root, "prediction_linear_deadband")?.unwrap_or(0.05),
                "prediction_linear_deadband",
            )?,
            linear_full_speed: positive(
                optional_finite(&root, "prediction_linear_full_speed")?.unwrap_or(0.25),
                "prediction_linear_full_speed",
            )?,
            angular_deadband: nonnegative(
                optional_finite(&root, "prediction_angular_deadband")?.unwrap_or(0.08),
                "prediction_angular_deadband",
            )?,
            angular_full_speed: positive(
                optional_finite(&root, "prediction_angular_full_speed")?.unwrap_or(0.30),
                "prediction_angular_full_speed",
            )?,
        };
        if planner.linear_full_speed <= planner.linear_deadband
            || planner.angular_full_speed <= planner.angular_deadband
        {
            return Err(field("prediction damping range"));
        }
        let shooter = ShooterConfig {
            first_tolerance: positive(finite(&root, "first_tolerance")?, "first_tolerance")? * d2r,
            second_tolerance: positive(finite(&root, "second_tolerance")?, "second_tolerance")?
                * d2r,
            judge_distance: nonnegative(finite(&root, "judge_distance")?, "judge_distance")?,
            auto_fire,
        };
        let search_delay_s = nonnegative(
            optional_finite(&root, "search_delay_s")?.unwrap_or(2.0),
            "search_delay_s",
        )?;
        Ok(Self {
            camera,
            enemy_color,
            min_detect_count,
            max_temp_lost_count,
            outpost_max_temp_lost_count,
            priority_mode,
            min_confidence,
            frame_timeout_ns: positive_time_ns(&root, "frame_timeout_s", 0.3)?,
            imu_timeout_ns: positive_time_ns(&root, "imu_timeout_s", 0.3)?,
            search_delay_s,
            aimer,
            planner,
            shooter,
        })
    }

    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::parse_yaml(&text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_reference_demo_configuration_without_native_libraries() {
        let text = include_str!("../../../configs/demo.yaml");
        let c = AutoAimConfig::parse_yaml(text).unwrap();
        assert_eq!(c.enemy_color, Color::Blue);
        assert!((c.camera.matrix[(0, 0)] - 1818.3669452465165).abs() < 1e-9);
        assert_eq!(c.min_detect_count, 5);
        assert!(c.planner.auto_fire);
        assert!((c.aimer.yaw_offset + std::f64::consts::PI / 180.0).abs() < 1e-12);
        assert_eq!(c.frame_timeout_ns, 300_000_000);
        assert!((c.min_confidence - 0.8).abs() < 1e-12);
    }
    #[test]
    fn invalid_configuration_is_an_error_not_nan() {
        let text = include_str!("../../../configs/demo.yaml");
        assert!(
            AutoAimConfig::parse_yaml(&text.replace("max_yaw_acc: 50", "max_yaw_acc: 0")).is_err()
        );
        assert!(AutoAimConfig::parse_yaml(&text.replace("R_yaw: [1]", "R_yaw: []")).is_err());
        assert!(AutoAimConfig::parse_yaml("enemy_color: green").is_err());
        assert!(AutoAimConfig::parse_yaml("[]").is_err());
        for (old, new) in [
            ("min_detect_count: 5", "min_detect_count: 2147483648"),
            ("min_detect_count: 5", "min_detect_count: 0"),
            ("max_temp_lost_count: 15", "max_temp_lost_count: 4294967296"),
            ("", "mode: '1'"),
            ("", "mode: 0"),
            ("", "mode: 3"),
            ("", "mode: -1"),
            ("", "frame_timeout_s: 9223372036.854776"),
            ("", "frame_timeout_s: 0.0000000001"),
            ("", "frame_timeout_s: 1000000000000"),
        ] {
            let mutated = if old.is_empty() {
                format!("{text}\n{new}\n")
            } else {
                text.replace(old, new)
            };
            assert!(
                AutoAimConfig::parse_yaml(&mutated).is_err(),
                "{old} -> {new}"
            );
        }
        let duplicate =
            text.replace("min_confidence: 0.8", "min_confidence: 0.2") + "\nmin_confidence: 0.65\n";
        assert!(
            (AutoAimConfig::parse_yaml(&duplicate)
                .unwrap()
                .min_confidence
                - 0.65)
                .abs()
                < 1e-12
        );
    }
}
