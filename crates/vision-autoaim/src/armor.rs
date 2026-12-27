use nalgebra::{Vector2, Vector3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Color {
    Red,
    Blue,
    Extinguish,
    Purple,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArmorName {
    One,
    Two,
    Three,
    Four,
    Five,
    Sentry,
    Outpost,
    Base,
    NotArmor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArmorType {
    Big,
    Small,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ArmorPriority {
    First = 1,
    Second,
    Third,
    Fourth,
    Fifth,
}

/// One oriented armor observation. Points are ordered as the reference PnP model:
/// top-left, top-right, bottom-right, bottom-left in armor-local (+Y/+Z) coordinates.
#[derive(Debug, Clone)]
pub struct Armor {
    pub color: Color,
    pub name: ArmorName,
    pub armor_type: ArmorType,
    pub priority: ArmorPriority,
    pub confidence: f64,
    pub points: [Vector2<f64>; 4],
    pub center: Vector2<f64>,
    pub center_norm: Vector2<f64>,
    pub xyz_in_gimbal: Vector3<f64>,
    pub xyz_in_world: Vector3<f64>,
    pub ypr_in_gimbal: Vector3<f64>,
    pub ypr_in_world: Vector3<f64>,
    pub ypd_in_world: Vector3<f64>,
    pub yaw_raw: f64,
    pub solved: bool,
}

impl Armor {
    pub fn from_observation(
        color: Color,
        name: ArmorName,
        armor_type: ArmorType,
        confidence: f64,
        points: [Vector2<f64>; 4],
        image_size: (f64, f64),
    ) -> Self {
        let center = points.iter().copied().sum::<Vector2<f64>>() / 4.0;
        let center_norm = Vector2::new(
            center.x / image_size.0.max(1.0),
            center.y / image_size.1.max(1.0),
        );
        Self {
            color,
            name,
            armor_type,
            priority: priority_for(name, 1),
            confidence,
            points,
            center,
            center_norm,
            xyz_in_gimbal: Vector3::zeros(),
            xyz_in_world: Vector3::zeros(),
            ypr_in_gimbal: Vector3::zeros(),
            ypr_in_world: Vector3::zeros(),
            ypd_in_world: Vector3::zeros(),
            yaw_raw: 0.0,
            solved: false,
        }
    }

    pub fn is_balance(&self) -> bool {
        self.armor_type == ArmorType::Big
            && matches!(
                self.name,
                ArmorName::Three | ArmorName::Four | ArmorName::Five
            )
    }

    pub fn near_edge(&self) -> bool {
        const M: f64 = 0.125;
        self.center_norm.x < M
            || self.center_norm.x > 1.0 - M
            || self.center_norm.y < M
            || self.center_norm.y > 1.0 - M
    }

    /// Armor count and nominal rotation radius from the tracker's model table.
    pub fn model(&self) -> (i32, f64) {
        if self.is_balance() {
            (2, 0.2)
        } else if self.name == ArmorName::Outpost {
            (3, 0.2765)
        } else if self.name == ArmorName::Base {
            (3, 0.3205)
        } else {
            (4, 0.2)
        }
    }

    /// The original class-id property table is color-major with three colors per name.
    pub fn from_class_id(
        class_id: i64,
        confidence: f64,
        points: [Vector2<f64>; 4],
        image_size: (f64, f64),
    ) -> Self {
        use ArmorName::*;
        use ArmorType::{Big, Small};
        use Color::{Blue, Purple, Red};
        // Exact order of the reference armor_properties table (38 YOLO class ids).
        // Each ordinary name has Blue/Red/Extinguish entries; base has an extra purple.
        let table = [
            (Blue, Sentry, Small),
            (Red, Sentry, Small),
            (Color::Extinguish, Sentry, Small),
            (Blue, One, Small),
            (Red, One, Small),
            (Color::Extinguish, One, Small),
            (Blue, Two, Small),
            (Red, Two, Small),
            (Color::Extinguish, Two, Small),
            (Blue, Three, Small),
            (Red, Three, Small),
            (Color::Extinguish, Three, Small),
            (Blue, Four, Small),
            (Red, Four, Small),
            (Color::Extinguish, Four, Small),
            (Blue, Five, Small),
            (Red, Five, Small),
            (Color::Extinguish, Five, Small),
            (Blue, Outpost, Small),
            (Red, Outpost, Small),
            (Color::Extinguish, Outpost, Small),
            (Blue, Base, Big),
            (Red, Base, Big),
            (Color::Extinguish, Base, Big),
            (Purple, Base, Big),
            (Blue, Base, Small),
            (Red, Base, Small),
            (Color::Extinguish, Base, Small),
            (Purple, Base, Small),
            (Blue, Three, Big),
            (Red, Three, Big),
            (Color::Extinguish, Three, Big),
            (Blue, Four, Big),
            (Red, Four, Big),
            (Color::Extinguish, Four, Big),
            (Blue, Five, Big),
            (Red, Five, Big),
            (Color::Extinguish, Five, Big),
        ];
        let (color, name, armor_type) = usize::try_from(class_id)
            .ok()
            .and_then(|id| table.get(id).copied())
            .unwrap_or((Blue, NotArmor, Small));
        Self::from_observation(color, name, armor_type, confidence, points, image_size)
    }
}

pub fn priority_for(name: ArmorName, mode: i32) -> ArmorPriority {
    use ArmorName::*;
    use ArmorPriority::*;
    if mode == 2 {
        return match name {
            Two => First,
            One | Three | Four | Five => Second,
            _ => Third,
        };
    }
    match name {
        Three | Four => First,
        One => Second,
        Five | Sentry => Third,
        Two => Fourth,
        Outpost | Base | NotArmor => Fifth,
    }
}

pub fn set_priorities(armors: &mut [Armor], mode: i32) {
    for a in armors {
        a.priority = priority_for(a.name, mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_and_priority_special_cases() {
        let mk = |n, t| {
            Armor::from_observation(
                Color::Blue,
                n,
                t,
                0.9,
                [Vector2::zeros(); 4],
                (1000.0, 1000.0),
            )
        };
        assert_eq!(mk(ArmorName::Three, ArmorType::Big).model(), (2, 0.2));
        assert_eq!(
            mk(ArmorName::Outpost, ArmorType::Small).model(),
            (3, 0.2765)
        );
        assert_eq!(mk(ArmorName::One, ArmorType::Small).model(), (4, 0.2));
        assert_eq!(priority_for(ArmorName::Three, 1), ArmorPriority::First);
        assert_eq!(priority_for(ArmorName::Two, 2), ArmorPriority::First);
    }
    #[test]
    fn class_ids_follow_reference_order_including_purple_and_big_variants() {
        use ArmorName::*;
        use ArmorType::{Big, Small};
        use Color::{Blue, Purple, Red};
        let ext = Color::Extinguish;
        let expected = [
            (Blue, Sentry, Small),
            (Red, Sentry, Small),
            (ext, Sentry, Small),
            (Blue, One, Small),
            (Red, One, Small),
            (ext, One, Small),
            (Blue, Two, Small),
            (Red, Two, Small),
            (ext, Two, Small),
            (Blue, Three, Small),
            (Red, Three, Small),
            (ext, Three, Small),
            (Blue, Four, Small),
            (Red, Four, Small),
            (ext, Four, Small),
            (Blue, Five, Small),
            (Red, Five, Small),
            (ext, Five, Small),
            (Blue, Outpost, Small),
            (Red, Outpost, Small),
            (ext, Outpost, Small),
            (Blue, Base, Big),
            (Red, Base, Big),
            (ext, Base, Big),
            (Purple, Base, Big),
            (Blue, Base, Small),
            (Red, Base, Small),
            (ext, Base, Small),
            (Purple, Base, Small),
            (Blue, Three, Big),
            (Red, Three, Big),
            (ext, Three, Big),
            (Blue, Four, Big),
            (Red, Four, Big),
            (ext, Four, Big),
            (Blue, Five, Big),
            (Red, Five, Big),
            (ext, Five, Big),
        ];
        for (id, &(c, n, t)) in expected.iter().enumerate() {
            let a = Armor::from_class_id(id as i64, 0.9, [Vector2::zeros(); 4], (1000.0, 1000.0));
            assert_eq!((a.color, a.name, a.armor_type), (c, n, t), "class {id}");
        }
        for id in [-1, 38, 255] {
            let a = Armor::from_class_id(id, 0.9, [Vector2::zeros(); 4], (1000.0, 1000.0));
            assert_eq!(a.name, NotArmor);
        }
    }
}
