//! Signed logical monotonic time. Real transports map a monotonic clock into it;
//! tests and recordings can represent pauses and clock regressions explicitly.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Nanos(pub i64);

impl Nanos {
    pub const fn new(value: i64) -> Self {
        Self(value)
    }
    pub fn checked_add(self, rhs: i64) -> Option<Self> {
        self.0.checked_add(rhs).map(Self)
    }
    pub fn saturating_add(self, rhs: i64) -> Self {
        Self(self.0.saturating_add(rhs))
    }
}

/// A missing, future or older-than-timeout sample is never fresh. A zero or
/// negative timeout disables freshness rather than making all samples fresh.
pub fn is_fresh(now: Nanos, stamp: Option<Nanos>, timeout_ns: i64) -> bool {
    if timeout_ns <= 0 {
        return false;
    }
    let Some(stamp) = stamp else {
        return false;
    };
    match now.0.checked_sub(stamp.0) {
        Some(age) => age >= 0 && age <= timeout_ns,
        None => false,
    }
}

pub fn seconds_to_nanos(seconds: f64) -> Option<i64> {
    if !seconds.is_finite() || seconds <= 0.0 || seconds > i64::MAX as f64 / 1e9 {
        return None;
    }
    Some((seconds * 1e9).round() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn freshness_boundaries_and_invalid_clocks() {
        let now = Nanos(1_000_000_000);
        assert!(is_fresh(now, Some(now), 300_000_000));
        assert!(is_fresh(now, Some(Nanos(now.0 - 300_000_000)), 300_000_000));
        assert!(!is_fresh(
            now,
            Some(Nanos(now.0 - 300_000_001)),
            300_000_000
        ));
        assert!(!is_fresh(now, Some(Nanos(now.0 + 1)), 300_000_000));
        assert!(!is_fresh(now, None, 300_000_000));
        assert!(!is_fresh(now, Some(now), 0));
        assert!(!is_fresh(now, Some(now), -1));
        assert!(!is_fresh(Nanos(i64::MIN), Some(Nanos(i64::MAX)), i64::MAX));
        assert!(is_fresh(now, Some(now), i64::MAX));
    }
}
