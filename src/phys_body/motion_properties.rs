//! `hknpMotionProperties` / `hknpMotionPropertiesLibrary` subset.
//!
//! Only the two speed-limit fields used by
//! [`crate::phys_body::Motion::apply_motion_properties`] are ported. Gravity
//! factor, damping, solver stabilization, deactivation and full-cast settings
//! stay world-level or unported; no raw pointer or byte layout is exposed.

use crate::phys_types::MotionPropertiesId;

/// Speed limits of one motion property template (`hknpMotionProperties`).
///
/// `f32::MAX` is treated as “no limit”, matching the SDK's `HK_REAL_HIGH`
/// sentinel written when a motion is constructed before `syncSpeedLimits`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionProperties {
    /// `m_maxLinearSpeed` (world-space linear speed).
    pub max_linear_speed: f32,
    /// `m_maxAngularSpeed` (angular speed magnitude).
    pub max_angular_speed: f32,
}

impl MotionProperties {
    /// `PRESET_STATIC`: no velocity allowed.
    pub const STATIC: Self = Self {
        max_linear_speed: 0.0,
        max_angular_speed: 0.0,
    };
    /// `PRESET_DYNAMIC` / `PRESET_DYNAMIC_NO_GRAVITY` / `PRESET_ANIMATED`.
    pub const DYNAMIC: Self = Self {
        max_linear_speed: 200.0,
        max_angular_speed: 100.0,
    };
    /// `PRESET_DEBRIS_DEPRECATED`.
    pub const DEBRIS: Self = Self {
        max_linear_speed: 100.0,
        max_angular_speed: 10.0,
    };

    /// Construct explicit limits, rejecting values the SDK would assert on.
    pub fn new(max_linear_speed: f32, max_angular_speed: f32) -> Option<Self> {
        let properties = Self {
            max_linear_speed,
            max_angular_speed,
        };
        properties.is_valid().then_some(properties)
    }

    /// Whether both limits are finite and non-negative.
    pub fn is_valid(&self) -> bool {
        self.max_linear_speed.is_finite()
            && self.max_linear_speed >= 0.0
            && self.max_angular_speed.is_finite()
            && self.max_angular_speed >= 0.0
    }
}

impl Default for MotionProperties {
    fn default() -> Self {
        Self::DYNAMIC
    }
}

/// Minimal slot library for motion property templates.
///
/// IDs are stable; entries 0..4 hold the SDK presets so a body with an
/// explicitly requested preset ID resolves without an extra registration step.
#[derive(Clone, Debug)]
pub struct MotionPropertiesLibrary {
    entries: Vec<MotionProperties>,
}

impl Default for MotionPropertiesLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionPropertiesLibrary {
    /// Number of addressable IDs (`MotionPropertiesId::INVALID` excluded).
    pub const MAX_ENTRIES: usize = MotionPropertiesId::INVALID.raw() as usize;

    /// Create a library seeded with the five SDK presets.
    pub fn new() -> Self {
        Self {
            entries: vec![
                MotionProperties::STATIC,
                MotionProperties::DYNAMIC,
                MotionProperties::DYNAMIC,
                MotionProperties::DYNAMIC,
                MotionProperties::DEBRIS,
            ],
        }
    }

    /// Resolve an ID; invalid or unknown IDs fall back to the dynamic preset.
    pub fn get(&self, id: MotionPropertiesId) -> MotionProperties {
        self.entries
            .get(id.raw() as usize)
            .copied()
            .unwrap_or_default()
    }

    /// Whether the ID resolves to an actual entry.
    pub fn contains(&self, id: MotionPropertiesId) -> bool {
        id.is_valid() && (id.raw() as usize) < self.entries.len()
    }

    /// Append a template and return its ID (`hknpMotionPropertiesLibrary::addEntry`).
    ///
    /// Returns `None` when the ID space is exhausted.
    pub fn add_entry(&mut self, properties: MotionProperties) -> Option<MotionPropertiesId> {
        if !properties.is_valid() || self.entries.len() >= Self::MAX_ENTRIES {
            return None;
        }
        let id = MotionPropertiesId::new(self.entries.len() as u16);
        self.entries.push(properties);
        Some(id)
    }

    /// Replace a template (`hknpMotionPropertiesLibrary::updateEntry`).
    ///
    /// SDK callers are warned that changes propagate on the next step; the
    /// world's step entry point re-applies limits to all live motions then.
    pub fn update_entry(&mut self, id: MotionPropertiesId, properties: MotionProperties) -> bool {
        if !properties.is_valid() || !self.contains(id) {
            return false;
        }
        self.entries[id.raw() as usize] = properties;
        true
    }

    /// Number of registered templates, including presets.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the library has no entries (never true for [`Self::new`]).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_match_sdk_speed_limits() {
        let library = MotionPropertiesLibrary::new();
        assert_eq!(
            library.get(MotionPropertiesId::PRESET_STATIC),
            MotionProperties::STATIC
        );
        assert_eq!(
            library.get(MotionPropertiesId::PRESET_DYNAMIC),
            MotionProperties::DYNAMIC
        );
        assert_eq!(
            library.get(MotionPropertiesId::PRESET_DEBRIS_DEPRECATED),
            MotionProperties::DEBRIS
        );
    }

    #[test]
    fn add_and_update_entries_are_validated() {
        let mut library = MotionPropertiesLibrary::new();
        let id = library
            .add_entry(MotionProperties::new(5.0, 4.0).unwrap())
            .unwrap();
        assert_eq!(id.raw(), 5);
        assert_eq!(library.get(id).max_linear_speed, 5.0);
        assert!(library.update_entry(id, MotionProperties::new(2.0, 1.0).unwrap()));
        assert_eq!(library.get(id).max_linear_speed, 2.0);
        let invalid = MotionProperties {
            max_linear_speed: -1.0,
            max_angular_speed: 1.0,
        };
        assert!(MotionProperties::new(-1.0, 1.0).is_none());
        assert!(!invalid.is_valid());
        assert!(!library.update_entry(id, invalid));
        assert_eq!(library.get(id).max_linear_speed, 2.0);
        assert!(!library.update_entry(MotionPropertiesId::INVALID, MotionProperties::DYNAMIC));
        assert!(!library.contains(MotionPropertiesId::INVALID));
    }
}
