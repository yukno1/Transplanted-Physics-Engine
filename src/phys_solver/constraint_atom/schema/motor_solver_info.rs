//! Per-substep motor solver info embedded in the motor schemas.
//!
//! Ports `original/.../Solver/ConstraintAtom/hknpMotorSolverInfo.h`:
//! [`OneDMotorSolverInfo`] (embedded in the 1D/3D motor schemas) and
//! [`ThreeDAngularMotorSolverInfo`] (the ragdoll motor's triple info +
//! broken-state bit-field).

/// `hknp1dMotorSolverInfo` — six `hkReal`s, 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneDMotorSolverInfo {
    /// Max forward impulse per sub-step.
    pub max_impulse_per_substep: f32,
    /// Max backward impulse per sub-step (a negative value in the SDK).
    pub min_impulse_per_substep: f32,
    /// Velocity target.
    pub velocity: f32,
    /// Target-velocity factor (defaults to `tau`; `damping` for the
    /// spring-damper model).
    pub target_velocity_factor: f32,
    /// Constraint strength in `[0, 1]`.
    pub tau: f32,
    /// Motor damping in `[0, 1]`.
    pub damping: f32,
}

impl Default for OneDMotorSolverInfo {
    fn default() -> Self {
        Self {
            max_impulse_per_substep: 0.0,
            min_impulse_per_substep: 0.0,
            velocity: 0.0,
            target_velocity_factor: 1.0,
            tau: 1.0,
            damping: 1.0,
        }
    }
}

/// `hknp3dAngularMotorSolverInfo` — the broken-state byte plus three 1D motor
/// infos, 76 bytes with 4-byte alignment (the byte is padded up to the array).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeDAngularMotorSolverInfo {
    /// Two bits per angular constraint (`ANGULAR_1ST` / `_2ND` / `_3RD`).
    pub broken: u8,
    /// Motor info for each of the three angular constraints.
    pub motor_infos: [OneDMotorSolverInfo; 3],
}

impl ThreeDAngularMotorSolverInfo {
    /// `Mask::ANGULAR_1ST`.
    pub const ANGULAR_1ST: u8 = 0x03;
    /// `Mask::ANGULAR_2ND`.
    pub const ANGULAR_2ND: u8 = 0x0c;
    /// `Mask::ANGULAR_3RD`.
    pub const ANGULAR_3RD: u8 = 0x30;

    /// `MotorState::MOTOR_NOT_BROKEN`.
    pub const MOTOR_NOT_BROKEN: u8 = 0x00;
    /// `MotorState::MOTOR_BROKEN_MAX_BREACHED`.
    pub const MOTOR_BROKEN_MAX_BREACHED: u8 = 0x01;
    /// `MotorState::MOTOR_BROKEN_MIN_BREACHED`.
    pub const MOTOR_BROKEN_MIN_BREACHED: u8 = 0x03;
    /// `MotorState::MOTOR_DISABLED`.
    pub const MOTOR_DISABLED: u8 = 0x02;

    /// `getState(idx)`.
    pub fn get_state(&self, idx: usize) -> u8 {
        debug_assert!(idx <= 2, "Idx must be in [0,1,2].");
        (self.broken >> (2 * idx)) & Self::ANGULAR_1ST
    }

    /// `setState(idx, value)`.
    pub fn set_state(&mut self, idx: usize, value: u8) {
        debug_assert!(idx <= 2, "Idx must be in [0,1,2].");
        let shifted_mask = Self::ANGULAR_1ST << (2 * idx);
        let shifted_value = (value & Self::ANGULAR_1ST) << (2 * idx);
        self.broken = (self.broken & !shifted_mask) | shifted_value;
    }
}

impl Default for ThreeDAngularMotorSolverInfo {
    fn default() -> Self {
        Self {
            broken: Self::MOTOR_NOT_BROKEN,
            motor_infos: [OneDMotorSolverInfo::default(); 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn motor_solver_info_layout_matches_sdk() {
        // Six hkReals, no SIMD alignment.
        assert_eq!(
            (
                size_of::<OneDMotorSolverInfo>(),
                align_of::<OneDMotorSolverInfo>()
            ),
            (24, 4)
        );
        // 1-byte status + 3 bytes pad + 3 * 24 bytes.
        assert_eq!(
            (
                size_of::<ThreeDAngularMotorSolverInfo>(),
                align_of::<ThreeDAngularMotorSolverInfo>()
            ),
            (76, 4)
        );
        assert_eq!(offset_of!(ThreeDAngularMotorSolverInfo, broken), 0);
        assert_eq!(offset_of!(ThreeDAngularMotorSolverInfo, motor_infos), 4);
    }

    #[test]
    fn broken_state_bits_round_trip_per_index() {
        let mut info = ThreeDAngularMotorSolverInfo::default();
        info.set_state(0, ThreeDAngularMotorSolverInfo::MOTOR_BROKEN_MAX_BREACHED);
        info.set_state(1, ThreeDAngularMotorSolverInfo::MOTOR_DISABLED);
        info.set_state(2, ThreeDAngularMotorSolverInfo::MOTOR_BROKEN_MIN_BREACHED);
        assert_eq!(info.broken, 0b11_10_01);
        assert_eq!(
            info.get_state(0),
            ThreeDAngularMotorSolverInfo::MOTOR_BROKEN_MAX_BREACHED
        );
        assert_eq!(
            info.get_state(1),
            ThreeDAngularMotorSolverInfo::MOTOR_DISABLED
        );
        assert_eq!(
            info.get_state(2),
            ThreeDAngularMotorSolverInfo::MOTOR_BROKEN_MIN_BREACHED
        );

        // Only the low two bits of `value` land in the slot.
        info.set_state(1, 0xff);
        assert_eq!(
            info.get_state(1),
            ThreeDAngularMotorSolverInfo::MOTOR_BROKEN_MIN_BREACHED
        );
        info.set_state(1, ThreeDAngularMotorSolverInfo::MOTOR_NOT_BROKEN);
        assert_eq!(info.broken, 0b11_00_01);
    }
}
