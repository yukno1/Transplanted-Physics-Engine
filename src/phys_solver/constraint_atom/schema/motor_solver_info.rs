//! Per-substep motor solver info embedded in the motor schemas.
//!
//! Ports `original/.../Solver/ConstraintAtom/hknpMotorSolverInfo.h`. Only
//! [`OneDMotorSolverInfo`] is needed by the P1b schemas (the 1D/3D motor
//! schemas); `hknp3dAngularMotorSolverInfo` (the ragdoll motor's triple info +
//! broken-state bit-field) lands with the motor family in **P2**.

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

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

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
    }
}
