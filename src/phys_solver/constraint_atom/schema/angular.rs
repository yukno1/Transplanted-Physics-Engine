//! Angular Jacobian schemas: 1D bilateral, user-tau, limits, friction, 1D
//! motor and the 3D slerp motor.
//!
//! Ports `hknpJacobian1dAngularSchema.h`, `hknpJacobian1dAngularLimitsSchema.h`,
//! `hknpJacobian1dAngularFrictionSchema.h`, `hknpJacobian1dAngularMotorSchema.h`
//! and `hknp3dAngularMotorSchema` (declared in `hknpStableSchemas.h`).

use super::element::TwoAngJacobian;
use super::motor_solver_info::OneDMotorSolverInfo;
use super::{JacobianSchema, SchemaType};
use crate::phys_solver::constraint_atom::atom::{Quaternion, Vector4};

/// `hknpJacobian1dAngularSchema` — 32 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Angular1DSchema {
    pub jac: TwoAngJacobian,
}

impl Angular1DSchema {
    pub fn init(&mut self, jac: TwoAngJacobian) {
        self.jac = jac;
        self.set_type(SchemaType::Angular1D);
    }
}

impl JacobianSchema for Angular1DSchema {
    const TYPE: SchemaType = SchemaType::Angular1D;
}

impl Default for Angular1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoAngJacobian::ZERO,
        }
    }
}

/// `hknpJacobian1dAngularUserTauSchema` — 48 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularUserTau1DSchema {
    pub jac: TwoAngJacobian,
    pub tau: f32,
    pub damping: f32,
    pub padding: [f32; 2],
}

impl AngularUserTau1DSchema {
    pub fn init_1d_angular_user_tau(&mut self, jac: TwoAngJacobian, tau: f32, damping: f32) {
        self.jac = jac;
        self.tau = tau;
        self.damping = damping;
        self.set_type(SchemaType::AngularUserTau1D);
    }
}

impl JacobianSchema for AngularUserTau1DSchema {
    const TYPE: SchemaType = SchemaType::AngularUserTau1D;
}

impl Default for AngularUserTau1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoAngJacobian::ZERO,
            tau: 0.0,
            damping: 0.0,
            padding: [0.0; 2],
        }
    }
}

/// `hknpJacobian1dAngularLimitsSchema` — 48 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularLimits1DSchema {
    pub jac: TwoAngJacobian,
    pub min_rhs: f32,
    pub max_rhs: f32,
    pub tau: f32,
    pub damping: f32,
}

impl AngularLimits1DSchema {
    pub fn init_1d_angular_limits(
        &mut self,
        jac: TwoAngJacobian,
        min_rhs: f32,
        max_rhs: f32,
        tau: f32,
        damping: f32,
    ) {
        self.jac = jac;
        self.min_rhs = min_rhs;
        self.max_rhs = max_rhs;
        self.tau = tau;
        self.damping = damping;
        self.set_type(SchemaType::AngularLimits1D);
    }
}

impl JacobianSchema for AngularLimits1DSchema {
    const TYPE: SchemaType = SchemaType::AngularLimits1D;
}

impl Default for AngularLimits1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoAngJacobian::ZERO,
            min_rhs: 0.0,
            max_rhs: 0.0,
            tau: 0.0,
            damping: 0.0,
        }
    }
}

/// `hknpJacobian1dAngularFrictionSchema` — 48 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularFriction1DSchema {
    pub jac: TwoAngJacobian,
    pub max_impulse: f32,
    /// Debugging index back into the owning atom (SDK: `m_frictionIndex`).
    pub friction_index: u32,
    pub padding: [u32; 2],
}

impl AngularFriction1DSchema {
    pub fn init_1d_angular_friction(&mut self, jac: TwoAngJacobian, max_impulse: f32) {
        self.jac = jac;
        self.max_impulse = max_impulse;
        self.set_type(SchemaType::AngularFriction1D);
    }
}

impl JacobianSchema for AngularFriction1DSchema {
    const TYPE: SchemaType = SchemaType::AngularFriction1D;
}

impl Default for AngularFriction1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoAngJacobian::ZERO,
            max_impulse: 0.0,
            friction_index: 0,
            padding: [0; 2],
        }
    }
}

/// `hknpJacobian1dAngularMotorSchema` — 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularMotor1DSchema {
    pub jac: TwoAngJacobian,
    pub motor_solver_info: OneDMotorSolverInfo,
    /// Debugging index back into the owning atom (SDK: `m_motorIndex`).
    pub motor_index: u32,
}

impl AngularMotor1DSchema {
    pub fn init_1d_angular_motor(&mut self, jac: TwoAngJacobian) -> &mut OneDMotorSolverInfo {
        self.jac = jac;
        self.set_type(SchemaType::AngularMotor1D);
        &mut self.motor_solver_info
    }
}

impl JacobianSchema for AngularMotor1DSchema {
    const TYPE: SchemaType = SchemaType::AngularMotor1D;
}

impl Default for AngularMotor1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoAngJacobian::ZERO,
            motor_solver_info: OneDMotorSolverInfo::default(),
            motor_index: 0,
        }
    }
}

/// `hknp3dAngularMotorSchema` — 128 bytes, slerp-based 3D angular motor.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngularMotor3DSchema {
    /// `[bufferForType, erp, scalar positional error, unused]`.
    pub data: Vector4,
    pub pivot_a: Quaternion,
    pub pivot_b: Quaternion,
    pub core_from_world_a: Quaternion,
    pub core_from_world_b: Quaternion,
    pub normalized_error_vector: Vector4,
    pub motor_solver_info: OneDMotorSolverInfo,
}

impl AngularMotor3DSchema {
    pub fn init_3d_angular_motor(&mut self) {
        self.set_type(SchemaType::AngularMotor3D);
    }
}

impl JacobianSchema for AngularMotor3DSchema {
    const TYPE: SchemaType = SchemaType::AngularMotor3D;
}

impl Default for AngularMotor3DSchema {
    fn default() -> Self {
        Self {
            data: Vector4::ZERO,
            pivot_a: Quaternion::IDENTITY,
            pivot_b: Quaternion::IDENTITY,
            core_from_world_a: Quaternion::IDENTITY,
            core_from_world_b: Quaternion::IDENTITY,
            normalized_error_vector: Vector4::ZERO,
            motor_solver_info: OneDMotorSolverInfo::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn angular_layouts_match_sdk() {
        assert_eq!(
            (size_of::<Angular1DSchema>(), align_of::<Angular1DSchema>()),
            (32, 16)
        );
        assert_eq!(
            (
                size_of::<AngularUserTau1DSchema>(),
                align_of::<AngularUserTau1DSchema>()
            ),
            (48, 16)
        );
        assert_eq!(
            (
                size_of::<AngularLimits1DSchema>(),
                align_of::<AngularLimits1DSchema>()
            ),
            (48, 16)
        );
        assert_eq!(
            (
                size_of::<AngularFriction1DSchema>(),
                align_of::<AngularFriction1DSchema>()
            ),
            (48, 16)
        );
        assert_eq!(
            (
                size_of::<AngularMotor1DSchema>(),
                align_of::<AngularMotor1DSchema>()
            ),
            (64, 16)
        );
        assert_eq!(
            (
                size_of::<AngularMotor3DSchema>(),
                align_of::<AngularMotor3DSchema>()
            ),
            (128, 16)
        );
    }

    #[test]
    fn angular_inits_set_types() {
        let mut a = Angular1DSchema::default();
        a.init(TwoAngJacobian::ZERO);
        assert_eq!(a.get_type(), SchemaType::Angular1D);

        let mut u = AngularUserTau1DSchema::default();
        u.init_1d_angular_user_tau(TwoAngJacobian::ZERO, 0.8, 0.9);
        assert_eq!(u.get_type(), SchemaType::AngularUserTau1D);
        assert_eq!((u.tau, u.damping), (0.8, 0.9));

        let mut l = AngularLimits1DSchema::default();
        l.init_1d_angular_limits(TwoAngJacobian::ZERO, -0.5, 0.5, 0.8, 0.9);
        assert_eq!(l.get_type(), SchemaType::AngularLimits1D);

        let mut f = AngularFriction1DSchema::default();
        f.init_1d_angular_friction(TwoAngJacobian::ZERO, 3.0);
        assert_eq!(f.get_type(), SchemaType::AngularFriction1D);
        assert_eq!(f.max_impulse, 3.0);

        let mut m = AngularMotor1DSchema::default();
        m.init_1d_angular_motor(TwoAngJacobian::ZERO).tau = 0.25;
        assert_eq!(m.get_type(), SchemaType::AngularMotor1D);
        assert_eq!(m.motor_solver_info.tau, 0.25);

        let mut m3 = AngularMotor3DSchema::default();
        m3.init_3d_angular_motor();
        assert_eq!(m3.get_type(), SchemaType::AngularMotor3D);
    }
}
