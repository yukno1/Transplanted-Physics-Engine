//! Linear Jacobian schemas: limits, friction, motor and pulley.
//!
//! Ports `hknpJacobian1dLinearLimitsSchema.h`, `hknpJacobian1dFrictionSchema.h`,
//! `hknpJacobian1dLinearMotorSchema.h` and `hknpJacobian1dPulleySchema.h`.

use super::element::{OneLinTwoAngJacobian, TwoLinTwoAngJacobian};
use super::motor_solver_info::OneDMotorSolverInfo;
use super::{JacobianSchema, SchemaType};

/// `hknpJacobian1dLinearLimitsSchema` — 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearLimits1DSchema {
    pub jac: OneLinTwoAngJacobian,
    pub min_rhs: f32,
    pub max_rhs: f32,
    pub tau: f32,
    pub damping: f32,
}

impl LinearLimits1DSchema {
    pub fn init_1d_linear_limits(
        &mut self,
        jac: OneLinTwoAngJacobian,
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
        self.set_type(SchemaType::LinearLimits1D);
    }
}

impl JacobianSchema for LinearLimits1DSchema {
    const TYPE: SchemaType = SchemaType::LinearLimits1D;
}

impl Default for LinearLimits1DSchema {
    fn default() -> Self {
        Self {
            jac: OneLinTwoAngJacobian::ZERO,
            min_rhs: 0.0,
            max_rhs: 0.0,
            tau: 0.0,
            damping: 0.0,
        }
    }
}

/// `hknpJacobian1dFrictionSchema` — 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Friction1DSchema {
    pub jac: OneLinTwoAngJacobian,
    pub max_impulse: f32,
    pub padding: [f32; 3],
}

impl Friction1DSchema {
    pub fn init_1d_friction(&mut self, jac: OneLinTwoAngJacobian, max_impulse: f32) {
        self.jac = jac;
        self.max_impulse = max_impulse;
        self.set_type(SchemaType::Friction1D);
    }
}

impl JacobianSchema for Friction1DSchema {
    const TYPE: SchemaType = SchemaType::Friction1D;
}

impl Default for Friction1DSchema {
    fn default() -> Self {
        Self {
            jac: OneLinTwoAngJacobian::ZERO,
            max_impulse: 0.0,
            padding: [0.0; 3],
        }
    }
}

/// `hknpJacobian1dLinearMotorSchema` — 80 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearMotor1DSchema {
    pub jac: OneLinTwoAngJacobian,
    pub motor_solver_info: OneDMotorSolverInfo,
    pub padding: [f32; 2],
}

impl LinearMotor1DSchema {
    /// `init1dLinearMotor` — writes the type and returns the motor info for the
    /// caller to fill in (mirrors the SDK's returned reference).
    pub fn init_1d_linear_motor(&mut self, jac: OneLinTwoAngJacobian) -> &mut OneDMotorSolverInfo {
        self.jac = jac;
        self.set_type(SchemaType::LinearMotor1D);
        &mut self.motor_solver_info
    }
}

impl JacobianSchema for LinearMotor1DSchema {
    const TYPE: SchemaType = SchemaType::LinearMotor1D;
}

impl Default for LinearMotor1DSchema {
    fn default() -> Self {
        Self {
            jac: OneLinTwoAngJacobian::ZERO,
            motor_solver_info: OneDMotorSolverInfo::default(),
            padding: [0.0; 2],
        }
    }
}

/// `hknpJacobian1dPulleySchema` — 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulley1DSchema {
    pub jac: TwoLinTwoAngJacobian,
}

impl Pulley1DSchema {
    /// `init1dPulleySchema` — stores `tau` in `userValue0` and `damping` in
    /// `userValue1`.
    pub fn init_1d_pulley(&mut self, jac: TwoLinTwoAngJacobian, tau: f32, damping: f32) {
        self.jac = jac;
        self.jac.set_user_value0(tau);
        self.jac.set_user_value1(damping);
        self.set_type(SchemaType::Pulley1D);
    }
}

impl JacobianSchema for Pulley1DSchema {
    const TYPE: SchemaType = SchemaType::Pulley1D;
}

impl Default for Pulley1DSchema {
    fn default() -> Self {
        Self {
            jac: TwoLinTwoAngJacobian::ZERO,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn linear_layouts_match_sdk() {
        assert_eq!(
            (
                size_of::<LinearLimits1DSchema>(),
                align_of::<LinearLimits1DSchema>()
            ),
            (64, 16)
        );
        assert_eq!(
            (
                size_of::<Friction1DSchema>(),
                align_of::<Friction1DSchema>()
            ),
            (64, 16)
        );
        assert_eq!(
            (
                size_of::<LinearMotor1DSchema>(),
                align_of::<LinearMotor1DSchema>()
            ),
            (80, 16)
        );
        assert_eq!(
            (size_of::<Pulley1DSchema>(), align_of::<Pulley1DSchema>()),
            (64, 16)
        );
    }

    #[test]
    fn linear_limits_init_roundtrip() {
        let mut s = LinearLimits1DSchema::default();
        s.init_1d_linear_limits(OneLinTwoAngJacobian::ZERO, -1.0, 1.0, 0.8, 0.9);
        assert_eq!(s.get_type(), SchemaType::LinearLimits1D);
        assert_eq!(
            (s.min_rhs, s.max_rhs, s.tau, s.damping),
            (-1.0, 1.0, 0.8, 0.9)
        );
    }

    #[test]
    fn friction_init_sets_type() {
        let mut s = Friction1DSchema::default();
        s.init_1d_friction(OneLinTwoAngJacobian::ZERO, 10.0);
        assert_eq!(s.get_type(), SchemaType::Friction1D);
        assert_eq!(s.max_impulse, 10.0);
    }

    #[test]
    fn motor_init_returns_motor_info() {
        let mut s = LinearMotor1DSchema::default();
        let mi = s.init_1d_linear_motor(OneLinTwoAngJacobian::ZERO);
        mi.tau = 0.5;
        assert_eq!(s.get_type(), SchemaType::LinearMotor1D);
        assert_eq!(s.motor_solver_info.tau, 0.5);
    }

    #[test]
    fn pulley_init_stores_user_values() {
        let mut s = Pulley1DSchema::default();
        s.init_1d_pulley(TwoLinTwoAngJacobian::ZERO, 0.8, 0.9);
        assert_eq!(s.get_type(), SchemaType::Pulley1D);
        assert_eq!(s.jac.linear[1].w, 0.8);
        assert_eq!(s.jac.angular[1].w, 0.9);
    }
}
