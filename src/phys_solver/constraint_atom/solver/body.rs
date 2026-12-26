//! Body and velocity-accumulator types used by the atom Jacobian pipeline.
//!
//! Faithful port of two SDK types:
//! * [`AtomSolverBody`] ← `hknpVelAccumulatorJacobianBuilding` (the simplified
//!   rigid body the constraints read while building Jacobians);
//! * [`VelocityAccumulator`] ← `hknpVelocityAccumulator` (the solver-iteration
//!   accumulator kept in registers).
//!
//! The centre of mass is carried in the body itself, shifted by the reference
//! body A's COM (the SDK's "relative space shifted by COM of A"). This module
//! stores it as a value; the world wires the actual f64 ⇄ f32 large-world shift
//! in later phases via `PreciseTransform`.

use crate::base_math::{Mat3, Vec4};
use crate::phys_solver::constraint_atom::atom::Quaternion;

/// The body type as seen by the constraint solver (`hknpAccumulatorType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AtomSolverBodyType {
    /// A rigid body that reacts to gravity.
    #[default]
    RigidBody,
    /// A fixed rigid body; ignores gravity.
    KeyframedRigidBody,
    /// A rigid body with no gravity applied (e.g. character controller).
    NoGravityRigidBody,
}

/// The simplified rigid body the atom pipeline builds Jacobians against.
///
/// Consolidates the Jacobian-building context of
/// `hknpVelAccumulatorJacobianBuilding`: type, gravity factor, velocity,
/// diagonal inverse inertia/mass (`w` component is inverse mass), centre of
/// mass, and the world→principle-axis rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomSolverBody {
    pub body_type: AtomSolverBodyType,
    /// Scaling factor applied to gravity for this body (`m_gravityFactor`).
    pub gravity_factor: f32,
    /// Inverse moment of inertia (xyz) and inverse mass (w) — diagonal, local space.
    pub inverse_inertia_mass: Vec4,
    pub linear_velocity: Vec4,
    /// Angular velocity in principle-axis space.
    pub angular_velocity: Vec4,
    /// Centre of mass in world space, or world-space minus body A's COM (shifted).
    pub com: Vec4,
    /// World → principle-axis rotation (`m_scratch0` in build mode).
    pub core_from_world: Mat3,
    /// The same rotation as `core_from_world`, in the quaternion form the
    /// stable schemas store (`m_coreQworld`). The SDK keeps both.
    pub core_q_world: Quaternion,
}

impl AtomSolverBody {
    /// Sets the centre of mass in world space (either meaning; kept for parity).
    pub fn set_center_of_mass_in_world(&mut self, com: Vec4) {
        self.com = com;
    }

    /// Sets the centre of mass expressed relative to the reference body A's COM
    /// (the SDK's shifted coordinates), `hknpVelAccumulatorJacobianBuilding::setCenterOfMassDiffComA`.
    pub fn set_center_of_mass_diff_com_a(&mut self, com_diff_com_a: Vec4) {
        self.com = com_diff_com_a;
    }

    /// The current centre of mass (world, or shifted) stored in this body.
    pub fn center_of_mass(&self) -> Vec4 {
        self.com
    }

    /// Initialises this body as a fixed/keyframed one
    /// (`hknpVelAccumulatorJacobianBuilding::setFixed`).
    pub fn set_fixed(&mut self) {
        self.body_type = AtomSolverBodyType::KeyframedRigidBody;
        self.gravity_factor = 0.0;
        self.inverse_inertia_mass = Vec4::ZERO; // infinite mass and inertia
        self.linear_velocity = Vec4::ZERO;
        self.angular_velocity = Vec4::ZERO;
        self.com = Vec4::ZERO;
        self.core_from_world = Mat3::IDENTITY;
        self.core_q_world = Quaternion::IDENTITY;
    }
}

/// Per-body state carried by the P4 internal solver: the build/solve body
/// plus the accumulated (`hknpSolverSumVelocity`) velocities the schemas read
/// during a multi-substep pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverBodyState {
    /// Global body state (absolute world COM in `com`).
    pub body: AtomSolverBody,
    /// Sum velocity stream (`hknpSolverSumVelocity` linear part).
    pub sum_linear_velocity: Vec4,
    /// Sum velocity stream (`hknpSolverSumVelocity` angular part, core space).
    pub sum_angular_velocity: Vec4,
}

impl SolverBodyState {
    /// Builds a state at rest with zero summed velocity.
    pub fn new(body: AtomSolverBody) -> Self {
        Self {
            body,
            sum_linear_velocity: Vec4::ZERO,
            sum_angular_velocity: Vec4::ZERO,
        }
    }

    /// Loads this body's velocity/mass/sum data into a solver accumulator
    /// (`hknpVelocityAccumulator::load`).
    pub fn load_accumulator(&self, acc: &mut VelocityAccumulator) {
        acc.load(
            self.body.linear_velocity,
            self.body.angular_velocity,
            self.body.inverse_inertia_mass,
            self.sum_linear_velocity,
            self.sum_angular_velocity,
        );
    }

    /// Writes the accumulator's current linear/angular velocity back into the
    /// body state (`hknpVelocityAccumulator::store`).
    pub fn store_accumulator(&mut self, acc: &VelocityAccumulator) {
        let (linear, angular) = acc.store();
        self.body.linear_velocity = linear;
        self.body.angular_velocity = angular;
    }
}

/// The solver-iteration velocity accumulator (`hknpVelocityAccumulator`).
///
/// Five vectors: the current linear/angular velocity, the diagonal inverse
/// inertia/mass (`w` = inverse mass), and the summed (accumulated) velocities
/// used for integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityAccumulator {
    pub linear_vel: Vec4,
    /// Angular velocity in principle-axis space.
    pub angular_vel: Vec4,
    /// Inverse inertia (xyz) and inverse mass (w).
    pub inverse_inertia_mass: Vec4,
    pub sum_linear_vel: Vec4,
    pub sum_angular_vel: Vec4,
}

impl VelocityAccumulator {
    /// Loads velocity and inverse-mass data (`hknpVelocityAccumulator::load`).
    ///
    /// The SDK reads these from packed `hknpSolverVelocity` / `hknpSolverSumVelocity`
    /// streams; here the already-decoded `Vec4`s are passed directly (the packed
    /// `hknpHalf` storage is not ported — see `phys_solver::solver` docs).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        &mut self,
        linear_vel: Vec4,
        angular_vel: Vec4,
        inverse_inertia_mass: Vec4,
        sum_linear_vel: Vec4,
        sum_angular_vel: Vec4,
    ) {
        self.linear_vel = linear_vel;
        self.angular_vel = angular_vel;
        self.inverse_inertia_mass = inverse_inertia_mass;
        self.sum_linear_vel = sum_linear_vel;
        self.sum_angular_vel = sum_angular_vel;
    }

    /// Returns the linear/angular velocity to store back
    /// (`hknpVelocityAccumulator::store`).
    pub fn store(&self) -> (Vec4, Vec4) {
        (self.linear_vel, self.angular_vel)
    }

    /// `hknpVelocityAccumulator::simpleLastIntegrate` — folds this sub-step's
    /// velocity into the accumulated average and scales it by `last_integr_factor`.
    ///
    /// `integrate_velocity_factor` is `hknpSolverInfo::m_integrateVelocityFactor`
    /// (per-component, usually a broadcast scalar).
    pub fn simple_last_integrate(
        &mut self,
        integrate_velocity_factor: Vec4,
        last_integr_factor: f32,
    ) {
        let lvi = self.linear_vel - self.sum_linear_vel;
        let avi = self.angular_vel - self.sum_angular_vel;

        self.sum_linear_vel += lvi * integrate_velocity_factor;
        self.sum_angular_vel += avi * integrate_velocity_factor;

        self.sum_linear_vel *= last_integr_factor;
        self.sum_angular_vel *= last_integr_factor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
        Vec4::new(x, y, z, w)
    }

    #[test]
    fn set_fixed_zeroes_velocity_and_mass() {
        let mut b = AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: v(1.0, 2.0, 3.0, 4.0),
            linear_velocity: v(1.0, 1.0, 1.0, 0.0),
            angular_velocity: v(2.0, 2.0, 2.0, 0.0),
            com: v(5.0, 6.0, 7.0, 0.0),
            core_from_world: Mat3::from_cols(
                glam::Vec3::new(0.0, 1.0, 0.0),
                glam::Vec3::new(1.0, 0.0, 0.0),
                glam::Vec3::new(0.0, 0.0, 1.0),
            ),
            core_q_world: Quaternion::IDENTITY,
        };
        b.set_fixed();
        assert_eq!(b.body_type, AtomSolverBodyType::KeyframedRigidBody);
        assert_eq!(b.gravity_factor, 0.0);
        assert_eq!(b.inverse_inertia_mass, Vec4::ZERO);
        assert_eq!(b.linear_velocity, Vec4::ZERO);
        assert_eq!(b.angular_velocity, Vec4::ZERO);
        assert_eq!(b.com, Vec4::ZERO);
        assert_eq!(b.core_from_world, Mat3::IDENTITY);
        assert_eq!(b.core_q_world, Quaternion::IDENTITY);
    }

    #[test]
    fn velocity_accumulator_load_store_roundtrip() {
        let mut acc = VelocityAccumulator {
            linear_vel: Vec4::ZERO,
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::ZERO,
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        };
        acc.load(
            v(1.0, 2.0, 3.0, 0.0),
            v(4.0, 5.0, 6.0, 0.0),
            v(0.5, 0.5, 0.5, 2.0),
            v(7.0, 8.0, 9.0, 0.0),
            v(10.0, 11.0, 12.0, 0.0),
        );
        assert_eq!(acc.store(), (v(1.0, 2.0, 3.0, 0.0), v(4.0, 5.0, 6.0, 0.0)));
        assert_eq!(acc.inverse_inertia_mass, v(0.5, 0.5, 0.5, 2.0));
        assert_eq!(acc.sum_linear_vel, v(7.0, 8.0, 9.0, 0.0));
    }

    #[test]
    fn simple_last_integrate_matches_sdk() {
        let mut acc = VelocityAccumulator {
            linear_vel: v(1.0, 2.0, 3.0, 0.0),
            angular_vel: v(4.0, 5.0, 6.0, 0.0),
            inverse_inertia_mass: Vec4::ZERO,
            sum_linear_vel: Vec4::ZERO,
            sum_angular_vel: Vec4::ZERO,
        };
        let factor = v(0.5, 0.5, 0.5, 0.0);
        acc.simple_last_integrate(factor, 2.0);

        // sum = (0 + (lin - 0) * 0.5) * 2 = lin.
        assert_eq!(acc.sum_linear_vel, v(1.0, 2.0, 3.0, 0.0));
        assert_eq!(acc.sum_angular_vel, v(4.0, 5.0, 6.0, 0.0));
    }

    #[test]
    fn simple_last_integrate_zero_factor_keeps_sum() {
        let mut acc = VelocityAccumulator {
            linear_vel: v(0.3, 0.3, 0.3, 0.0),
            angular_vel: Vec4::ZERO,
            inverse_inertia_mass: Vec4::ZERO,
            // Dyadic fractions: exact in f32, so * 1.5 has no rounding.
            sum_linear_vel: v(0.25, 0.5, 0.75, 0.0),
            sum_angular_vel: v(1.0, 1.5, 2.0, 0.0),
        };
        acc.simple_last_integrate(Vec4::ZERO, 1.5);
        // factor 0 => sum unchanged by velocity term, then scaled by 1.5.
        assert_eq!(acc.sum_linear_vel, v(0.375, 0.75, 1.125, 0.0));
        assert_eq!(acc.sum_angular_vel, v(1.5, 2.25, 3.0, 0.0));
    }
}
