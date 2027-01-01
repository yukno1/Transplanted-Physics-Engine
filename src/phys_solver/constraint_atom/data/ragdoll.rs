//! `hknpRagdollConstraintData` — a ragdoll joint with twist/cone/plane
//! limits, angular friction and up to three 1D motors.
//!
//! Ports `original/.../Data/Ragdoll/hknpRagdollConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → SetupStabilization → RagdollMotor →
//! AngFriction → TwistLimit → ConeLimit → ConeLimit(planes) → BallSocket.

use std::sync::Arc;

use crate::base_types::HkResult;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_clone_adjusted,
    motors_eq, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    AngFrictionAtom, Atom, BallSocketAtom, ConeLimitAtom, PtrSlot, REAL_PI, RagdollMotorAtom,
    RotationMatrix3, SetLocalTransformsAtom, SetupStabilizationAtom, Transform, TwistLimitAtom,
};
use crate::phys_solver::constraint_atom::motor::{ConstraintMotor, make_motor_clone};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::{BoundMotors, BuildInput};

/// Motor 0 solver-result slot (the twist motor).
pub const SOLVER_RESULT_MOTOR_0: usize = 0;
/// Motor 0 internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_0_INTERNAL: usize = 1;
/// Motor 1 solver-result slot (the plane motor).
pub const SOLVER_RESULT_MOTOR_1: usize = 2;
/// Motor 1 internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_1_INTERNAL: usize = 3;
/// Motor 2 solver-result slot (the cone motor).
pub const SOLVER_RESULT_MOTOR_2: usize = 4;
/// Motor 2 internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_2_INTERNAL: usize = 5;
/// Friction 0 solver-result slot.
pub const SOLVER_RESULT_FRICTION_0: usize = 6;
/// Friction 0 internal solver-result slot.
pub const SOLVER_RESULT_FRICTION_0_INTERNAL: usize = 7;
/// Friction 1 solver-result slot.
pub const SOLVER_RESULT_FRICTION_1: usize = 8;
/// Friction 1 internal solver-result slot.
pub const SOLVER_RESULT_FRICTION_1_INTERNAL: usize = 9;
/// Friction 2 solver-result slot.
pub const SOLVER_RESULT_FRICTION_2: usize = 10;
/// Friction 2 internal solver-result slot.
pub const SOLVER_RESULT_FRICTION_2_INTERNAL: usize = 11;
/// Twist-limit solver-result slot.
pub const SOLVER_RESULT_TWIST: usize = 12;
/// Cone-limit solver-result slot.
pub const SOLVER_RESULT_CONE: usize = 13;
/// Plane-limit solver-result slot.
pub const SOLVER_RESULT_PLANE: usize = 14;
/// Linear solver-result slot 0.
pub const SOLVER_RESULT_LIN_0: usize = 15;
/// Linear solver-result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 16;
/// Linear solver-result slot 2.
pub const SOLVER_RESULT_LIN_2: usize = 17;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 18;

/// `hknpRagdollConstraintData::MotorIndex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotorIndex {
    /// The twist-axis motor.
    Twist = 0,
    /// The plane-axis motor.
    Plane = 1,
    /// The cone-axis motor.
    Cone = 2,
}

/// `NUM_MOTOR_INDICES` — the sentinel past the last valid index.
pub const NUM_MOTOR_INDICES: usize = 3;

/// `hknpRagdollConstraintData::Atoms::Axis`.
pub const AXIS_TWIST: usize = 0;
/// `AXIS_PLANES`.
pub const AXIS_PLANES: usize = 1;
/// `AXIS_CROSS_PRODUCT`.
pub const AXIS_CROSS_PRODUCT: usize = 2;

/// `hknpRagdollConstraintData::Atoms` — the eight packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub setup_stabilization: SetupStabilizationAtom,
    pub ragdoll_motors: RagdollMotorAtom,
    pub ang_friction: AngFrictionAtom,
    pub twist_limit: TwistLimitAtom,
    pub cone_limit: ConeLimitAtom,
    pub planes_limit: ConeLimitAtom,
    pub ball_socket: BallSocketAtom,
}

/// `hknpRagdollConstraintData::Runtime` — 18 solver results plus the
/// per-motor previous-target-angle cache (160 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_initialized[3]` — whether each previous target angle is set.
    pub initialized: [u8; 3],
    /// `m_previousTargetAngles[3]`.
    pub previous_target_angles: [f32; 3],
}

/// The ragdoll constraint data.
#[derive(Clone, Debug)]
pub struct RagdollConstraintData {
    pub atoms: Atoms,
    /// The three motors (`m_atoms.m_ragdollMotors.m_motors`); the atom keeps
    /// only layout-only pointer slots.
    pub motors: [Option<Arc<dyn ConstraintMotor>>; NUM_MOTOR_INDICES],
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for RagdollConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
            && self
                .motors
                .iter()
                .zip(other.motors.iter())
                .all(|(a, b)| motors_eq(a, b))
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

#[allow(clippy::approx_constant)] // the C++ ctor writes the literal -0.5236f
impl Default for RagdollConstraintData {
    /// Mirrors the C++ constructor (the unpowered variant).
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        let ragdoll_motors = RagdollMotorAtom {
            is_enabled: 0,
            initialized_offset: core::mem::offset_of!(Runtime, initialized) as i16,
            previous_target_angles_offset: core::mem::offset_of!(Runtime, previous_target_angles)
                as i16,
            target_b_rca: RotationMatrix3::IDENTITY,
            motors: [PtrSlot::default(); 3],
            ..RagdollMotorAtom::default()
        };
        let mut twist_limit = TwistLimitAtom {
            twist_axis: AXIS_TWIST as u8,
            ref_axis: AXIS_PLANES as u8,
            ..TwistLimitAtom::default()
        };
        twist_limit.set_limits(-0.5236, 0.5236);
        twist_limit.stiffness.set_tau_and_damping_factors(0.8, 1.0);

        let mut cone_limit = ConeLimitAtom {
            twist_axis_in_a: AXIS_TWIST as u8,
            ref_axis_in_b: AXIS_TWIST as u8,
            ..ConeLimitAtom::default()
        };
        cone_limit.set_min_angle(-100.0); // unlimited
        cone_limit.set_max_angle(1.0);
        cone_limit.stiffness.set_tau_and_damping_factors(0.8, 1.0);

        let mut planes_limit = ConeLimitAtom {
            twist_axis_in_a: AXIS_TWIST as u8,
            ref_axis_in_b: AXIS_PLANES as u8,
            ..ConeLimitAtom::default()
        };
        planes_limit.set_min_angle(REAL_PI / 2.0 - 0.025);
        planes_limit.set_max_angle(REAL_PI / 2.0 + 0.025);
        planes_limit.stiffness.set_tau_and_damping_factors(0.8, 1.0);

        Self {
            atoms: Atoms {
                transforms,
                ragdoll_motors,
                ang_friction: AngFrictionAtom {
                    first_friction_axis: 0,
                    num_friction_axes: 3,
                    max_friction_torque: 0.0,
                    ..AngFrictionAtom::default()
                },
                twist_limit,
                cone_limit,
                planes_limit,
                ..Atoms::default()
            },
            motors: [None, None, None],
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl RagdollConstraintData {
    /// The ordered atom stream (`getAtoms()`).
    fn atom_stream(&self) -> [Atom; 8] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::SetupStabilization(self.atoms.setup_stabilization),
            Atom::RagdollMotor(self.atoms.ragdoll_motors),
            Atom::AngFriction(self.atoms.ang_friction),
            Atom::TwistLimit(self.atoms.twist_limit),
            Atom::ConeLimit(self.atoms.cone_limit),
            Atom::ConeLimit(self.atoms.planes_limit),
            Atom::BallSocket(self.atoms.ball_socket),
        ]
    }

    // `setInWorldSpace`/`setInBodySpace`/`setAsymmetricConeAngle`/`setTarget`/
    // `setTargetRelativeOrientationOfBodies` need quaternion/matrix math
    // (`base_math`), landing in P5 with the family API batch.

    /// The constraint frame A (column 0 = twist, 1 = plane, 2 = twist×plane).
    pub fn get_constraint_frame_a(&self) -> RotationMatrix3 {
        self.atoms.transforms.transform_a.rotation
    }

    /// The constraint frame B.
    pub fn get_constraint_frame_b(&self) -> RotationMatrix3 {
        self.atoms.transforms.transform_b.rotation
    }

    /// `setTwistAngularLimits(minRad, maxRad)`.
    pub fn set_twist_angular_limits(&mut self, min_rad: f32, max_rad: f32) {
        self.atoms.twist_limit.set_limits(min_rad, max_rad);
    }

    /// `setPlaneMinAngularLimit(rad)`.
    pub fn set_plane_min_angular_limit(&mut self, rad: f32) {
        self.atoms.planes_limit.set_max_angle(REAL_PI / 2.0 - rad);
    }

    /// `setPlaneMaxAngularLimit(rad)`.
    pub fn set_plane_max_angular_limit(&mut self, rad: f32) {
        self.atoms.planes_limit.set_min_angle(REAL_PI / 2.0 - rad);
    }

    /// `setConeAngularLimit(rad)`.
    pub fn set_cone_angular_limit(&mut self, rad: f32) {
        self.atoms.cone_limit.set_max_angle(rad);
    }

    /// `getTwistMinAngularLimit()`.
    pub fn get_twist_min_angular_limit(&self) -> f32 {
        self.atoms.twist_limit.get_min_limit()
    }

    /// `getTwistMaxAngularLimit()`.
    pub fn get_twist_max_angular_limit(&self) -> f32 {
        self.atoms.twist_limit.get_max_limit()
    }

    /// `getPlaneMinAngularLimit()`.
    pub fn get_plane_min_angular_limit(&self) -> f32 {
        REAL_PI / 2.0 - self.atoms.planes_limit.get_max_angle()
    }

    /// `getPlaneMaxAngularLimit()`.
    pub fn get_plane_max_angular_limit(&self) -> f32 {
        REAL_PI / 2.0 - self.atoms.planes_limit.get_min_angle()
    }

    /// `getConeAngularLimit()`.
    pub fn get_cone_angular_limit(&self) -> f32 {
        self.atoms.cone_limit.get_max_angle()
    }

    /// `setMaxFrictionTorque(tmag)`.
    pub fn set_max_friction_torque(&mut self, tmag: f32) {
        self.atoms.ang_friction.max_friction_torque = tmag;
    }

    /// `getMaxFrictionTorque()`.
    pub fn get_max_friction_torque(&self) -> f32 {
        self.atoms.ang_friction.max_friction_torque
    }

    /// `setAngularLimitsDampFactor(factor)` — applies to all three limits.
    pub fn set_angular_limits_damp_factor(&mut self, mag: f32) {
        let (tau, _) = self.atoms.twist_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .twist_limit
            .stiffness
            .set_tau_and_damping_factors(tau, mag);
        let (tau, _) = self.atoms.cone_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .cone_limit
            .stiffness
            .set_tau_and_damping_factors(tau, mag);
        let (tau, _) = self.atoms.planes_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .planes_limit
            .stiffness
            .set_tau_and_damping_factors(tau, mag);
    }

    /// `getAngularLimitsDampFactor()` — the twist limit's value (the C++
    /// warns when the three differ; the port returns the first).
    pub fn get_angular_limits_damp_factor(&self) -> f32 {
        self.atoms.twist_limit.stiffness.tau_and_damping_factors().1
    }

    /// `setAngularLimitsTauFactor(mag)` — applies to all three limits.
    pub fn set_angular_limits_tau_factor(&mut self, mag: f32) {
        let (_, damping) = self.atoms.twist_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .twist_limit
            .stiffness
            .set_tau_and_damping_factors(mag, damping);
        let (_, damping) = self.atoms.cone_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .cone_limit
            .stiffness
            .set_tau_and_damping_factors(mag, damping);
        let (_, damping) = self.atoms.planes_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .planes_limit
            .stiffness
            .set_tau_and_damping_factors(mag, damping);
    }

    /// `getAngularLimitsTauFactor()` — the twist limit's value.
    pub fn get_angular_limits_tau_factor(&self) -> f32 {
        self.atoms.twist_limit.stiffness.tau_and_damping_factors().0
    }

    /// `setMotor(index, newMotor)`.
    pub fn set_motor(&mut self, index: MotorIndex, new_motor: Option<Arc<dyn ConstraintMotor>>) {
        self.motors[index as usize] = new_motor;
    }

    /// `getMotor(index)`.
    pub fn get_motor(&self, index: MotorIndex) -> Option<&Arc<dyn ConstraintMotor>> {
        self.motors[index as usize].as_ref()
    }

    /// `setTwistMotor(motor)`.
    pub fn set_twist_motor(&mut self, motor: Option<Arc<dyn ConstraintMotor>>) {
        self.set_motor(MotorIndex::Twist, motor);
    }

    /// `getTwistMotor()`.
    pub fn get_twist_motor(&self) -> Option<&Arc<dyn ConstraintMotor>> {
        self.get_motor(MotorIndex::Twist)
    }

    /// `setPlaneMotor(motor)`.
    pub fn set_plane_motor(&mut self, motor: Option<Arc<dyn ConstraintMotor>>) {
        self.set_motor(MotorIndex::Plane, motor);
    }

    /// `getPlaneMotor()`.
    pub fn get_plane_motor(&self) -> Option<&Arc<dyn ConstraintMotor>> {
        self.get_motor(MotorIndex::Plane)
    }

    /// `setConeMotor(motor)`.
    pub fn set_cone_motor(&mut self, motor: Option<Arc<dyn ConstraintMotor>>) {
        self.set_motor(MotorIndex::Cone, motor);
    }

    /// `getConeMotor()`.
    pub fn get_cone_motor(&self) -> Option<&Arc<dyn ConstraintMotor>> {
        self.get_motor(MotorIndex::Cone)
    }

    /// `setMotorsEnabled(runtime, areEnabled)` — motors and friction are
    /// mutually exclusive; all twelve motor/friction results are reset.
    pub fn set_motors_enabled(&mut self, runtime: Option<&mut Runtime>, are_enabled: bool) {
        self.atoms.ragdoll_motors.is_enabled = are_enabled as u8;
        self.atoms.ang_friction.is_enabled = (!are_enabled) as u8;

        if let Some(runtime) = runtime {
            for index in [
                SOLVER_RESULT_FRICTION_0,
                SOLVER_RESULT_FRICTION_0_INTERNAL,
                SOLVER_RESULT_FRICTION_1,
                SOLVER_RESULT_FRICTION_1_INTERNAL,
                SOLVER_RESULT_FRICTION_2,
                SOLVER_RESULT_FRICTION_2_INTERNAL,
                SOLVER_RESULT_MOTOR_0,
                SOLVER_RESULT_MOTOR_0_INTERNAL,
                SOLVER_RESULT_MOTOR_1,
                SOLVER_RESULT_MOTOR_1_INTERNAL,
                SOLVER_RESULT_MOTOR_2,
                SOLVER_RESULT_MOTOR_2_INTERNAL,
            ] {
                runtime.solver_results[index].init();
            }
        }
    }

    /// `areMotorsEnabled()`.
    pub fn are_motors_enabled(&self) -> bool {
        self.atoms.ragdoll_motors.is_enabled != 0
    }

    /// `setAngularMotorsSLERPMode(enable)`.
    pub fn set_angular_motors_slerp_mode(&mut self, enable: bool) {
        self.atoms.ragdoll_motors.enable_slerp_mode(enable);
    }

    /// `isAngularMotorInSLERPMode()`.
    pub fn is_angular_motor_in_slerp_mode(&self) -> bool {
        self.atoms.ragdoll_motors.is_slerp_mode_enabled()
    }

    /// `setAngularSLERPMotor(slerpMotor)` — stored in slot 0.
    pub fn set_angular_slerp_motor(&mut self, slerp_motor: Option<Arc<dyn ConstraintMotor>>) {
        self.set_motor(MotorIndex::Twist, slerp_motor);
    }
}

impl ConstraintData for RagdollConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Ragdoll
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        let atoms = self.atom_stream();
        get_constraint_info_util(&atoms, self.num_non_directly_solved_atoms(), out);
    }

    fn atom_vec(&self) -> Vec<Atom> {
        self.atom_stream().to_vec()
    }

    fn num_non_directly_solved_atoms(&self) -> i32 {
        self.num_non_directly_solved_atoms.into()
    }

    fn set_num_non_directly_solved_atoms(&mut self, n: i32) {
        self.num_non_directly_solved_atoms = pack_num_non_directly_solved_atoms(n);
    }

    fn clear_num_non_directly_solved_atoms(&mut self) {
        self.num_non_directly_solved_atoms = 0;
    }

    fn build_jacobian(&self, input: &BuildInput, out: &mut SchemaStream) {
        let atoms = self.atom_stream();
        let bound = BuildInput {
            motors: BoundMotors {
                ragdoll: [
                    self.motors[0].as_deref(),
                    self.motors[1].as_deref(),
                    self.motors[2].as_deref(),
                ],
                ..BoundMotors::default()
            },
            ..*input
        };
        build_jacobian_from_atoms(&atoms, &bound, out);
    }

    fn make_clone(
        &self,
        mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_clone_adjusted(self, map, |clone, mut map| {
            clone.motors = core::array::from_fn(|i| match &self.motors[i] {
                None => None,
                Some(motor) => match mode {
                    CloneMode::DeepCopyMotors => Some(make_motor_clone(motor, map.as_deref_mut())),
                    CloneMode::ShallowCopyMotors => Some(Arc::clone(motor)),
                },
            });
        })
    }

    fn is_valid(&self) -> bool {
        self.atoms
            .transforms
            .transform_a
            .rotation
            .is_orthonormal(1e-5)
            && self
                .atoms
                .transforms
                .transform_b
                .rotation
                .is_orthonormal(1e-5)
            && self.atoms.cone_limit.get_min_angle() == -100.0
            && self.atoms.cone_limit.get_max_angle() >= 0.0
            && self.atoms.planes_limit.get_min_angle() <= self.atoms.planes_limit.get_max_angle()
    }

    fn set_inertia_stabilization_factor(&mut self, factor: f32) -> Result<(), HkResult> {
        self.atoms.ball_socket.inertia_stabilization_factor = factor.clamp(0.0, 1.0);
        Ok(())
    }

    fn get_inertia_stabilization_factor(&self) -> Option<f32> {
        Some(self.atoms.ball_socket.inertia_stabilization_factor)
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ sets this unconditionally.
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use crate::phys_solver::constraint_atom::atom::RagdollMotorMode;
    use crate::phys_solver::constraint_atom::motor::PositionConstraintMotor;
    use core::mem::{offset_of, size_of};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = RagdollConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeSetupStabilization,
                AtomType::TypeRagdollMotor,
                AtomType::TypeAngFriction,
                AtomType::TypeTwistLimit,
                AtomType::TypeConeLimit,
                AtomType::TypeConeLimit,
                AtomType::TypeBallSocket,
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 160);
        assert_eq!(offset_of!(Runtime, initialized), 144);
        assert_eq!(offset_of!(Runtime, previous_target_angles), 148);
    }

    #[test]
    #[allow(clippy::approx_constant)] // the C++ ctor writes the literal -0.5236f
    fn defaults_match_ctor() {
        let data = RagdollConstraintData::default();
        let atoms = &data.atoms;

        assert_eq!(atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(atoms.transforms.transform_b, Transform::IDENTITY);

        assert_eq!(atoms.ang_friction.first_friction_axis, 0);
        assert_eq!(atoms.ang_friction.num_friction_axes, 3);
        assert_eq!(atoms.ang_friction.max_friction_torque, 0.0);

        assert!(!data.are_motors_enabled());
        assert_eq!(atoms.ragdoll_motors.initialized_offset as usize, 144);
        assert_eq!(
            atoms.ragdoll_motors.previous_target_angles_offset as usize,
            148
        );
        assert_eq!(atoms.ragdoll_motors.target_b_rca, RotationMatrix3::IDENTITY);
        assert!(data.get_motor(MotorIndex::Twist).is_none());

        assert_eq!(atoms.twist_limit.twist_axis, 0);
        assert_eq!(atoms.twist_limit.ref_axis, 1);
        assert_eq!(atoms.twist_limit.get_min_limit(), -0.5236);
        assert_eq!(atoms.twist_limit.get_max_limit(), 0.5236);
        assert_eq!(
            atoms.twist_limit.stiffness.tau_and_damping_factors(),
            (0.8, 1.0)
        );

        assert_eq!(atoms.cone_limit.twist_axis_in_a, 0);
        assert_eq!(atoms.cone_limit.ref_axis_in_b, 0);
        assert_eq!(atoms.cone_limit.get_min_angle(), -100.0);
        assert_eq!(atoms.cone_limit.get_max_angle(), 1.0);
        assert_eq!(
            atoms.cone_limit.stiffness.tau_and_damping_factors(),
            (0.8, 1.0)
        );

        assert_eq!(atoms.planes_limit.twist_axis_in_a, 0);
        assert_eq!(atoms.planes_limit.ref_axis_in_b, 1);
        assert!(approx(
            atoms.planes_limit.get_min_angle(),
            REAL_PI / 2.0 - 0.025
        ));
        assert!(approx(
            atoms.planes_limit.get_max_angle(),
            REAL_PI / 2.0 + 0.025
        ));
    }

    #[test]
    fn cone_coefficients_match_the_estimate_math() {
        // A disabled minimum gets the sentinel coefficients.
        let data = RagdollConstraintData::default();
        assert_eq!(
            data.atoms.cone_limit.inv_cos_min_angle,
            ConeLimitAtom::INV_COS_ANGLE_THRESHOLD + 1.0
        );
        assert_eq!(
            data.atoms.cone_limit.tan_min_angle,
            -crate::phys_solver::constraint_atom::atom::REAL_HIGH
        );

        // max = 1 rad (< pi/2, so no margin nudge): invCos = 1/cos(1).
        assert!(approx(
            data.atoms.cone_limit.inv_cos_max_angle,
            1.0 / 1.0_f32.cos()
        ));
        assert!(approx(
            data.atoms.cone_limit.tan_max_angle,
            1.0_f32.sin() / 1.0_f32.cos()
        ));

        // The plane limits sit within the 0.03 margin of pi/2, so the
        // coefficients are evaluated at pi/2 - 0.03.
        let nudged = REAL_PI / 2.0 - 0.03;
        assert!(approx(
            data.atoms.planes_limit.inv_cos_min_angle,
            1.0 / nudged.cos()
        ));
    }

    #[test]
    #[allow(clippy::approx_constant)] // the C++ ctor writes the literal -0.5236f
    fn twist_set_limits_normalises_the_range() {
        let mut data = RagdollConstraintData::default();
        assert!(approx(data.get_twist_min_angular_limit(), -0.5236));
        assert!(approx(data.get_twist_max_angular_limit(), 0.5236));

        // Swapped bounds are ordered.
        data.set_twist_angular_limits(0.5, -0.5);
        assert!(approx(data.get_twist_min_angular_limit(), -0.5));
        assert!(approx(data.get_twist_max_angular_limit(), 0.5));

        // A minimum above pi shifts both bounds back by whole turns (the C++
        // subtracts `2pi * k` from the original bounds).
        data.set_twist_angular_limits(4.0, 5.0);
        assert!(approx(
            data.get_twist_min_angular_limit(),
            4.0 - 2.0 * REAL_PI
        ));
        assert!(approx(
            data.get_twist_max_angular_limit(),
            5.0 - 2.0 * REAL_PI
        ));

        // A maximum below -pi shifts both bounds forward by whole turns.
        data.set_twist_angular_limits(-8.0, -7.0);
        assert!(approx(
            data.get_twist_min_angular_limit(),
            -8.0 + 2.0 * REAL_PI
        ));
        assert!(approx(
            data.get_twist_max_angular_limit(),
            -7.0 + 2.0 * REAL_PI
        ));

        // More than one turn is removed in a single call.
        data.set_twist_angular_limits(100.0, 101.0);
        assert!(approx(
            data.get_twist_min_angular_limit(),
            100.0 - 32.0 * REAL_PI
        ));
        assert!(approx(
            data.get_twist_max_angular_limit(),
            101.0 - 32.0 * REAL_PI
        ));

        // A range already inside [-pi, pi] is left untouched: whenever neither
        // branch fires, `min <= pi` and `max >= -pi` hold, so with
        // `min <= max` the interval necessarily intersects [-pi, pi].
        data.set_twist_angular_limits(3.0, 4.0);
        assert!(approx(data.get_twist_min_angular_limit(), 3.0));
        assert!(approx(data.get_twist_max_angular_limit(), 4.0));

        // `setLimits` reports whether the stored values changed.
        assert!(!data.atoms.twist_limit.set_limits(3.0, 4.0));
        assert!(data.atoms.twist_limit.set_limits(3.0, 4.5));
    }

    #[test]
    fn limit_setters_and_getters_roundtrip() {
        let mut data = RagdollConstraintData::default();

        data.set_cone_angular_limit(0.75);
        assert!(approx(data.get_cone_angular_limit(), 0.75));

        data.set_plane_min_angular_limit(0.1);
        data.set_plane_max_angular_limit(0.2);
        assert!(approx(data.get_plane_min_angular_limit(), 0.1));
        assert!(approx(data.get_plane_max_angular_limit(), 0.2));

        data.set_max_friction_torque(4.0);
        assert_eq!(data.get_max_friction_torque(), 4.0);

        data.set_angular_limits_damp_factor(0.3);
        assert_eq!(data.get_angular_limits_damp_factor(), 0.3);
        assert_eq!(data.get_angular_limits_tau_factor(), 0.8);
        assert_eq!(
            data.atoms.cone_limit.stiffness.tau_and_damping_factors(),
            (0.8, 0.3)
        );
        assert_eq!(
            data.atoms.planes_limit.stiffness.tau_and_damping_factors(),
            (0.8, 0.3)
        );

        data.set_angular_limits_tau_factor(0.6);
        assert_eq!(data.get_angular_limits_tau_factor(), 0.6);
        assert_eq!(data.get_angular_limits_damp_factor(), 0.3);
    }

    #[test]
    fn constraint_frames_are_the_transform_rotations() {
        let data = RagdollConstraintData::default();
        assert_eq!(data.get_constraint_frame_a(), RotationMatrix3::IDENTITY);
        assert_eq!(data.get_constraint_frame_b(), RotationMatrix3::IDENTITY);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = RagdollConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Ragdoll);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + 3×AngularMotor1D 192 + 3×AngularFriction1D 144 +
        // AngularLimits1D 48 + 2×ConeLimit 160 + ball-socket 144.
        assert_eq!(info.info.size_of_schemas, 32 + 192 + 144 + 48 + 160 + 144);
        assert_eq!(info.info.num_solver_results, 18);
        assert_eq!(info.info.num_solver_elem_temps, 18);
        // SetLocalTransforms 144 + SetupStabilization 32 + RagdollMotor 112 +
        // AngFriction 32 + TwistLimit 48 + 2×ConeLimit 128 + BallSocket 32.
        assert_eq!(info.size_of_all_atoms, 144 + 32 + 112 + 32 + 48 + 128 + 32);
        // Ball-socket −16 only.
        assert_eq!(info.extra_schema_size, -16);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = RagdollConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 18);
        assert_eq!(want.size_of_external_runtime, 160);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 18);
        assert_eq!(no_want.size_of_external_runtime, 160);
    }

    #[test]
    fn is_valid_checks_cone_and_planes() {
        let mut data = RagdollConstraintData::default();
        assert!(data.is_valid());

        data.atoms.cone_limit.set_min_angle(-99.0);
        assert!(!data.is_valid());
        data.atoms.cone_limit.set_min_angle(-100.0);

        data.atoms.cone_limit.set_max_angle(-1.0);
        assert!(!data.is_valid());
        data.atoms.cone_limit.set_max_angle(1.0);

        data.atoms.planes_limit.set_min_angle(1.0);
        data.atoms.planes_limit.set_max_angle(0.5);
        assert!(!data.is_valid());

        data.atoms.planes_limit.set_min_angle(0.5);
        data.atoms.planes_limit.set_max_angle(1.0);
        data.atoms.transforms.transform_b.rotation.col0.x = 2.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn motors_set_get_and_slerp_mode() {
        let mut data = RagdollConstraintData::default();
        let twist: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let plane: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let cone: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());

        data.set_twist_motor(Some(Arc::clone(&twist)));
        data.set_plane_motor(Some(Arc::clone(&plane)));
        data.set_cone_motor(Some(Arc::clone(&cone)));

        assert!(Arc::ptr_eq(data.get_twist_motor().unwrap(), &twist));
        assert!(Arc::ptr_eq(
            data.get_motor(MotorIndex::Plane).unwrap(),
            &plane
        ));
        assert!(Arc::ptr_eq(data.get_cone_motor().unwrap(), &cone));

        // The SLERP motor is slot 0.
        data.set_angular_slerp_motor(Some(Arc::clone(&cone)));
        assert!(Arc::ptr_eq(data.get_twist_motor().unwrap(), &cone));

        assert!(!data.is_angular_motor_in_slerp_mode());
        data.set_angular_motors_slerp_mode(true);
        assert!(data.is_angular_motor_in_slerp_mode());
        assert_eq!(
            data.atoms.ragdoll_motors.ragdoll_motor_mode,
            RagdollMotorMode::Slerp3d
        );
    }

    #[test]
    fn enabling_motors_disables_friction_and_resets_results() {
        let mut data = RagdollConstraintData::default();
        assert_eq!(data.atoms.ang_friction.is_enabled, 1);

        let mut runtime = Runtime::default();
        for index in [
            SOLVER_RESULT_MOTOR_0,
            SOLVER_RESULT_FRICTION_0,
            SOLVER_RESULT_FRICTION_2_INTERNAL,
        ] {
            runtime.solver_results[index].impulse_applied = 3.0;
        }

        data.set_motors_enabled(Some(&mut runtime), true);
        assert!(data.are_motors_enabled());
        assert_eq!(data.atoms.ang_friction.is_enabled, 0);
        for result in &runtime.solver_results[..12] {
            assert_eq!(result.impulse_applied, 0.0);
        }
        // Non-motor/friction results are untouched by the reset.
        runtime.solver_results[SOLVER_RESULT_TWIST].impulse_applied = 9.0;
        data.set_motors_enabled(Some(&mut runtime), false);
        assert_eq!(
            runtime.solver_results[SOLVER_RESULT_TWIST].impulse_applied,
            9.0
        );
        for result in &runtime.solver_results[..12] {
            assert_eq!(result.impulse_applied, 0.0);
        }
        assert!(!data.are_motors_enabled());
        assert_eq!(data.atoms.ang_friction.is_enabled, 1);
    }

    #[test]
    fn motor_clone_deep_vs_shallow() {
        let twist: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let mut data = RagdollConstraintData::default();
        data.set_motor(MotorIndex::Twist, Some(Arc::clone(&twist)));

        let mut map = ClonedObjectMap::default();
        let _shallow = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(map.motor_clone(&twist).is_none());

        let copy = data.clone();
        assert!(Arc::ptr_eq(copy.motors[0].as_ref().unwrap(), &twist));

        let mut map = ClonedObjectMap::default();
        let deep = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let registered = map.motor_clone(&twist).expect("deep clone registers");
        assert!(!Arc::ptr_eq(&registered, &twist));

        let again = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&deep, &again));

        // `NUM_MOTOR_INDICES` is the sentinel past the last slot.
        assert_eq!(NUM_MOTOR_INDICES, 3);
    }
}
