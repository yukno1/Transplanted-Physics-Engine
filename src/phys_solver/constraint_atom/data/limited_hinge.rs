//! `hknpLimitedHingeConstraintData` — a hinge with angle limits, friction and
//! a motor.
//!
//! Ports `original/.../Data/LimitedHinge/hknpLimitedHingeConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → SetupStabilization → AngMotor → AngFriction
//! → AngLimit → 2dAng → BallSocket.

use std::sync::Arc;

use crate::base_types::HkResult;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_clone_adjusted,
    motors_eq, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    AngFrictionAtom, AngLimitAtom, AngMotorAtom, Atom, AtomStiffness, BallSocketAtom, PtrSlot,
    SetLocalTransformsAtom, SetupStabilizationAtom, Transform, TwoDAngularAtom,
};
use crate::phys_solver::constraint_atom::motor::{ConstraintMotor, make_motor_clone};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::{BoundMotors, BuildInput};

/// Motor solver-result slot.
pub const SOLVER_RESULT_MOTOR: usize = 0;
/// Motor internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_INTERNAL: usize = 1;
/// Friction solver-result slot (friction is disabled while the motor is on).
pub const SOLVER_RESULT_FRICTION: usize = 2;
/// Friction internal solver-result slot.
pub const SOLVER_RESULT_FRICTION_INTERNAL: usize = 3;
/// Limit solver-result slot (also used as the motor's angle reference).
pub const SOLVER_RESULT_LIMIT: usize = 4;
/// Angular solver-result slot 0.
pub const SOLVER_RESULT_ANG_0: usize = 5;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 6;
/// Linear solver-result slot 0.
pub const SOLVER_RESULT_LIN_0: usize = 7;
/// Linear solver-result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 8;
/// Linear solver-result slot 2.
pub const SOLVER_RESULT_LIN_2: usize = 9;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 10;

/// `hknpLimitedHingeConstraintData::Atoms` — the seven packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub setup_stabilization: SetupStabilizationAtom,
    pub ang_motor: AngMotorAtom,
    pub ang_friction: AngFrictionAtom,
    pub ang_limit: AngLimitAtom,
    pub two_d_ang: TwoDAngularAtom,
    pub ball_socket: BallSocketAtom,
}

/// `hknpLimitedHingeConstraintData::Runtime` — 10 solver results plus the
/// motor's previous-target-angle cache (96 bytes with the 16-byte alignment
/// of the result array).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_initialized` — whether the previous target angle has been set.
    pub initialized: u8,
    /// Padding before the `f32` (`m_initialized` is a single byte).
    pub _pad0: [u8; 3],
    /// `m_previousTargetAngle`.
    pub previous_target_angle: f32,
}

impl Runtime {
    /// `getCurrentPos()` — the negated limit-result internal value.
    pub fn get_current_pos(&self) -> f32 {
        -self.solver_results[SOLVER_RESULT_LIMIT].internal_solver_data
    }
}

/// The limited-hinge constraint data.
#[derive(Clone, Debug)]
pub struct LimitedHingeConstraintData {
    pub atoms: Atoms,
    /// The bound motor (`m_atoms.m_angMotor.m_motor`). The atom keeps only a
    /// layout-only pointer slot, so ownership lives here.
    pub motor: Option<Arc<dyn ConstraintMotor>>,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for LimitedHingeConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
            && motors_eq(&self.motor, &other.motor)
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for LimitedHingeConstraintData {
    /// Mirrors the C++ constructor, including the motor runtime offsets.
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        let ang_motor = AngMotorAtom {
            is_enabled: 0,
            motor_axis: 0,
            initialized_offset: core::mem::offset_of!(Runtime, initialized) as i16,
            previous_target_angle_offset: core::mem::offset_of!(Runtime, previous_target_angle)
                as i16,
            motor: PtrSlot::default(),
            target_angle: 0.0,
            corresponding_ang_limit_solver_result_offset: (SOLVER_RESULT_LIMIT
                * core::mem::size_of::<SolverResults>())
                as i16,
            ..AngMotorAtom::default()
        };
        let anglimit_stiffness = AtomStiffness::default();
        Self {
            atoms: Atoms {
                transforms,
                ang_motor,
                ang_friction: AngFrictionAtom {
                    first_friction_axis: 0,
                    num_friction_axes: 1,
                    max_friction_torque: 0.0,
                    ..AngFrictionAtom::default()
                },
                ang_limit: AngLimitAtom {
                    limit_axis: 0,
                    cosine_axis: 1,
                    min_angle: -core::f32::consts::PI,
                    max_angle: core::f32::consts::PI,
                    stiffness: anglimit_stiffness,
                    ..AngLimitAtom::default()
                },
                two_d_ang: TwoDAngularAtom {
                    free_rotation_axis: 0,
                    ..TwoDAngularAtom::default()
                },
                ..Atoms::default()
            },
            motor: None,
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl LimitedHingeConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → stabilization →
    /// angMotor → angFriction → angLimit → 2dAng → ballSocket.
    fn atom_stream(&self) -> [Atom; 7] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::SetupStabilization(self.atoms.setup_stabilization),
            Atom::AngMotor(self.atoms.ang_motor),
            Atom::AngFriction(self.atoms.ang_friction),
            Atom::AngLimit(self.atoms.ang_limit),
            Atom::TwoDAngular(self.atoms.two_d_ang),
            Atom::BallSocket(self.atoms.ball_socket),
        ]
    }

    // `setInWorldSpace`/`setInBodySpace` need axis orthogonalization
    // (`base_math`), landing in P5 with the family API batch.

    /// `setMaxAngularLimit(rad)`.
    pub fn set_max_angular_limit(&mut self, rad: f32) {
        self.atoms.ang_limit.max_angle = rad;
    }

    /// `setMinAngularLimit(rad)`.
    pub fn set_min_angular_limit(&mut self, rad: f32) {
        self.atoms.ang_limit.min_angle = rad;
    }

    /// `getMaxAngularLimit()`.
    pub fn get_max_angular_limit(&self) -> f32 {
        self.atoms.ang_limit.max_angle
    }

    /// `getMinAngularLimit()`.
    pub fn get_min_angular_limit(&self) -> f32 {
        self.atoms.ang_limit.min_angle
    }

    /// `setMaxFrictionTorque(tmag)`.
    pub fn set_max_friction_torque(&mut self, tmag: f32) {
        self.atoms.ang_friction.max_friction_torque = tmag;
    }

    /// `getMaxFrictionTorque()`.
    pub fn get_max_friction_torque(&self) -> f32 {
        self.atoms.ang_friction.max_friction_torque
    }

    /// `setAngularLimitsDampFactor(mag)` — keeps the tau factor.
    pub fn set_angular_limits_damp_factor(&mut self, mag: f32) {
        let (tau, _damping) = self.atoms.ang_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .ang_limit
            .stiffness
            .set_tau_and_damping_factors(tau, mag);
    }

    /// `getAngularLimitsDampFactor()`.
    pub fn get_angular_limits_damp_factor(&self) -> f32 {
        self.atoms.ang_limit.stiffness.tau_and_damping_factors().1
    }

    /// `setAngularLimitsTauFactor(mag)` — keeps the damping factor.
    pub fn set_angular_limits_tau_factor(&mut self, mag: f32) {
        let (_tau, damping) = self.atoms.ang_limit.stiffness.tau_and_damping_factors();
        self.atoms
            .ang_limit
            .stiffness
            .set_tau_and_damping_factors(mag, damping);
    }

    /// `getAngularLimitsTauFactor()`.
    pub fn get_angular_limits_tau_factor(&self) -> f32 {
        self.atoms.ang_limit.stiffness.tau_and_damping_factors().0
    }

    /// `disableLimits()` — opens the range to ±1e14.
    pub fn disable_limits(&mut self) {
        self.atoms.ang_limit.min_angle = -1e14;
        self.atoms.ang_limit.max_angle = 1e14;
    }

    /// `setMotor(motor)` — `None` disables motor computations.
    pub fn set_motor(&mut self, motor: Option<Arc<dyn ConstraintMotor>>) {
        self.motor = motor;
    }

    /// `getMotor()`.
    pub fn get_motor(&self) -> Option<&Arc<dyn ConstraintMotor>> {
        self.motor.as_ref()
    }

    /// `setMotorEnabled(runtime, isEnabled)` — the motor and the friction are
    /// mutually exclusive; the four solver results are reset.
    pub fn set_motor_enabled(&mut self, runtime: Option<&mut Runtime>, is_enabled: bool) {
        self.atoms.ang_motor.is_enabled = is_enabled as u8;
        self.atoms.ang_friction.is_enabled = (!is_enabled) as u8;

        if let Some(runtime) = runtime {
            for index in [
                SOLVER_RESULT_MOTOR,
                SOLVER_RESULT_MOTOR_INTERNAL,
                SOLVER_RESULT_FRICTION,
                SOLVER_RESULT_FRICTION_INTERNAL,
            ] {
                runtime.solver_results[index].init();
            }
        }
    }

    /// `isMotorEnabled()`.
    pub fn is_motor_enabled(&self) -> bool {
        self.atoms.ang_motor.is_enabled != 0
    }

    /// `setMotorTargetAngle(angle)`.
    pub fn set_motor_target_angle(&mut self, angle: f32) {
        self.atoms.ang_motor.target_angle = angle;
    }

    /// `getMotorTargetAngle()`.
    pub fn get_motor_target_angle(&self) -> f32 {
        self.atoms.ang_motor.target_angle
    }
}

impl ConstraintData for LimitedHingeConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::LimitedHinge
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
                ang: self.motor.as_deref(),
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
        make_clone_adjusted(self, map, |clone, map| {
            clone.motor = match &self.motor {
                None => None,
                Some(motor) => match mode {
                    CloneMode::DeepCopyMotors => Some(make_motor_clone(motor, map)),
                    CloneMode::ShallowCopyMotors => Some(Arc::clone(motor)),
                },
            };
        })
    }

    fn is_valid(&self) -> bool {
        // The C++ uses a 1e-4 epsilon here (not the 1e-5 default): the limit
        // solver result doubles as the motor's angle reference, so a motor
        // requires enabled limits.
        let eps = 1e-4;
        self.atoms
            .transforms
            .transform_a
            .rotation
            .is_orthonormal(eps)
            && self
                .atoms
                .transforms
                .transform_b
                .rotation
                .is_orthonormal(eps)
            && (!self.is_motor_enabled() || self.atoms.ang_limit.is_enabled != 0)
    }

    fn set_inertia_stabilization_factor(&mut self, factor: f32) -> Result<(), HkResult> {
        self.atoms.ball_socket.inertia_stabilization_factor = factor.clamp(0.0, 1.0);
        Ok(())
    }

    fn get_inertia_stabilization_factor(&self) -> Option<f32> {
        Some(self.atoms.ball_socket.inertia_stabilization_factor)
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ sets this unconditionally: the runtime holds the previous
        // target angle the motor needs even when `wantRuntime` is false.
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use crate::phys_solver::constraint_atom::motor::PositionConstraintMotor;
    use core::mem::{offset_of, size_of};

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = LimitedHingeConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeSetupStabilization,
                AtomType::TypeAngMotor,
                AtomType::TypeAngFriction,
                AtomType::TypeAngLimit,
                AtomType::Type2dAng,
                AtomType::TypeBallSocket,
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 96);
        assert_eq!(offset_of!(Runtime, initialized), 80);
        assert_eq!(offset_of!(Runtime, previous_target_angle), 84);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = LimitedHingeConstraintData::default();
        let atoms = &data.atoms;

        assert_eq!(atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(atoms.transforms.transform_b, Transform::IDENTITY);
        assert_eq!(atoms.two_d_ang.free_rotation_axis, 0);

        assert_eq!(atoms.ang_limit.limit_axis, 0);
        assert_eq!(atoms.ang_limit.cosine_axis, 1);
        assert_eq!(atoms.ang_limit.min_angle, -core::f32::consts::PI);
        assert_eq!(atoms.ang_limit.max_angle, core::f32::consts::PI);
        assert_eq!(
            atoms.ang_limit.stiffness.tau_and_damping_factors(),
            (1.0, 1.0)
        );

        assert_eq!(atoms.ang_friction.first_friction_axis, 0);
        assert_eq!(atoms.ang_friction.num_friction_axes, 1);
        assert_eq!(atoms.ang_friction.max_friction_torque, 0.0);

        assert!(!data.is_motor_enabled());
        assert_eq!(atoms.ang_motor.target_angle, 0.0);
        assert_eq!(atoms.ang_motor.motor_axis, 0);
        assert!(data.get_motor().is_none());

        // Motor runtime offsets.
        assert_eq!(
            atoms.ang_motor.initialized_offset as usize,
            offset_of!(Runtime, initialized)
        );
        assert_eq!(
            atoms.ang_motor.previous_target_angle_offset as usize,
            offset_of!(Runtime, previous_target_angle)
        );
        assert_eq!(
            atoms.ang_motor.corresponding_ang_limit_solver_result_offset as usize,
            SOLVER_RESULT_LIMIT * size_of::<SolverResults>()
        );
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = LimitedHingeConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::LimitedHinge);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + AngularMotor1D 64 + AngularFriction1D 48 +
        // AngularLimits1D 48 + 2×AngularUserTau1D 96 + ball-socket
        // max(3×Bilateral1D, StableBallSocket) 144.
        assert_eq!(info.info.size_of_schemas, 32 + 64 + 48 + 48 + 96 + 144);
        assert_eq!(info.info.num_solver_results, 10);
        assert_eq!(info.info.num_solver_elem_temps, 10);
        // SetLocalTransforms 144 + SetupStabilization 32 + AngMotor 48 +
        // AngFriction 32 + AngLimit 48 + 2dAng 32 + BallSocket 32.
        assert_eq!(info.size_of_all_atoms, 144 + 32 + 48 + 32 + 48 + 32 + 32);
        // 2dAng +32, ball-socket −16.
        assert_eq!(info.extra_schema_size, 32 - 16);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = LimitedHingeConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 10);
        assert_eq!(want.size_of_external_runtime, 96);

        // The C++ ignores `wantRuntime` for this family.
        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 10);
        assert_eq!(no_want.size_of_external_runtime, 96);
    }

    #[test]
    fn is_valid_requires_limits_when_motor_enabled() {
        let mut data = LimitedHingeConstraintData::default();
        assert!(data.is_valid());

        data.set_motor_enabled(None, true);
        assert!(data.is_valid(), "limits are enabled by default");

        data.atoms.ang_limit.is_enabled = 0;
        assert!(
            !data.is_valid(),
            "motor needs the limit result as reference"
        );

        data.atoms.ang_limit.is_enabled = 1;
        data.atoms.transforms.transform_a.rotation.col0.x = 2.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn limits_friction_and_stiffness_roundtrip() {
        let mut data = LimitedHingeConstraintData::default();
        data.set_min_angular_limit(-0.5);
        data.set_max_angular_limit(0.5);
        assert_eq!(data.get_min_angular_limit(), -0.5);
        assert_eq!(data.get_max_angular_limit(), 0.5);

        data.set_max_friction_torque(3.0);
        assert_eq!(data.get_max_friction_torque(), 3.0);

        data.set_angular_limits_damp_factor(0.25);
        assert_eq!(data.get_angular_limits_damp_factor(), 0.25);
        assert_eq!(data.get_angular_limits_tau_factor(), 1.0);

        data.set_angular_limits_tau_factor(0.75);
        assert_eq!(data.get_angular_limits_tau_factor(), 0.75);
        assert_eq!(data.get_angular_limits_damp_factor(), 0.25);

        data.disable_limits();
        assert_eq!(data.get_min_angular_limit(), -1e14);
        assert_eq!(data.get_max_angular_limit(), 1e14);
    }

    #[test]
    fn motor_target_and_enable_toggle_friction() {
        let mut data = LimitedHingeConstraintData::default();
        data.set_motor_target_angle(0.3);
        assert_eq!(data.get_motor_target_angle(), 0.3);

        let mut runtime = Runtime::default();
        runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied = 5.0;
        runtime.solver_results[SOLVER_RESULT_FRICTION].impulse_applied = 7.0;

        data.set_motor_enabled(Some(&mut runtime), true);
        assert!(data.is_motor_enabled());
        assert_eq!(data.atoms.ang_friction.is_enabled, 0);
        assert_eq!(
            runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied,
            0.0
        );
        assert_eq!(
            runtime.solver_results[SOLVER_RESULT_FRICTION].impulse_applied,
            0.0
        );

        data.set_motor_enabled(None, false);
        assert!(!data.is_motor_enabled());
        assert_eq!(data.atoms.ang_friction.is_enabled, 1);
    }

    #[test]
    fn inertia_stabilization_factor_roundtrip() {
        let mut data = LimitedHingeConstraintData::default();
        data.set_inertia_stabilization_factor(-1.0).unwrap();
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.0));
        data.set_inertia_stabilization_factor(0.25).unwrap();
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.25));
    }

    #[test]
    fn get_current_pos_negates_limit_result() {
        let mut runtime = Runtime::default();
        runtime.solver_results[SOLVER_RESULT_LIMIT].internal_solver_data = 0.4;
        assert_eq!(runtime.get_current_pos(), -0.4);
    }

    #[test]
    fn motor_clone_deep_vs_shallow() {
        let motor: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let mut data = LimitedHingeConstraintData::default();
        data.set_motor(Some(Arc::clone(&motor)));

        // Shallow: the clone shares the motor, nothing is registered in the map.
        let mut map = ClonedObjectMap::default();
        let shallow = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(map.motor_clone(&motor).is_none());

        // The derived value clone (used by `make_clone`) shares the Arc.
        let copy = data.clone();
        assert!(Arc::ptr_eq(copy.motor.as_ref().unwrap(), &motor));

        // Deep: a fresh motor is registered and differs from the source.
        let mut map = ClonedObjectMap::default();
        let deep = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let registered = map.motor_clone(&motor).expect("deep clone registers");
        assert!(!Arc::ptr_eq(&registered, &motor));

        // Dedup: a second call returns the identical data clone.
        let again = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&deep, &again));

        // The value payloads are independent of the source.
        let mut info = ConstraintInfo::default();
        shallow.get_constraint_info(&mut info);
        assert_eq!(info.info.num_solver_results, 10);
    }
}
