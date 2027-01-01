//! `hknpLinearClearanceConstraintData` (`CONSTRAINT_TYPE_LINEAR_SLACK`) — a
//! linear constraint with slack limits on all three axes.
//!
//! Ports `original/.../Data/Clearance/hknpLinearClearanceConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → LinMotor → LinFriction ×3 → Ang →
//! LinLimit ×3.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_clone_adjusted,
    motors_eq, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    AngAtom, Atom, LinFrictionAtom, LinLimitAtom, LinMotorAtom, PtrSlot, SetLocalTransformsAtom,
    Transform,
};
use crate::phys_solver::constraint_atom::motor::{ConstraintMotor, make_motor_clone};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::{BoundMotors, BuildInput};

/// Motor solver-result slot.
pub const SOLVER_RESULT_MOTOR: usize = 0;
/// Motor internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_INTERNAL: usize = 1;
/// Friction solver-result slot 0.
pub const SOLVER_RESULT_FRICTION_0: usize = 2;
/// Friction internal solver-result slot 0.
pub const SOLVER_RESULT_FRICTION_0_INTERNAL: usize = 3;
/// Friction solver-result slot 1.
pub const SOLVER_RESULT_FRICTION_1: usize = 4;
/// Friction internal solver-result slot 1.
pub const SOLVER_RESULT_FRICTION_1_INTERNAL: usize = 5;
/// Friction solver-result slot 2.
pub const SOLVER_RESULT_FRICTION_2: usize = 6;
/// Friction internal solver-result slot 2.
pub const SOLVER_RESULT_FRICTION_3_INTERNAL: usize = 7;
/// Angular solver-result slot 0.
pub const SOLVER_RESULT_ANG_0: usize = 8;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 9;
/// Angular solver-result slot 2.
pub const SOLVER_RESULT_ANG_2: usize = 10;
/// Linear-limit solver-result slot 0.
pub const SOLVER_RESULT_LIMIT_0: usize = 11;
/// Linear-limit solver-result slot 1.
pub const SOLVER_RESULT_LIMIT_1: usize = 12;
/// Linear-limit solver-result slot 2.
pub const SOLVER_RESULT_LIMIT_2: usize = 13;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 14;

/// `hknpLinearClearanceConstraintData::Atoms` — the nine packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub lin_motor: LinMotorAtom,
    pub friction0: LinFrictionAtom,
    pub friction1: LinFrictionAtom,
    pub friction2: LinFrictionAtom,
    pub ang: AngAtom,
    pub lin_limit0: LinLimitAtom,
    pub lin_limit1: LinLimitAtom,
    pub lin_limit2: LinLimitAtom,
}

/// `hknpLinearClearanceConstraintData::Runtime` — 14 solver results plus the
/// motor's previous-target-position cache (120 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_initialized` — whether the previous target position has been set.
    pub initialized: u8,
    /// Padding before the `f32`.
    pub _pad0: [u8; 3],
    /// `m_previousTargetPosition`.
    pub previous_target_position: f32,
}

/// The linear-slack (clearance) constraint data.
#[derive(Clone, Debug)]
pub struct LinearClearanceConstraintData {
    pub atoms: Atoms,
    /// The bound motor (`m_atoms.m_motor.m_motor`); the atom keeps only a
    /// layout-only pointer slot.
    pub motor: Option<Arc<dyn ConstraintMotor>>,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for LinearClearanceConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
            && motors_eq(&self.motor, &other.motor)
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for LinearClearanceConstraintData {
    /// Mirrors the C++ constructor, including the motor runtime offsets.
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        let lin_motor = LinMotorAtom {
            is_enabled: 0,
            motor_axis: 0,
            initialized_offset: core::mem::offset_of!(Runtime, initialized) as i16,
            previous_target_position_offset: core::mem::offset_of!(
                Runtime,
                previous_target_position
            ) as i16,
            motor: PtrSlot::default(),
            target_position: 0.0,
            ..LinMotorAtom::default()
        };
        let ang = AngAtom {
            constrained_axes: [0, 1, 2],
            num_constrained_axes: 3,
            ..AngAtom::default()
        };
        Self {
            atoms: Atoms {
                transforms,
                lin_motor,
                friction0: LinFrictionAtom {
                    friction_axis: 0,
                    max_friction_force: 0.0,
                    ..LinFrictionAtom::default()
                },
                friction1: LinFrictionAtom {
                    friction_axis: 1,
                    max_friction_force: 0.0,
                    ..LinFrictionAtom::default()
                },
                friction2: LinFrictionAtom {
                    friction_axis: 2,
                    max_friction_force: 0.0,
                    ..LinFrictionAtom::default()
                },
                ang,
                lin_limit0: LinLimitAtom {
                    min: 0.0,
                    max: 0.0,
                    axis_index: 0,
                    ..LinLimitAtom::default()
                },
                lin_limit1: LinLimitAtom {
                    min: 0.0,
                    max: 0.0,
                    axis_index: 1,
                    ..LinLimitAtom::default()
                },
                lin_limit2: LinLimitAtom {
                    min: 0.0,
                    max: 0.0,
                    axis_index: 2,
                    ..LinLimitAtom::default()
                },
            },
            motor: None,
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl LinearClearanceConstraintData {
    /// The ordered atom stream (`getAtoms()`).
    fn atom_stream(&self) -> [Atom; 9] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::LinMotor(self.atoms.lin_motor),
            Atom::LinFriction(self.atoms.friction0),
            Atom::LinFriction(self.atoms.friction1),
            Atom::LinFriction(self.atoms.friction2),
            Atom::Ang(self.atoms.ang),
            Atom::LinLimit(self.atoms.lin_limit0),
            Atom::LinLimit(self.atoms.lin_limit1),
            Atom::LinLimit(self.atoms.lin_limit2),
        ]
    }

    /// `setLimits(min0, max0, min1, max1, min2, max2)`.
    pub fn set_limits(&mut self, min0: f32, max0: f32, min1: f32, max1: f32, min2: f32, max2: f32) {
        self.atoms.lin_limit0.min = min0;
        self.atoms.lin_limit0.max = max0;
        self.atoms.lin_limit1.min = min1;
        self.atoms.lin_limit1.max = max1;
        self.atoms.lin_limit2.min = min2;
        self.atoms.lin_limit2.max = max2;
    }

    /// `setMaxFrictionForce(mag)` — applies to all three sliders.
    pub fn set_max_friction_force(&mut self, mag: f32) {
        self.atoms.friction0.max_friction_force = mag;
        self.atoms.friction1.max_friction_force = mag;
        self.atoms.friction2.max_friction_force = mag;
    }

    /// `getMaxFrictionForce()`.
    pub fn get_max_friction_force(&self) -> f32 {
        self.atoms.friction0.max_friction_force
    }

    /// `allowRotationAroundPrismaticAxis(allowRotation)`.
    pub fn allow_rotation_around_prismatic_axis(&mut self, allow_rotation: bool) {
        if allow_rotation {
            self.atoms.ang.constrained_axes = [1, 2, 0];
            self.atoms.ang.num_constrained_axes = 2;
        } else {
            self.atoms.ang.constrained_axes = [0, 1, 2];
            self.atoms.ang.num_constrained_axes = 3;
        }
    }

    /// `setMotor(motor)` — `None` disables motor computations.
    pub fn set_motor(&mut self, motor: Option<Arc<dyn ConstraintMotor>>) {
        self.motor = motor;
    }

    /// `getMotor()`.
    pub fn get_motor(&self) -> Option<&Arc<dyn ConstraintMotor>> {
        self.motor.as_ref()
    }

    /// `setMotorEnabled(runtime, isEnabled)` — toggles the first friction
    /// slider only (as the C++ does).
    pub fn set_motor_enabled(&mut self, runtime: Option<&mut Runtime>, is_enabled: bool) {
        self.atoms.lin_motor.is_enabled = is_enabled as u8;
        self.atoms.friction0.is_enabled = (!is_enabled) as u8;

        if let Some(runtime) = runtime {
            for index in [
                SOLVER_RESULT_MOTOR,
                SOLVER_RESULT_MOTOR_INTERNAL,
                SOLVER_RESULT_FRICTION_0,
                SOLVER_RESULT_FRICTION_0_INTERNAL,
            ] {
                runtime.solver_results[index].init();
            }
        }
    }

    /// `isMotorEnabled()`.
    pub fn is_motor_enabled(&self) -> bool {
        self.atoms.lin_motor.is_enabled != 0
    }

    /// `setMotorTargetPosition(position)`.
    pub fn set_motor_target_position(&mut self, position: f32) {
        self.atoms.lin_motor.target_position = position;
    }

    /// `getMotorTargetPosition()`.
    pub fn get_motor_target_position(&self) -> f32 {
        self.atoms.lin_motor.target_position
    }

    // `setInWorldSpace`/`setInBodySpace` (and their `Type` selector) need axis
    // orthogonalization (`base_math`), landing in P5 with the family API batch.
}

impl ConstraintData for LinearClearanceConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::LinearSlack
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
        let mut lin = [None; 3];
        let axis = self.atoms.lin_motor.motor_axis as usize;
        if axis < lin.len() {
            lin[axis] = self.motor.as_deref();
        }
        let bound = BuildInput {
            motors: BoundMotors {
                lin,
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
            && self.atoms.lin_limit0.min <= self.atoms.lin_limit0.max
            && self.atoms.lin_limit1.min <= self.atoms.lin_limit1.max
            && self.atoms.lin_limit2.min <= self.atoms.lin_limit2.max
            && self.atoms.ang.num_constrained_axes <= 3
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ always requests a runtime for this family.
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
        let data = LinearClearanceConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeLinMotor,
                AtomType::TypeLinFriction,
                AtomType::TypeLinFriction,
                AtomType::TypeLinFriction,
                AtomType::TypeAng,
                AtomType::TypeLinLimit,
                AtomType::TypeLinLimit,
                AtomType::TypeLinLimit,
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 120);
        assert_eq!(offset_of!(Runtime, initialized), 112);
        assert_eq!(offset_of!(Runtime, previous_target_position), 116);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = LinearClearanceConstraintData::default();
        let atoms = &data.atoms;

        assert_eq!(atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(atoms.transforms.transform_b, Transform::IDENTITY);

        for (index, limit) in [
            (0, &atoms.lin_limit0),
            (1, &atoms.lin_limit1),
            (2, &atoms.lin_limit2),
        ] {
            assert_eq!(limit.min, 0.0);
            assert_eq!(limit.max, 0.0);
            assert_eq!(limit.axis_index, index);
        }
        for (index, friction) in [
            (0, &atoms.friction0),
            (1, &atoms.friction1),
            (2, &atoms.friction2),
        ] {
            assert_eq!(friction.max_friction_force, 0.0);
            assert_eq!(friction.friction_axis, index);
        }

        assert_eq!(atoms.ang.constrained_axes, [0, 1, 2]);
        assert_eq!(atoms.ang.num_constrained_axes, 3);

        assert!(!data.is_motor_enabled());
        assert_eq!(atoms.lin_motor.motor_axis, 0);
        assert_eq!(atoms.lin_motor.target_position, 0.0);
        assert!(data.get_motor().is_none());
        assert_eq!(
            atoms.lin_motor.initialized_offset as usize,
            offset_of!(Runtime, initialized)
        );
        assert_eq!(
            atoms.lin_motor.previous_target_position_offset as usize,
            offset_of!(Runtime, previous_target_position)
        );
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = LinearClearanceConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::LinearSlack);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + LinearMotor1D 80 + 3×Friction1D 192 +
        // 3×AngularUserTau1D 144 + 3×LinearLimits1D 192.
        assert_eq!(info.info.size_of_schemas, 32 + 80 + 192 + 144 + 192);
        assert_eq!(info.info.num_solver_results, 14);
        assert_eq!(info.info.num_solver_elem_temps, 14);
        // SetLocalTransforms 144 + LinMotor 48 + 3×LinFriction 96 + Ang 32 +
        // 3×LinLimit 144.
        assert_eq!(info.size_of_all_atoms, 144 + 48 + 96 + 32 + 144);
        // Ang +3×16.
        assert_eq!(info.extra_schema_size, 48);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = LinearClearanceConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 14);
        assert_eq!(want.size_of_external_runtime, 120);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 14);
        assert_eq!(no_want.size_of_external_runtime, 120);
    }

    #[test]
    fn is_valid_checks_limits_and_axes() {
        let mut data = LinearClearanceConstraintData::default();
        assert!(data.is_valid());

        data.set_limits(0.0, 0.0, 1.0, 0.0, 0.0, 0.0);
        assert!(!data.is_valid());

        data.set_limits(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert!(data.is_valid());

        data.atoms.ang.num_constrained_axes = 4;
        assert!(!data.is_valid());
    }

    #[test]
    fn set_limits_and_friction_apply_to_all_sliders() {
        let mut data = LinearClearanceConstraintData::default();
        data.set_limits(-1.0, 1.0, -2.0, 2.0, -3.0, 3.0);
        assert_eq!(
            (data.atoms.lin_limit0.min, data.atoms.lin_limit0.max),
            (-1.0, 1.0)
        );
        assert_eq!(
            (data.atoms.lin_limit1.min, data.atoms.lin_limit1.max),
            (-2.0, 2.0)
        );
        assert_eq!(
            (data.atoms.lin_limit2.min, data.atoms.lin_limit2.max),
            (-3.0, 3.0)
        );

        data.set_max_friction_force(4.0);
        assert_eq!(data.get_max_friction_force(), 4.0);
        assert_eq!(data.atoms.friction1.max_friction_force, 4.0);
        assert_eq!(data.atoms.friction2.max_friction_force, 4.0);
    }

    #[test]
    fn allow_rotation_switches_to_two_axes() {
        let mut data = LinearClearanceConstraintData::default();
        data.allow_rotation_around_prismatic_axis(true);
        assert_eq!(data.atoms.ang.constrained_axes, [1, 2, 0]);
        assert_eq!(data.atoms.ang.num_constrained_axes, 2);

        data.allow_rotation_around_prismatic_axis(false);
        assert_eq!(data.atoms.ang.constrained_axes, [0, 1, 2]);
        assert_eq!(data.atoms.ang.num_constrained_axes, 3);
    }

    #[test]
    fn motor_target_and_enable_toggle_first_friction() {
        let mut data = LinearClearanceConstraintData::default();
        data.set_motor_target_position(1.5);
        assert_eq!(data.get_motor_target_position(), 1.5);

        let mut runtime = Runtime::default();
        runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied = 9.0;
        data.set_motor_enabled(Some(&mut runtime), true);
        assert!(data.is_motor_enabled());
        assert_eq!(data.atoms.friction0.is_enabled, 0);
        assert_eq!(data.atoms.friction1.is_enabled, 1, "only friction0 toggles");
        assert_eq!(
            runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied,
            0.0
        );

        data.set_motor_enabled(None, false);
        assert!(!data.is_motor_enabled());
        assert_eq!(data.atoms.friction0.is_enabled, 1);
    }

    #[test]
    fn motor_clone_deep_vs_shallow() {
        let motor: Arc<dyn ConstraintMotor> = Arc::new(PositionConstraintMotor::default());
        let mut data = LinearClearanceConstraintData::default();
        data.set_motor(Some(Arc::clone(&motor)));

        let mut map = ClonedObjectMap::default();
        let _shallow = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(map.motor_clone(&motor).is_none());

        let copy = data.clone();
        assert!(Arc::ptr_eq(copy.motor.as_ref().unwrap(), &motor));

        let mut map = ClonedObjectMap::default();
        let deep = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let registered = map.motor_clone(&motor).expect("deep clone registers");
        assert!(!Arc::ptr_eq(&registered, &motor));

        let again = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&deep, &again));
    }
}
