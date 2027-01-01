//! `hknpPrismaticConstraintData` — free to slide along one axis, with limits,
//! friction and a motor.
//!
//! Ports `original/.../Data/Prismatic/hknpPrismaticConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → LinMotor → LinFriction → Ang → Lin →
//! Lin → LinLimit.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_clone_adjusted,
    motors_eq, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    AngAtom, Atom, LinAtom, LinFrictionAtom, LinLimitAtom, LinMotorAtom, PtrSlot, REAL_MAX,
    SetLocalTransformsAtom, Transform,
};
use crate::phys_solver::constraint_atom::motor::{ConstraintMotor, make_motor_clone};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::{BoundMotors, BuildInput};

/// Motor solver-result slot.
pub const SOLVER_RESULT_MOTOR: usize = 0;
/// Motor internal solver-result slot.
pub const SOLVER_RESULT_MOTOR_INTERNAL: usize = 1;
/// Friction solver-result slot.
pub const SOLVER_RESULT_FRICTION: usize = 2;
/// Friction internal solver-result slot.
pub const SOLVER_RESULT_FRICTION_INTERNAL: usize = 3;
/// Angular solver-result slot 0.
pub const SOLVER_RESULT_ANG_0: usize = 4;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 5;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 10;

/// `hknpPrismaticConstraintData::Atoms` — the seven packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub lin_motor: LinMotorAtom,
    pub lin_friction: LinFrictionAtom,
    pub ang: AngAtom,
    pub lin0: LinAtom,
    pub lin1: LinAtom,
    pub lin_limit: LinLimitAtom,
}

/// `hknpPrismaticConstraintData::Runtime` — 10 solver results plus the
/// motor's previous-target-position cache (88 bytes, align 4).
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

/// The prismatic constraint data.
#[derive(Clone, Debug)]
pub struct PrismaticConstraintData {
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

impl PartialEq for PrismaticConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
            && motors_eq(&self.motor, &other.motor)
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for PrismaticConstraintData {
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
                lin_friction: LinFrictionAtom {
                    friction_axis: 0,
                    max_friction_force: 0.0,
                    ..LinFrictionAtom::default()
                },
                ang,
                lin0: LinAtom {
                    axis_index: 1,
                    ..LinAtom::default()
                },
                lin1: LinAtom {
                    axis_index: 2,
                    ..LinAtom::default()
                },
                lin_limit: LinLimitAtom {
                    axis_index: 0,
                    min: -REAL_MAX,
                    max: REAL_MAX,
                    ..LinLimitAtom::default()
                },
            },
            motor: None,
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl PrismaticConstraintData {
    /// The ordered atom stream (`getAtoms()`).
    fn atom_stream(&self) -> [Atom; 7] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::LinMotor(self.atoms.lin_motor),
            Atom::LinFriction(self.atoms.lin_friction),
            Atom::Ang(self.atoms.ang),
            Atom::Lin(self.atoms.lin0),
            Atom::Lin(self.atoms.lin1),
            Atom::LinLimit(self.atoms.lin_limit),
        ]
    }

    /// `setMaxLinearLimit(mmax)`.
    pub fn set_max_linear_limit(&mut self, mmax: f32) {
        self.atoms.lin_limit.max = mmax;
    }

    /// `setMinLinearLimit(mmin)`.
    pub fn set_min_linear_limit(&mut self, mmin: f32) {
        self.atoms.lin_limit.min = mmin;
    }

    /// `getMaxLinearLimit()`.
    pub fn get_max_linear_limit(&self) -> f32 {
        self.atoms.lin_limit.max
    }

    /// `getMinLinearLimit()`.
    pub fn get_min_linear_limit(&self) -> f32 {
        self.atoms.lin_limit.min
    }

    /// `setMaxFrictionForce(fmag)`.
    pub fn set_max_friction_force(&mut self, fmag: f32) {
        self.atoms.lin_friction.max_friction_force = fmag;
    }

    /// `getMaxFrictionForce()`.
    pub fn get_max_friction_force(&self) -> f32 {
        self.atoms.lin_friction.max_friction_force
    }

    /// `allowRotationAroundAxis(allowRotation)` — turns the prismatic into a
    /// cylindrical constraint when true.
    pub fn allow_rotation_around_axis(&mut self, allow_rotation: bool) {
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

    /// `setMotorEnabled(runtime, isEnabled)`.
    pub fn set_motor_enabled(&mut self, runtime: Option<&mut Runtime>, is_enabled: bool) {
        self.atoms.lin_motor.is_enabled = is_enabled as u8;
        self.atoms.lin_friction.is_enabled = (!is_enabled) as u8;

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
}

impl ConstraintData for PrismaticConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Prismatic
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
            && self.atoms.lin_limit.min <= self.atoms.lin_limit.max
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
    use crate::phys_solver::constraint_atom::motor::VelocityConstraintMotor;
    use core::mem::{offset_of, size_of};

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = PrismaticConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeLinMotor,
                AtomType::TypeLinFriction,
                AtomType::TypeAng,
                AtomType::TypeLin,
                AtomType::TypeLin,
                AtomType::TypeLinLimit,
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 88);
        assert_eq!(offset_of!(Runtime, initialized), 80);
        assert_eq!(offset_of!(Runtime, previous_target_position), 84);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = PrismaticConstraintData::default();
        let atoms = &data.atoms;

        assert_eq!(atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(atoms.transforms.transform_b, Transform::IDENTITY);
        assert_eq!(atoms.lin_limit.min, -REAL_MAX);
        assert_eq!(atoms.lin_limit.max, REAL_MAX);
        assert_eq!(atoms.lin_limit.axis_index, 0);
        assert_eq!(atoms.lin_friction.max_friction_force, 0.0);
        assert_eq!(atoms.lin_friction.friction_axis, 0);
        assert_eq!(atoms.ang.constrained_axes, [0, 1, 2]);
        assert_eq!(atoms.ang.num_constrained_axes, 3);
        assert_eq!(atoms.lin0.axis_index, 1);
        assert_eq!(atoms.lin1.axis_index, 2);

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
        let data = PrismaticConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Prismatic);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + LinearMotor1D 80 + Friction1D 64 + 3×AngularUserTau1D 144 +
        // 2×BilateralUserTau1D 128 + LinearLimits1D 64.
        assert_eq!(info.info.size_of_schemas, 32 + 80 + 64 + 144 + 128 + 64);
        assert_eq!(info.info.num_solver_results, 10);
        assert_eq!(info.info.num_solver_elem_temps, 10);
        // SetLocalTransforms 144 + LinMotor 48 + LinFriction 32 + Ang 32 +
        // 2×Lin 64 + LinLimit 48.
        assert_eq!(info.size_of_all_atoms, 144 + 48 + 32 + 32 + 64 + 48);
        // Ang +3×16 and each Lin +16.
        assert_eq!(info.extra_schema_size, 3 * 16 + 2 * 16);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = PrismaticConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 10);
        assert_eq!(want.size_of_external_runtime, 88);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 10);
        assert_eq!(no_want.size_of_external_runtime, 88);
    }

    #[test]
    fn is_valid_checks_limits_and_rotation() {
        let mut data = PrismaticConstraintData::default();
        assert!(data.is_valid());

        data.set_min_linear_limit(1.0);
        data.set_max_linear_limit(0.0);
        assert!(!data.is_valid());

        data.set_min_linear_limit(-1.0);
        data.set_max_linear_limit(1.0);
        data.atoms.transforms.transform_b.rotation.col1.y = 2.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn limits_and_friction_roundtrip() {
        let mut data = PrismaticConstraintData::default();
        data.set_min_linear_limit(-2.0);
        data.set_max_linear_limit(2.0);
        assert_eq!(data.get_min_linear_limit(), -2.0);
        assert_eq!(data.get_max_linear_limit(), 2.0);

        data.set_max_friction_force(6.0);
        assert_eq!(data.get_max_friction_force(), 6.0);
    }

    #[test]
    fn allow_rotation_switches_to_cylindrical() {
        let mut data = PrismaticConstraintData::default();
        data.allow_rotation_around_axis(true);
        assert_eq!(data.atoms.ang.constrained_axes, [1, 2, 0]);
        assert_eq!(data.atoms.ang.num_constrained_axes, 2);

        data.allow_rotation_around_axis(false);
        assert_eq!(data.atoms.ang.constrained_axes, [0, 1, 2]);
        assert_eq!(data.atoms.ang.num_constrained_axes, 3);
    }

    #[test]
    fn motor_target_and_enable_toggle_friction() {
        let mut data = PrismaticConstraintData::default();
        data.set_motor_target_position(0.75);
        assert_eq!(data.get_motor_target_position(), 0.75);

        let mut runtime = Runtime::default();
        runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied = 3.0;
        data.set_motor_enabled(Some(&mut runtime), true);
        assert!(data.is_motor_enabled());
        assert_eq!(data.atoms.lin_friction.is_enabled, 0);
        assert_eq!(
            runtime.solver_results[SOLVER_RESULT_MOTOR].impulse_applied,
            0.0
        );

        data.set_motor_enabled(None, false);
        assert!(!data.is_motor_enabled());
        assert_eq!(data.atoms.lin_friction.is_enabled, 1);
    }

    #[test]
    fn motor_clone_deep_vs_shallow() {
        let motor: Arc<dyn ConstraintMotor> = Arc::new(VelocityConstraintMotor::default());
        let mut data = PrismaticConstraintData::default();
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
