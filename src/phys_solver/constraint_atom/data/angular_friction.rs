//! `hknpAngularFrictionConstraintData` — friction between the relative
//! rotation of two bodies.
//!
//! Ports `original/.../Data/AngularFriction/hknpAngularFrictionConstraintData.{h,cpp}`.
//! Atom order: SetLocalTransforms → AngFriction.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    AngFrictionAtom, Atom, SetLocalTransformsAtom, Transform,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Friction solver-result slots (value + internal, per axis).
pub const SOLVER_RESULT_FRICTION_0: usize = 0;
/// Internal slot for `FRICTION_0`.
pub const SOLVER_RESULT_FRICTION_0_INTERNAL: usize = 1;
/// Friction solver-result slot 1.
pub const SOLVER_RESULT_FRICTION_1: usize = 2;
/// Internal slot for `FRICTION_1`.
pub const SOLVER_RESULT_FRICTION_1_INTERNAL: usize = 3;
/// Friction solver-result slot 2.
pub const SOLVER_RESULT_FRICTION_2: usize = 4;
/// Internal slot for `FRICTION_2`.
pub const SOLVER_RESULT_FRICTION_2_INTERNAL: usize = 5;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 6;

/// `hknpAngularFrictionConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub ang_friction: AngFrictionAtom,
}

/// `hknpAngularFrictionConstraintData::Runtime` — 6 solver results plus the
/// target-angle bookkeeping (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// Whether the previous target angles have been initialized
    /// (`m_initialized[3]`, zeroed when created).
    pub initialized: [u8; 3],
    _pad0: [u8; 1],
    /// Target angles for the individual motors
    /// (`m_previousTargetAngles[3]`, 4-aligned).
    pub previous_target_angles: [f32; 3],
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            solver_results: [SolverResults::default(); SOLVER_RESULT_MAX],
            initialized: [0; 3],
            _pad0: [0; 1],
            previous_target_angles: [0.0; 3],
        }
    }
}

/// The angular-friction constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct AngularFrictionConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for AngularFrictionConstraintData {
    /// Mirrors the C++ constructor: identity transforms, three friction axes,
    /// zero torque. (The atom's own default leaves `num_friction_axes` = 1.)
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        Self {
            atoms: Atoms {
                transforms,
                ang_friction: AngFrictionAtom {
                    first_friction_axis: 0,
                    num_friction_axes: 3,
                    max_friction_torque: 0.0,
                    ..AngFrictionAtom::default()
                },
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl AngularFrictionConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → angFriction.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::AngFriction(self.atoms.ang_friction),
        ]
    }

    /// Sets the maximum friction torque (`setMaxFrictionTorque`).
    pub fn set_max_friction_torque(&mut self, torque_magnitude: f32) {
        self.atoms.ang_friction.max_friction_torque = torque_magnitude;
    }

    // `setInWorldSpace`/`setInBodySpace` need vector normalize/cross
    // (`base_math`), landing in P5.
}

impl ConstraintData for AngularFrictionConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::AngularFriction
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
        build_jacobian_from_atoms(&atoms, input, out);
    }

    fn make_clone(
        &self,
        _mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_value_clone(self, map)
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
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ ignores `wantRuntime`: friction always needs runtime data
        // for its last-angle bookkeeping.
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use core::mem::size_of;

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = AngularFrictionConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [AtomType::TypeSetLocalTransforms, AtomType::TypeAngFriction]
        );
    }

    #[test]
    fn default_matches_sdk_constructor() {
        let data = AngularFrictionConstraintData::default();
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.transforms.transform_b, Transform::IDENTITY);
        assert_eq!(data.atoms.ang_friction.first_friction_axis, 0);
        assert_eq!(data.atoms.ang_friction.num_friction_axes, 3);
        assert_eq!(data.atoms.ang_friction.max_friction_torque, 0.0);
    }

    #[test]
    fn runtime_matches_sdk_layout() {
        // 6 × 8 (solver results) + 3 (initialized) + 1 (pad) +
        // 12 (previous target angles).
        assert_eq!(size_of::<Runtime>(), 64);
        assert_eq!(
            core::mem::offset_of!(Runtime, initialized),
            6 * size_of::<SolverResults>()
        );
        assert_eq!(core::mem::offset_of!(Runtime, previous_target_angles), 52);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = AngularFrictionConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::AngularFriction);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + 3 × AngularFriction1D (3 × 48).
        assert_eq!(info.info.size_of_schemas, 32 + 3 * 48);
        assert_eq!(info.info.num_solver_results, 6);
        assert_eq!(info.info.num_solver_elem_temps, 6);
        // SetLocalTransforms (144) + AngFriction (32).
        assert_eq!(info.size_of_all_atoms, 176);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = AngularFrictionConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 6);
        assert_eq!(want.size_of_external_runtime, 64);

        // wantRuntime = false still reports the runtime: friction needs it.
        let mut nowant = RuntimeInfo::default();
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 6);
        assert_eq!(nowant.size_of_external_runtime, 64);
    }

    #[test]
    fn is_valid_rejects_non_orthonormal_rotations() {
        let mut data = AngularFrictionConstraintData::default();
        assert!(data.is_valid());

        data.atoms.transforms.transform_a.rotation.col1.x = 0.5;
        assert!(!data.is_valid());
    }

    #[test]
    fn max_friction_torque_roundtrip() {
        let mut data = AngularFrictionConstraintData::default();
        assert_eq!(data.atoms.ang_friction.max_friction_torque, 0.0);
        data.set_max_friction_torque(42.5);
        assert_eq!(data.atoms.ang_friction.max_friction_torque, 42.5);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = AngularFrictionConstraintData::default();
        data.set_max_friction_torque(10.0);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // Value independence through the concrete type (make_value_clone
        // clones by value): the source mutating cannot reach the clone.
        let typed = data.clone();
        data.set_max_friction_torque(20.0);
        assert_eq!(typed.atoms.ang_friction.max_friction_torque, 10.0);
        assert_eq!(a.constraint_type(), ConstraintType::AngularFriction);
    }
}
