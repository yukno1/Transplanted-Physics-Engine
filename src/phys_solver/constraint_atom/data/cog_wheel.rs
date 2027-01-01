//! `hknpCogWheelConstraintData` — couples the rotation of two cog wheels.
//!
//! Ports `original/.../Data/CogWheel/hknpCogWheelConstraintData.{h,cpp}`.
//! Atom order: SetLocalTransforms → CogWheel.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, CogWheelAtom, SetLocalTransformsAtom, Transform,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// The cog-wheel solver-result slot.
pub const SOLVER_RESULT_COG_WHEEL: usize = 0;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 1;

/// `hknpCogWheelConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub cog_wheels: CogWheelAtom,
}

/// `hknpCogWheelConstraintData::Runtime` — one solver result plus the
/// angle/revolution bookkeeping (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// Initial relative orientation (0 = uninitialized).
    pub initial_angle_offset: [f32; 2],
    /// Previously calculated relative angle.
    pub prev_angle: [f32; 2],
    /// Revolution counter for the Rhs.
    pub revolution_counter: [i32; 2],
}

/// The cog-wheel constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct CogWheelConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for CogWheelConstraintData {
    /// Mirrors the C++ constructor: identity transforms, unit radii, no
    /// screw, and the runtime-member offsets baked into the atom.
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        let (off_initial, off_prev, off_revo) = runtime_field_offsets();
        Self {
            atoms: Atoms {
                transforms,
                cog_wheels: CogWheelAtom {
                    cog_wheel_radius_a: 1.0,
                    cog_wheel_radius_b: 1.0,
                    is_screw: 0,
                    mem_offset_to_initial_angle_offset: off_initial,
                    mem_offset_to_prev_angle: off_prev,
                    mem_offset_to_revolution_counter: off_revo,
                    ..CogWheelAtom::default()
                },
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

/// `HK_OFFSET_OF(Runtime, field)` — byte offsets of the bookkeeping fields
/// inside the runtime, baked into the atom by the C++ constructor.
fn runtime_field_offsets() -> (i8, i8, i8) {
    (
        core::mem::offset_of!(Runtime, initial_angle_offset) as i8,
        core::mem::offset_of!(Runtime, prev_angle) as i8,
        core::mem::offset_of!(Runtime, revolution_counter) as i8,
    )
}

impl CogWheelConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → cogWheels.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::CogWheel(self.atoms.cog_wheels),
        ]
    }

    // `setInWorldSpace`/`setInBodySpace` need vector normalize/cross and
    // axis orthogonalization (`base_math`), landing in P5.
}

impl ConstraintData for CogWheelConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::CogWheel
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
        // !hkMath::equal(0, radius, HK_REAL_EPSILON) for both wheels, plus
        // both rotations orthonormal.
        self.atoms.cog_wheels.cog_wheel_radius_a.abs() > f32::EPSILON
            && self.atoms.cog_wheels.cog_wheel_radius_b.abs() > f32::EPSILON
            && self
                .atoms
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
        // The C++ ignores `wantRuntime`: the revolution bookkeeping always
        // needs the runtime.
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
        let data = CogWheelConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [AtomType::TypeSetLocalTransforms, AtomType::TypeCogWheel]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        // 8 (solver results) + 8 (initial angle) + 8 (prev angle) +
        // 8 (revolution counter).
        assert_eq!(size_of::<Runtime>(), 32);
        assert_eq!(runtime_field_offsets(), (8, 16, 24));
    }

    #[test]
    fn default_matches_sdk_constructor() {
        let data = CogWheelConstraintData::default();
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.cog_wheels.cog_wheel_radius_a, 1.0);
        assert_eq!(data.atoms.cog_wheels.cog_wheel_radius_b, 1.0);
        assert_eq!(data.atoms.cog_wheels.is_screw, 0);
        assert_eq!(data.atoms.cog_wheels.mem_offset_to_initial_angle_offset, 8);
        assert_eq!(data.atoms.cog_wheels.mem_offset_to_prev_angle, 16);
        assert_eq!(data.atoms.cog_wheels.mem_offset_to_revolution_counter, 24);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = CogWheelConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::CogWheel);
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + BilateralUserTau1D (64).
        assert_eq!(info.info.size_of_schemas, 32 + 64);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        // SetLocalTransforms (144) + CogWheel (48).
        assert_eq!(info.size_of_all_atoms, 192);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = CogWheelConstraintData::default();
        for want in [true, false] {
            let mut info = RuntimeInfo::default();
            data.get_runtime_info(want, &mut info);
            assert_eq!(info.num_solver_results, 1);
            assert_eq!(info.size_of_external_runtime, 32);
        }
    }

    #[test]
    fn is_valid_rejects_zero_radius_or_skewed_rotation() {
        let mut data = CogWheelConstraintData::default();
        assert!(data.is_valid());

        data.atoms.cog_wheels.cog_wheel_radius_a = 0.0;
        assert!(!data.is_valid());

        let mut data = CogWheelConstraintData::default();
        data.atoms.cog_wheels.cog_wheel_radius_b = f32::MIN_POSITIVE / 2.0;
        assert!(!data.is_valid());

        let mut data = CogWheelConstraintData::default();
        data.atoms.transforms.transform_a.rotation.col1.x = 0.5;
        assert!(!data.is_valid());
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let data = CogWheelConstraintData::default();
        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // A different live source → a fresh clone from its own key.
        let other = CogWheelConstraintData::default();
        let c = other.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&a, &c));
    }
}
