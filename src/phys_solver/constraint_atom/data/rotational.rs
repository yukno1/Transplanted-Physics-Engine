//! `hknpRotationalConstraintData` — locks relative orientation (all three
//! angular axes).
//!
//! Ports `original/.../Data/Rotational/hknpRotationalConstraintData.{h,cpp}`.
//! Atom order: SetLocalRotations → Ang (3 constrained axes).

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    AngAtom, Atom, RotationMatrix3, SetLocalRotationsAtom,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Angular solver-result slots.
pub const SOLVER_RESULT_ANG_0: usize = 0;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 1;
/// Angular solver-result slot 2.
pub const SOLVER_RESULT_ANG_2: usize = 2;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 3;

/// `hknpRotationalConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub rotations: SetLocalRotationsAtom,
    pub ang: AngAtom,
}

/// `hknpRotationalConstraintData::Runtime` — 3 solver results (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            solver_results: [SolverResults::default(); SOLVER_RESULT_MAX],
        }
    }
}

/// The rotational constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct RotationalConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for RotationalConstraintData {
    /// Mirrors the C++ constructor: both local rotations start as identity and
    /// all three angular axes are constrained.
    fn default() -> Self {
        let rotations = SetLocalRotationsAtom {
            rotation_a: RotationMatrix3::IDENTITY,
            rotation_b: RotationMatrix3::IDENTITY,
            ..SetLocalRotationsAtom::default()
        };
        Self {
            atoms: Atoms {
                rotations,
                ang: AngAtom {
                    constrained_axes: [0, 1, 2],
                    num_constrained_axes: 3,
                    ..AngAtom::default()
                },
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl RotationalConstraintData {
    /// The ordered atom stream (`getAtoms()`): rotations → ang.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalRotations(self.atoms.rotations),
            Atom::Ang(self.atoms.ang),
        ]
    }

    // `setInWorldSpace(pivotA, pivotB)` needs quaternion→matrix conversion
    // (`hkRotation::set(hkQuaternion)`) which lands with `base_math` in P5.
}

impl ConstraintData for RotationalConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Rotational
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
        self.atoms.rotations.rotation_a.is_orthonormal(1e-5)
            && self.atoms.rotations.rotation_b.is_orthonormal(1e-5)
    }

    fn get_runtime_info(&self, want_runtime: bool, out: &mut RuntimeInfo) {
        if want_runtime {
            out.num_solver_results = SOLVER_RESULT_MAX as i32;
            out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
        } else {
            *out = RuntimeInfo::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::{AtomType, Vector4};
    use core::mem::size_of;

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = RotationalConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [AtomType::TypeSetLocalRotations, AtomType::TypeAng]
        );
    }

    #[test]
    fn default_matches_sdk_constructor() {
        let data = RotationalConstraintData::default();
        assert_eq!(data.atoms.rotations.rotation_a, RotationMatrix3::IDENTITY);
        assert_eq!(data.atoms.ang.constrained_axes, [0, 1, 2]);
        assert_eq!(data.atoms.ang.num_constrained_axes, 3);
    }

    #[test]
    fn runtime_is_three_solver_results() {
        assert_eq!(size_of::<Runtime>(), 3 * size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 24);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = RotationalConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Rotational);
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + 3 × AngularUserTau1D (3 × 48).
        assert_eq!(info.info.size_of_schemas, 32 + 3 * 48);
        assert_eq!(info.info.num_solver_results, 3);
        assert_eq!(info.info.num_solver_elem_temps, 3);
        // SetLocalRotations (112) + Ang (32).
        assert_eq!(info.size_of_all_atoms, 144);
        // 3 × (AngularUserTau1D 48 − Angular1D 32) = 48.
        assert_eq!(info.extra_schema_size, 48);
    }

    #[test]
    fn is_valid_rejects_non_orthonormal_rotations() {
        let mut data = RotationalConstraintData::default();
        assert!(data.is_valid());

        data.atoms.rotations.rotation_a.col0.x = 2.0;
        assert!(!data.is_valid());

        let mut data = RotationalConstraintData::default();
        data.atoms.rotations.rotation_b = RotationMatrix3 {
            col0: Vector4::ZERO,
            col1: Vector4::ZERO,
            col2: Vector4::ZERO,
        };
        assert!(!data.is_valid());
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = RotationalConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 3);
        assert_eq!(want.size_of_external_runtime, 24);

        let mut nowant = RuntimeInfo::default();
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 0);
        assert_eq!(nowant.size_of_external_runtime, 0);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let data = RotationalConstraintData::default();
        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // A different live source → a fresh clone from its own key.
        let other = RotationalConstraintData::default();
        let c = other.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&a, &c));
    }
}
