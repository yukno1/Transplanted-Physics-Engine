//! `hknpPointToPlaneConstraintData` — constrains a body point to a plane of the
//! other body.
//!
//! Ports `original/.../Data/PointToPlane/hknpPointToPlaneConstraintData.{h,cpp}`.
//! Atom order: SetLocalTransforms → Lin.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{Atom, LinAtom, SetLocalTransformsAtom, Transform};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// A single linear constraint row.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 1;

/// `hknpPointToPlaneConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub lin: LinAtom,
}

/// `hknpPointToPlaneConstraintData::Runtime` — one solver result (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
}

/// The point-to-plane constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct PointToPlaneConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for PointToPlaneConstraintData {
    /// Mirrors the C++ constructor: both local transforms start as identity
    /// (the atom's own default leaves them zeroed).
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        Self {
            atoms: Atoms {
                transforms,
                lin: LinAtom::default(),
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl PointToPlaneConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → lin.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::Lin(self.atoms.lin),
        ]
    }
}

impl ConstraintData for PointToPlaneConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::PointToPlane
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

    // NOTE(P5): the C++ `isValid` checks both rotations are orthonormal; that
    // check lands with `base_math` when the world/body-space setters arrive.
    fn is_valid(&self) -> bool {
        true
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
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use core::mem::size_of;

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = PointToPlaneConstraintData::default();
        // C++ `hknpPointToPlaneConstraintData::Atoms` field order:
        // transforms → lin.
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [AtomType::TypeSetLocalTransforms, AtomType::TypeLin]
        );
    }

    #[test]
    fn default_transforms_are_identity() {
        let data = PointToPlaneConstraintData::default();
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.transforms.transform_b, Transform::IDENTITY);
    }

    #[test]
    fn runtime_is_one_solver_result() {
        assert_eq!(size_of::<Runtime>(), size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 8);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = PointToPlaneConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::PointToPlane);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + Lin (max(48,64)=64).
        assert_eq!(info.info.size_of_schemas, 32 + 64);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        // SetLocalTransforms (144) + Lin (32) == 176.
        assert_eq!(info.size_of_all_atoms, 176);
        // Lin reports 64 but Bilateral1D is 48; extra is the +16 delta.
        assert_eq!(info.extra_schema_size, 16);
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = PointToPlaneConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 1);
        assert_eq!(want.size_of_external_runtime, 8);
    }

    #[test]
    fn no_impulse_limit_or_stabilization() {
        let mut data = PointToPlaneConstraintData::default();
        // Defaults: unbounded impulse, unsupported stabilization.
        assert_eq!(
            data.get_maximum_linear_impulse(),
            crate::phys_solver::constraint_atom::atom::REAL_MAX
        );
        assert!(data.get_inertia_stabilization_factor().is_none());
        assert!(data.set_inertia_stabilization_factor(0.5).is_err());
    }

    #[test]
    fn clone_is_independent_value_copy() {
        let data = PointToPlaneConstraintData::default();
        let clone = data.make_clone(CloneMode::ShallowCopyMotors, None);
        assert_eq!(clone.constraint_type(), ConstraintType::PointToPlane);
    }
}
