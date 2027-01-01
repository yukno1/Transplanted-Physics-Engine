//! `hknpStiffSpringConstraintData` — enforces a min/max distance between two
//! pivot points.
//!
//! Ports `original/.../Data/StiffSpring/hknpStiffSpringConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTranslations → SetupStabilization → StiffSpring.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, SetLocalTranslationsAtom, SetupStabilizationAtom, StiffSpringAtom, Vector4,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Linear solver-result slot.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 1;

/// `hknpStiffSpringConstraintData::Atoms` — the three packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub pivots: SetLocalTranslationsAtom,
    pub setup_stabilization: SetupStabilizationAtom,
    pub spring: StiffSpringAtom,
}

/// `hknpStiffSpringConstraintData::Runtime` — one solver result (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
}

/// The stiff-spring constraint data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StiffSpringConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl StiffSpringConstraintData {
    /// The ordered atom stream (`getAtoms()`): pivots → stabilization →
    /// spring.
    fn atom_stream(&self) -> [Atom; 3] {
        [
            Atom::SetLocalTranslations(self.atoms.pivots),
            Atom::SetupStabilization(self.atoms.setup_stabilization),
            Atom::StiffSpring(self.atoms.spring),
        ]
    }

    /// `setInBodySpace(pivotA, pivotB, restLength)`.
    pub fn set_in_body_space(&mut self, pivot_a: Vector4, pivot_b: Vector4, rest_length: f32) {
        self.set_in_body_space_min_max(pivot_a, pivot_b, rest_length, rest_length);
    }

    /// `setInBodySpace(pivotA, pivotB, minLength, maxLength)`.
    pub fn set_in_body_space_min_max(
        &mut self,
        pivot_a: Vector4,
        pivot_b: Vector4,
        min_length: f32,
        max_length: f32,
    ) {
        self.atoms.pivots.translation_a = pivot_a;
        self.atoms.pivots.translation_b = pivot_b;
        self.atoms.spring.length = min_length;
        self.atoms.spring.max_length = max_length;
    }

    /// `getSpringMinLength()`.
    pub fn get_spring_min_length(&self) -> f32 {
        self.atoms.spring.length
    }

    /// `getSpringMaxLength()`.
    pub fn get_spring_max_length(&self) -> f32 {
        self.atoms.spring.max_length
    }
}

impl ConstraintData for StiffSpringConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::StiffSpring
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
        self.atoms.spring.length > 0.0 && self.atoms.spring.max_length >= self.atoms.spring.length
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
        let data = StiffSpringConstraintData::default();
        // C++ `hknpStiffSpringConstraintData::Atoms` field order:
        // pivots → setupStabilization → spring.
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTranslations,
                AtomType::TypeSetupStabilization,
                AtomType::TypeStiffSpring
            ]
        );
    }

    #[test]
    fn runtime_is_one_solver_result() {
        assert_eq!(size_of::<Runtime>(), size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 8);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = StiffSpringConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::StiffSpring);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + StableStiffSpring (128).
        assert_eq!(info.info.size_of_schemas, 32 + 128);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        // SetLocalTranslations (48) + SetupStabilization (32) +
        // StiffSpring (48).
        assert_eq!(info.size_of_all_atoms, 128);
        // The C++ stable-vs-stable delta is 0.
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = StiffSpringConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 1);
        assert_eq!(want.size_of_external_runtime, 8);

        let mut nowant = RuntimeInfo::default();
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 0);
        assert_eq!(nowant.size_of_external_runtime, 0);
    }

    #[test]
    fn is_valid_requires_positive_length() {
        // The C++ ctor leaves length 0 → default data is invalid.
        let data = StiffSpringConstraintData::default();
        assert!(!data.is_valid());

        let mut data = StiffSpringConstraintData::default();
        data.atoms.spring.length = 2.0;
        data.atoms.spring.max_length = 2.0;
        assert!(data.is_valid());

        data.atoms.spring.max_length = 1.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn set_in_body_space_sets_length() {
        // The full overload (min, max) and the rest-length convenience
        // wrapper, as in the C++ inl.
        let mut data = StiffSpringConstraintData::default();
        data.set_in_body_space_min_max(
            Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            Vector4 {
                x: 4.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            2.0,
            3.0,
        );
        assert_eq!(data.get_spring_min_length(), 2.0);
        assert_eq!(data.get_spring_max_length(), 3.0);
        assert!(data.is_valid());

        data.set_in_body_space(
            Vector4 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            Vector4 {
                x: 2.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
            1.5,
        );
        assert_eq!(data.get_spring_min_length(), 1.5);
        assert_eq!(data.get_spring_max_length(), 1.5);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = StiffSpringConstraintData::default();
        data.atoms.spring.length = 5.0;
        data.atoms.spring.max_length = 5.0;

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // Value independence through the concrete type: the source mutating
        // to an invalid state cannot reach the clone-by-value.
        let typed = data.clone();
        data.atoms.spring.length = 9.0;
        data.atoms.spring.max_length = 1.0;
        assert!(!data.is_valid());
        assert!(typed.get_spring_min_length() == 5.0);
        assert!(typed.is_valid());
    }
}
