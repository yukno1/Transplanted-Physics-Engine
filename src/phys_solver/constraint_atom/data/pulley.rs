//! `hknpPulleyConstraintData` — a rope running over one or two fixed pulley
//! pivots, with a leverage ratio on body B.
//!
//! Ports `original/.../Data/Pulley/hknpPulleyConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTranslations → Pulley.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{Atom, PulleyAtom, SetLocalTranslationsAtom};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Linear solver-result slot.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 1;

/// `hknpPulleyConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub translations: SetLocalTranslationsAtom,
    pub pulley: PulleyAtom,
}

/// `hknpPulleyConstraintData::Runtime` — one solver result (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
}

/// The pulley constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct PulleyConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for PulleyConstraintData {
    /// Mirrors the C++ constructor: zero pivots, zero rope length, leverage 1.
    fn default() -> Self {
        let mut data = Self {
            atoms: Atoms::default(),
            num_non_directly_solved_atoms: 0,
        };
        data.atoms.pulley.leverage_on_body_b = 1.0;
        data
    }
}

impl PulleyConstraintData {
    /// The ordered atom stream (`getAtoms()`): translations → pulley.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTranslations(self.atoms.translations),
            Atom::Pulley(self.atoms.pulley),
        ]
    }

    /// `getRopeLength()`.
    pub fn get_rope_length(&self) -> f32 {
        self.atoms.pulley.rope_length
    }

    /// `setRopeLength(length)`.
    pub fn set_rope_length(&mut self, length: f32) {
        self.atoms.pulley.rope_length = length;
    }

    /// `getLeverageOnBodyB()`.
    pub fn get_leverage_on_body_b(&self) -> f32 {
        self.atoms.pulley.leverage_on_body_b
    }

    /// `setLeverageOnBodyB(leverageOnBodyB)`.
    pub fn set_leverage_on_body_b(&mut self, leverage_on_body_b: f32) {
        self.atoms.pulley.leverage_on_body_b = leverage_on_body_b;
    }

    // `setInWorldSpace`/`setInBodySpace` need body transforms to compute the
    // rest length (`base_math`), landing in P5 with the family API batch.
}

impl ConstraintData for PulleyConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Pulley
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
        self.atoms.pulley.rope_length > 0.0 && self.atoms.pulley.leverage_on_body_b > 0.0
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
        let data = PulleyConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [AtomType::TypeSetLocalTranslations, AtomType::TypePulley]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 8);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = PulleyConstraintData::default();
        assert_eq!(data.atoms.pulley.rope_length, 0.0);
        assert_eq!(data.atoms.pulley.leverage_on_body_b, 1.0);
        assert_eq!(
            data.atoms.pulley.fixed_pivot_a_in_world,
            crate::phys_solver::constraint_atom::atom::Vector4::ZERO
        );
        assert_eq!(
            data.atoms.pulley.fixed_pivot_b_in_world,
            crate::phys_solver::constraint_atom::atom::Vector4::ZERO
        );
        // The other atom fields keep the atom defaults.
        assert_eq!(data.atoms.pulley.tau_factor, 1.0);
        assert_eq!(data.atoms.pulley.damping_factor, 1.0);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = PulleyConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Pulley);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + Pulley1D 64.
        assert_eq!(info.info.size_of_schemas, 96);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        // SetLocalTranslations 48 + Pulley 64.
        assert_eq!(info.size_of_all_atoms, 112);
        // StablePulley (128) − Pulley1D (64).
        assert_eq!(info.extra_schema_size, 64);
    }

    #[test]
    fn runtime_info_respects_want_runtime() {
        let data = PulleyConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 1);
        assert_eq!(want.size_of_external_runtime, 8);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want, RuntimeInfo::default());
    }

    #[test]
    fn is_valid_requires_rope_and_leverage() {
        // The C++ ctor leaves the rope length 0 → default invalid.
        let mut data = PulleyConstraintData::default();
        assert!(!data.is_valid());

        data.set_rope_length(2.0);
        assert!(data.is_valid());

        data.set_leverage_on_body_b(0.0);
        assert!(!data.is_valid());
    }

    #[test]
    fn rope_and_leverage_roundtrip() {
        let mut data = PulleyConstraintData::default();
        data.set_rope_length(3.5);
        data.set_leverage_on_body_b(2.0);
        assert_eq!(data.get_rope_length(), 3.5);
        assert_eq!(data.get_leverage_on_body_b(), 2.0);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = PulleyConstraintData::default();
        data.set_rope_length(4.0);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        data.set_rope_length(-1.0);
        assert!(!data.is_valid());
        assert!(a.is_valid());
    }
}
