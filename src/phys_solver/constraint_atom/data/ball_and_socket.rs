//! `hknpBallAndSocketConstraintData` — the point-to-point constraint.
//!
//! Ports `original/.../Data/BallAndSocket/hknpBallAndSocketConstraintData.{h,cpp}`.
//! Atom order: SetLocalTranslations → SetupStabilization → BallSocket.

use std::sync::Arc;

use crate::base_types::HkResult;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, BallSocketAtom, REAL_MAX, SetLocalTranslationsAtom, SetupStabilizationAtom, Vector4,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Linear solver-result slots.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Linear solver-result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 1;
/// Linear solver-result slot 2.
pub const SOLVER_RESULT_LIN_2: usize = 2;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 3;

/// `hknpBallAndSocketConstraintData::Atoms` — the three packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub pivots: SetLocalTranslationsAtom,
    pub setup_stabilization: SetupStabilizationAtom,
    pub ball_socket: BallSocketAtom,
}

/// `hknpBallAndSocketConstraintData::Runtime` — 3 solver results (24 bytes).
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

/// The ball-and-socket constraint data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BallAndSocketConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl BallAndSocketConstraintData {
    /// Sets the two local pivots directly (`setInBodySpace`).
    pub fn set_in_body_space(&mut self, pivot_a: Vector4, pivot_b: Vector4) {
        self.atoms.pivots.translation_a = pivot_a;
        self.atoms.pivots.translation_b = pivot_b;
    }

    /// The ordered atom stream (`getAtoms()`): pivots → stabilization →
    /// ball socket.
    fn atom_stream(&self) -> [Atom; 3] {
        [
            Atom::SetLocalTranslations(self.atoms.pivots),
            Atom::SetupStabilization(self.atoms.setup_stabilization),
            Atom::BallSocket(self.atoms.ball_socket),
        ]
    }
}

impl ConstraintData for BallAndSocketConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::BallAndSocket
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
        true
    }

    fn set_maximum_linear_impulse(&mut self, max_linear_impulse: f32) {
        self.atoms.setup_stabilization.max_lin_impulse = max_linear_impulse;
        self.atoms.ball_socket.enable_linear_impulse_limit = (max_linear_impulse < REAL_MAX) as u8;
    }

    fn get_maximum_linear_impulse(&self) -> f32 {
        self.atoms.setup_stabilization.max_lin_impulse
    }

    fn set_maximum_angular_impulse(&mut self, max_angular_impulse: f32) {
        self.atoms.setup_stabilization.max_ang_impulse = max_angular_impulse;
    }

    fn get_maximum_angular_impulse(&self) -> f32 {
        self.atoms.setup_stabilization.max_ang_impulse
    }

    fn set_inertia_stabilization_factor(&mut self, factor: f32) -> Result<(), HkResult> {
        // The C++ atom setter (`hknpBallSocketConstraintAtom::
        // setInertiaStabilizationFactor`) clamps to [0, 1] before storing.
        self.atoms.ball_socket.inertia_stabilization_factor = factor.clamp(0.0, 1.0);
        Ok(())
    }

    fn get_inertia_stabilization_factor(&self) -> Option<f32> {
        Some(self.atoms.ball_socket.inertia_stabilization_factor)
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
        let data = BallAndSocketConstraintData::default();
        // C++ `hknpBallAndSocketConstraintData::Atoms` field order:
        // pivots → setupStabilization → ballSocket.
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTranslations,
                AtomType::TypeSetupStabilization,
                AtomType::TypeBallSocket
            ]
        );
    }

    #[test]
    fn inertia_stabilization_factor_is_clamped() {
        let mut data = BallAndSocketConstraintData::default();
        // The C++ atom setter clamps to [0, 1].
        data.set_inertia_stabilization_factor(2.5)
            .expect("ball-and-socket supports stabilization");
        assert_eq!(data.get_inertia_stabilization_factor(), Some(1.0));
        data.set_inertia_stabilization_factor(-1.0).unwrap();
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.0));
        data.set_inertia_stabilization_factor(0.25).unwrap();
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.25));
    }

    #[test]
    fn runtime_is_three_solver_results() {
        assert_eq!(size_of::<Runtime>(), 3 * size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 24);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = BallAndSocketConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::BallAndSocket);
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + ball socket (144) schema bytes; 3 results / 3 temps.
        assert_eq!(info.info.size_of_schemas, 32 + 144);
        assert_eq!(info.info.num_solver_results, 3);
        assert_eq!(info.info.num_solver_elem_temps, 3);
        assert_eq!(info.size_of_all_atoms, 112);
        // Stable ball socket (128) undershoots the reported chain (144).
        assert_eq!(info.extra_schema_size, -16);
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = BallAndSocketConstraintData::default();

        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 3);
        assert_eq!(want.size_of_external_runtime, 24);

        let mut nowant = RuntimeInfo {
            num_solver_results: -1,
            size_of_external_runtime: -1,
        };
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 0);
        assert_eq!(nowant.size_of_external_runtime, 0);
    }

    #[test]
    fn impulse_limit_roundtrip() {
        let mut data = BallAndSocketConstraintData::default();
        assert_eq!(data.get_maximum_linear_impulse(), REAL_MAX);

        let cap = 123.0;
        data.set_maximum_linear_impulse(cap);
        assert_eq!(data.get_maximum_linear_impulse(), cap);
        // Below REAL_MAX enable the impulse limit on the ball-socket atom.
        assert_eq!(data.atoms.ball_socket.enable_linear_impulse_limit, 1);

        data.set_maximum_angular_impulse(456.0);
        assert_eq!(data.atoms.setup_stabilization.max_ang_impulse, 456.0);
    }

    #[test]
    fn inertia_stabilization_factor_roundtrip() {
        let mut data = BallAndSocketConstraintData::default();
        data.set_inertia_stabilization_factor(0.25)
            .expect("ball-and-socket supports stabilization");
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.25));
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = BallAndSocketConstraintData::default();
        data.set_maximum_linear_impulse(100.0);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        // Same source inside one clone operation → the same registered clone.
        assert!(Arc::ptr_eq(&a, &b));

        // Independent copy: mutate the source, the clone keeps its own value.
        data.set_maximum_linear_impulse(200.0);
        assert_eq!(a.get_maximum_linear_impulse(), 100.0);
    }
}
