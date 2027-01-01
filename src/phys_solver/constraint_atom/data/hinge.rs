//! `hknpHingeConstraintData` — constrains two bodies to rotate about a shared
//! axis.
//!
//! Ports `original/.../Data/Hinge/hknpHingeConstraintData.{h,cpp}`.
//! Atom order: SetLocalTransforms → SetupStabilization → 2dAng → BallSocket.

use std::sync::Arc;

use crate::base_types::HkResult;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, BallSocketAtom, SetLocalTransformsAtom, SetupStabilizationAtom, Transform,
    TwoDAngularAtom,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Angular solver-result slots.
pub const SOLVER_RESULT_ANG_0: usize = 0;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 1;
/// Linear solver-result slot 0 (`m_constrainedAxis1B`).
pub const SOLVER_RESULT_LIN_0: usize = 2;
/// Linear solver-result slot 1 (`m_constrainedAxis2B`).
pub const SOLVER_RESULT_LIN_1: usize = 3;
/// Linear solver-result slot 2 (`m_constrainedAxis2B`).
pub const SOLVER_RESULT_LIN_2: usize = 4;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 5;

/// `hknpHingeConstraintData::Atoms` — the four packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub setup_stabilization: SetupStabilizationAtom,
    pub two_d_ang: TwoDAngularAtom,
    pub ball_socket: BallSocketAtom,
}

/// `hknpHingeConstraintData::Runtime` — 5 solver results (40 bytes).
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

/// The hinge constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct HingeConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for HingeConstraintData {
    /// Mirrors the C++ constructor: identity transforms, free rotation
    /// axis 0.
    fn default() -> Self {
        let transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        Self {
            atoms: Atoms {
                transforms,
                two_d_ang: TwoDAngularAtom {
                    free_rotation_axis: 0,
                    ..TwoDAngularAtom::default()
                },
                ..Atoms::default()
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl HingeConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms →
    /// setupStabilization → 2dAng → ballSocket.
    fn atom_stream(&self) -> [Atom; 4] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::SetupStabilization(self.atoms.setup_stabilization),
            Atom::TwoDAngular(self.atoms.two_d_ang),
            Atom::BallSocket(self.atoms.ball_socket),
        ]
    }

    // `setInWorldSpace`/`setInBodySpace` need quaternion→matrix and axis
    // orthogonalization (`base_math`), landing in P5.
}

impl ConstraintData for HingeConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Hinge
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

    fn set_inertia_stabilization_factor(&mut self, factor: f32) -> Result<(), HkResult> {
        // The C++ atom setter clamps to [0, 1] before storing.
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
    use crate::phys_solver::constraint_atom::atom::{AtomType, REAL_MAX};
    use core::mem::size_of;

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = HingeConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeSetupStabilization,
                AtomType::Type2dAng,
                AtomType::TypeBallSocket
            ]
        );
    }

    #[test]
    fn default_matches_sdk_constructor() {
        let data = HingeConstraintData::default();
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.transforms.transform_b, Transform::IDENTITY);
        assert_eq!(data.atoms.two_d_ang.free_rotation_axis, 0);
    }

    #[test]
    fn runtime_is_five_solver_results() {
        assert_eq!(size_of::<Runtime>(), 5 * size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 40);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = HingeConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Hinge);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + 2dAng (max(2*32, 2*48) = 96) + ball socket (144).
        assert_eq!(info.info.size_of_schemas, 32 + 96 + 144);
        assert_eq!(info.info.num_solver_results, 5);
        assert_eq!(info.info.num_solver_elem_temps, 5);
        // SetLocalTransforms (144) + SetupStabilization (32) + 2dAng (32) +
        // BallSocket (32).
        assert_eq!(info.size_of_all_atoms, 240);
        // 2dAng: 2 × (AngularUserTau1D 48 − Angular1D 32) = +32; ball
        // socket: 128 − 144 = −16.
        assert_eq!(info.extra_schema_size, 32 - 16);
    }

    #[test]
    fn is_valid_rejects_non_orthonormal_rotations() {
        let mut data = HingeConstraintData::default();
        assert!(data.is_valid());

        data.atoms.transforms.transform_b.rotation.col2.y = 2.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = HingeConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 5);
        assert_eq!(want.size_of_external_runtime, 40);

        let mut nowant = RuntimeInfo::default();
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 0);
        assert_eq!(nowant.size_of_external_runtime, 0);
    }

    #[test]
    fn inertia_stabilization_factor_roundtrip() {
        let mut data = HingeConstraintData::default();
        data.set_inertia_stabilization_factor(-1.0).unwrap();
        // Clamped to [0, 1] by the atom-level setter, like the C++.
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.0));
        data.set_inertia_stabilization_factor(0.25).unwrap();
        assert_eq!(data.get_inertia_stabilization_factor(), Some(0.25));
    }

    #[test]
    fn default_impulse_limits_match_base() {
        // The C++ hinge does not override the impulse-limit functions.
        let data = HingeConstraintData::default();
        assert_eq!(data.get_maximum_linear_impulse(), REAL_MAX);
        assert_eq!(data.get_maximum_angular_impulse(), REAL_MAX);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = HingeConstraintData::default();
        data.set_inertia_stabilization_factor(0.25).unwrap();

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        data.set_inertia_stabilization_factor(0.75).unwrap();
        assert_eq!(a.get_inertia_stabilization_factor(), Some(0.25));
    }
}
