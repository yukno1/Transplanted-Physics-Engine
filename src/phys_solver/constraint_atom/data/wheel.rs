//! `hknpWheelConstraintData` — a wheel (body A) suspended from a chassis
//! (body B).
//!
//! Ports `original/.../Data/Wheel/hknpWheelConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → LinLimit → Lin → Lin → Lin →
//! SetLocalRotations → 2dAng.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, LinAtom, LinLimitAtom, SetLocalRotationsAtom, SetLocalTransformsAtom, Transform,
    TwoDAngularAtom, Vector4,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Angular solver-result slot 0.
pub const SOLVER_RESULT_ANG_0: usize = 0;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 1;
/// Linear-limit solver-result slot (the suspension).
pub const SOLVER_RESULT_LIMIT: usize = 2;
/// Linear solver-result slot 0.
pub const SOLVER_RESULT_LIN_0: usize = 3;
/// Linear solver-result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 4;
/// The suspension soft-constraint slot.
pub const SOLVER_RESULT_TAU_AND_DAMP: usize = 5;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 6;

/// `hknpWheelConstraintData::Atoms` — the seven packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub suspension_base: SetLocalTransformsAtom,
    pub lin0_limit: LinLimitAtom,
    pub lin0_soft: LinAtom,
    pub lin1: LinAtom,
    pub lin2: LinAtom,
    pub steering_base: SetLocalRotationsAtom,
    pub two_d_ang: TwoDAngularAtom,
}

/// `hknpWheelConstraintData::Runtime` — 6 solver results (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
}

/// The wheel constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct WheelConstraintData {
    pub atoms: Atoms,
    /// `m_initialAxleInB` — the axle in body B, used to re-derive the steering
    /// rotation when the steering angle changes.
    pub initial_axle_in_b: Vector4,
    /// `m_initialSteeringAxisInB`.
    pub initial_steering_axis_in_b: Vector4,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for WheelConstraintData {
    /// Mirrors the C++ constructor. The two initial-axis vectors stay zeroed
    /// here: the C++ ctor leaves them uninitialized and only `setIn*Space`
    /// fills them (the world/body-space setters land in P5).
    fn default() -> Self {
        Self {
            atoms: Atoms {
                suspension_base: SetLocalTransformsAtom {
                    transform_a: Transform::IDENTITY,
                    transform_b: Transform::IDENTITY,
                    ..SetLocalTransformsAtom::default()
                },
                lin0_limit: LinLimitAtom {
                    axis_index: 0,
                    min: -0.5,
                    max: 0.5,
                    ..LinLimitAtom::default()
                },
                lin0_soft: LinAtom {
                    axis_index: 0,
                    tau_factor: 0.0,
                    damping_factor: 0.0,
                    ..LinAtom::default()
                },
                lin1: LinAtom {
                    axis_index: 1,
                    ..LinAtom::default()
                },
                lin2: LinAtom {
                    axis_index: 2,
                    ..LinAtom::default()
                },
                steering_base: SetLocalRotationsAtom {
                    rotation_a: Transform::IDENTITY.rotation,
                    rotation_b: Transform::IDENTITY.rotation,
                    ..SetLocalRotationsAtom::default()
                },
                two_d_ang: TwoDAngularAtom {
                    free_rotation_axis: 0,
                    ..TwoDAngularAtom::default()
                },
            },
            initial_axle_in_b: Vector4::ZERO,
            initial_steering_axis_in_b: Vector4::ZERO,
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl WheelConstraintData {
    /// The ordered atom stream (`getAtoms()`).
    fn atom_stream(&self) -> [Atom; 7] {
        [
            Atom::SetLocalTransforms(self.atoms.suspension_base),
            Atom::LinLimit(self.atoms.lin0_limit),
            Atom::Lin(self.atoms.lin0_soft),
            Atom::Lin(self.atoms.lin1),
            Atom::Lin(self.atoms.lin2),
            Atom::SetLocalRotations(self.atoms.steering_base),
            Atom::TwoDAngular(self.atoms.two_d_ang),
        ]
    }

    /// `setSuspensionMaxLimit(maxLimit)`.
    pub fn set_suspension_max_limit(&mut self, max_limit: f32) {
        self.atoms.lin0_limit.max = max_limit;
    }

    /// `setSuspensionMinLimit(minLimit)`.
    pub fn set_suspension_min_limit(&mut self, min_limit: f32) {
        self.atoms.lin0_limit.min = min_limit;
    }

    /// `setSuspensionStrengthFactor(tauFactor)`.
    pub fn set_suspension_strength_factor(&mut self, tau_factor: f32) {
        self.atoms.lin0_soft.tau_factor = tau_factor;
    }

    /// `setSuspensionDampingFactor(dampingFactor)`.
    pub fn set_suspension_damping_factor(&mut self, damping_factor: f32) {
        self.atoms.lin0_soft.damping_factor = damping_factor;
    }

    // `setInWorldSpace`/`setInBodySpace`/`setSteeringAngle` need the initial
    // axle/steering axes derived from body transforms (`base_math`), landing in
    // P5 with the family API batch.
}

impl ConstraintData for WheelConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Wheel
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
        // The C++ uses a 1e-4 epsilon for this family.
        let eps = 1e-4;
        self.atoms
            .suspension_base
            .transform_a
            .rotation
            .is_orthonormal(eps)
            && self
                .atoms
                .suspension_base
                .transform_b
                .rotation
                .is_orthonormal(eps)
            && self.atoms.steering_base.rotation_a.is_orthonormal(eps)
            && self.atoms.steering_base.rotation_b.is_orthonormal(eps)
            && self.atoms.lin0_limit.min <= self.atoms.lin0_limit.max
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
        let data = WheelConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeLinLimit,
                AtomType::TypeLin,
                AtomType::TypeLin,
                AtomType::TypeLin,
                AtomType::TypeSetLocalRotations,
                AtomType::Type2dAng,
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 48);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = WheelConstraintData::default();
        let atoms = &data.atoms;

        assert_eq!(atoms.lin0_limit.axis_index, 0);
        assert_eq!(atoms.lin0_soft.axis_index, 0);
        assert_eq!(atoms.lin1.axis_index, 1);
        assert_eq!(atoms.lin2.axis_index, 2);
        assert_eq!(atoms.lin0_limit.min, -0.5);
        assert_eq!(atoms.lin0_limit.max, 0.5);
        assert_eq!(atoms.lin0_soft.tau_factor, 0.0);
        assert_eq!(atoms.lin0_soft.damping_factor, 0.0);
        assert_eq!(
            atoms.steering_base.rotation_a,
            transform_identity_rotation()
        );
        assert_eq!(
            atoms.steering_base.rotation_b,
            transform_identity_rotation()
        );
        assert_eq!(atoms.suspension_base.transform_a, Transform::IDENTITY);
        assert_eq!(atoms.suspension_base.transform_b, Transform::IDENTITY);
        assert_eq!(atoms.two_d_ang.free_rotation_axis, 0);
    }

    fn transform_identity_rotation() -> crate::phys_solver::constraint_atom::atom::RotationMatrix3 {
        Transform::IDENTITY.rotation
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = WheelConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::Wheel);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + LinearLimits1D 64 + 3×BilateralUserTau1D 192 +
        // 2×AngularUserTau1D 96.
        assert_eq!(info.info.size_of_schemas, 32 + 64 + 192 + 96);
        assert_eq!(info.info.num_solver_results, 6);
        assert_eq!(info.info.num_solver_elem_temps, 6);
        // SetLocalTransforms 144 + LinLimit 48 + 3×Lin 96 +
        // SetLocalRotations 112 + 2dAng 32.
        assert_eq!(info.size_of_all_atoms, 144 + 48 + 96 + 112 + 32);
        // Three Lin atoms +16 each, 2dAng +32.
        assert_eq!(info.extra_schema_size, 3 * 16 + 32);
    }

    #[test]
    fn runtime_info_respects_want_runtime() {
        let data = WheelConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 6);
        assert_eq!(want.size_of_external_runtime, 48);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want, RuntimeInfo::default());
    }

    #[test]
    fn is_valid_checks_all_rotations_and_limits() {
        let mut data = WheelConstraintData::default();
        assert!(data.is_valid());

        data.atoms.lin0_limit.min = 1.0;
        assert!(!data.is_valid());
        data.atoms.lin0_limit.min = -0.5;

        data.atoms.steering_base.rotation_b.col2.z = 2.0;
        assert!(!data.is_valid());
        data.atoms.steering_base.rotation_b.col2.z = 1.0;
        assert!(data.is_valid());

        data.atoms.suspension_base.transform_a.rotation.col0.x = 3.0;
        assert!(!data.is_valid());
    }

    #[test]
    fn suspension_setters_roundtrip() {
        let mut data = WheelConstraintData::default();
        data.set_suspension_min_limit(-0.25);
        data.set_suspension_max_limit(0.25);
        data.set_suspension_strength_factor(0.5);
        data.set_suspension_damping_factor(0.75);

        assert_eq!(data.atoms.lin0_limit.min, -0.25);
        assert_eq!(data.atoms.lin0_limit.max, 0.25);
        assert_eq!(data.atoms.lin0_soft.tau_factor, 0.5);
        assert_eq!(data.atoms.lin0_soft.damping_factor, 0.75);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = WheelConstraintData::default();
        data.set_suspension_max_limit(0.9);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        data.set_suspension_max_limit(-1.0);
        assert!(!data.is_valid());
        // The clone was taken while the limits were still valid.
        assert!(a.is_valid());
    }
}
