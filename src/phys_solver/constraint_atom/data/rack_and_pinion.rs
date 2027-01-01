//! `hknpRackAndPinionConstraintData` — one-dimensional rack-and-pinion (or
//! screw-and-nut) coupling.
//!
//! Ports `original/.../Data/RackAndPinion/hknpRackAndPinionConstraintData.{h,cpp}`.
//! Atom order: SetLocalTransforms → RackAndPinion.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, RackAndPinionAtom, SetLocalTransformsAtom, Transform,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Linear solver-result slot.
pub const SOLVER_RESULT_RACK_AND_PINION: usize = 0;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 1;

/// `hknpRackAndPinionConstraintData::Type` (a C++ `int` enum).
#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RackAndPinionType {
    /// Straight rack-and-pinion coupling.
    #[default]
    RackAndPinion = 0,
    /// Screw-and-nut coupling.
    Screw = 1,
}

/// `hknpRackAndPinionConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub rack_and_pinion: RackAndPinionAtom,
}

/// `hknpRackAndPinionConstraintData::Runtime` — one solver result plus the
/// angle bookkeeping (20 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_initialAngleOffset` — 0 while uninitialized; a tiny non-zero value
    /// substitutes for a true zero angle.
    pub initial_angle_offset: f32,
    /// `m_prevAngle` — previously calculated relative angle.
    pub prev_angle: f32,
    /// `m_revolutionCounter` — whole cog-wheel revolutions.
    pub revolution_counter: i32,
}

/// The rack-and-pinion constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct RackAndPinionConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for RackAndPinionConstraintData {
    /// Mirrors the C++ constructor, including the runtime byte offsets.
    fn default() -> Self {
        let rack_and_pinion = RackAndPinionAtom {
            pinion_radius_or_screw_pitch: 1.0,
            is_screw: 0,
            mem_offset_to_initial_angle_offset: core::mem::offset_of!(Runtime, initial_angle_offset)
                as i8,
            mem_offset_to_prev_angle: core::mem::offset_of!(Runtime, prev_angle) as i8,
            mem_offset_to_revolution_counter: core::mem::offset_of!(Runtime, revolution_counter)
                as i8,
            tau_factor: 1.0,
            damping_factor: 1.0,
            ..RackAndPinionAtom::default()
        };
        Self {
            atoms: Atoms {
                transforms: SetLocalTransformsAtom {
                    transform_a: Transform::IDENTITY,
                    transform_b: Transform::IDENTITY,
                    ..SetLocalTransformsAtom::default()
                },
                rack_and_pinion,
            },
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl RackAndPinionConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → rackAndPinion.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::RackAndPinion(self.atoms.rack_and_pinion),
        ]
    }

    // `setInWorldSpace`/`setInBodySpace` need axis orthogonalization
    // (`base_math`), landing in P5 with the family API batch.
}

impl ConstraintData for RackAndPinionConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::RackAndPinion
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
        // `!hkMath::equal(0, pitch, HK_REAL_EPSILON)` with
        // `equal(x, y, tol) == (fabs(x - y) <= tol)`. A NaN pitch is "valid"
        // in C++ (the inner comparison is false), so the incomparable case
        // (`partial_cmp` → `None`) counts as valid here too.
        let pitch_ok = matches!(
            self.atoms
                .rack_and_pinion
                .pinion_radius_or_screw_pitch
                .abs()
                .partial_cmp(&f32::EPSILON),
            None | Some(core::cmp::Ordering::Greater)
        );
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
            && pitch_ok
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ sets this unconditionally (the runtime tracks the angle
        // bookkeeping the next step needs).
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use core::mem::{offset_of, size_of};

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = RackAndPinionConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeRackAndPinion
            ]
        );
    }

    #[test]
    fn runtime_layout_matches_sdk() {
        assert_eq!(size_of::<Runtime>(), 20);
        assert_eq!(offset_of!(Runtime, initial_angle_offset), 8);
        assert_eq!(offset_of!(Runtime, prev_angle), 12);
        assert_eq!(offset_of!(Runtime, revolution_counter), 16);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = RackAndPinionConstraintData::default();
        let rp = &data.atoms.rack_and_pinion;

        assert_eq!(rp.pinion_radius_or_screw_pitch, 1.0);
        assert_eq!(rp.is_screw, 0);
        assert_eq!(rp.tau_factor, 1.0);
        assert_eq!(rp.damping_factor, 1.0);
        assert_eq!(
            rp.mem_offset_to_initial_angle_offset as usize,
            offset_of!(Runtime, initial_angle_offset)
        );
        assert_eq!(
            rp.mem_offset_to_prev_angle as usize,
            offset_of!(Runtime, prev_angle)
        );
        assert_eq!(
            rp.mem_offset_to_revolution_counter as usize,
            offset_of!(Runtime, revolution_counter)
        );
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.transforms.transform_b, Transform::IDENTITY);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = RackAndPinionConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::RackAndPinion);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + BilateralUserTau1D 64.
        assert_eq!(info.info.size_of_schemas, 96);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        // SetLocalTransforms 144 + RackAndPinion 32.
        assert_eq!(info.size_of_all_atoms, 176);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_is_unconditional() {
        let data = RackAndPinionConstraintData::default();
        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want.num_solver_results, 1);
        assert_eq!(no_want.size_of_external_runtime, 20);
    }

    #[test]
    fn is_valid_requires_nonzero_pitch() {
        let mut data = RackAndPinionConstraintData::default();
        assert!(data.is_valid());

        data.atoms.rack_and_pinion.pinion_radius_or_screw_pitch = 0.0;
        assert!(!data.is_valid());

        data.atoms.rack_and_pinion.pinion_radius_or_screw_pitch = 1.0;
        data.atoms.transforms.transform_a.rotation.col2.z = 0.5;
        assert!(!data.is_valid());

        // `!hkMath::equal(0, NaN, eps)` is true in C++, so a NaN pitch is
        // "valid" — the port keeps that edge case.
        data.atoms.transforms.transform_a.rotation.col2.z = 1.0;
        data.atoms.rack_and_pinion.pinion_radius_or_screw_pitch = f32::NAN;
        assert!(data.is_valid());
    }

    #[test]
    fn type_discriminants_match_sdk() {
        assert_eq!(RackAndPinionType::RackAndPinion as u8, 0);
        assert_eq!(RackAndPinionType::Screw as u8, 1);
        assert_eq!(
            RackAndPinionType::default(),
            RackAndPinionType::RackAndPinion
        );
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let mut data = RackAndPinionConstraintData::default();
        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        data.atoms.rack_and_pinion.pinion_radius_or_screw_pitch = 0.0;
        assert!(!data.is_valid());
        assert!(a.is_valid());
    }
}
