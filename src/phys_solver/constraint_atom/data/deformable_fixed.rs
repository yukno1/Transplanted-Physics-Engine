//! `hknpDeformableFixedConstraintData` — a fixed joint that can yield under
//! load.
//!
//! Ports `original/.../Data/DeformableFixed/hknpDeformableFixedConstraintData.{h,inl,cpp}`.
//! Atom order: SetLocalTransforms → DeformableLin → DeformableAng.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, build_jacobian_from_atoms, get_constraint_info_util, make_value_clone,
    pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::{
    Atom, DeformableAngAtom, DeformableLinAtom, REAL_MAX, SetLocalTransformsAtom, Transform,
    Vector4,
};
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// Linear solver-result slots.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Linear solver-result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 1;
/// Linear solver-result slot 2.
pub const SOLVER_RESULT_LIN_2: usize = 2;
/// Angular solver-result slot 0.
pub const SOLVER_RESULT_ANG_0: usize = 3;
/// Angular solver-result slot 1.
pub const SOLVER_RESULT_ANG_1: usize = 4;
/// Angular solver-result slot 2.
pub const SOLVER_RESULT_ANG_2: usize = 5;
/// Total solver-result slots.
pub const SOLVER_RESULT_MAX: usize = 6;

/// `hknpSymmetricMatrix3` — a 3×3 symmetric tensor split into diagonal and
/// off-diagonal parts (the `w` lane is padding — except on the angular yield
/// diagonal, where it carries `cosMaxAngle`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SymmetricMatrix3 {
    pub diag: Vector4,
    pub off_diag: Vector4,
}

impl SymmetricMatrix3 {
    /// `setDiagonal(hkVector4 v)` — the given four-lane diagonal, zero
    /// off-diagonal.
    pub const fn from_diagonal_vec(diag: Vector4) -> Self {
        Self {
            diag,
            off_diag: Vector4::ZERO,
        }
    }

    /// `setDiagonal(hkSimdReal v)` — the scalar broadcast into all four
    /// diagonal lanes (`m_diag.setAll(v)`), zero off-diagonal.
    pub const fn from_scalar_broadcast(v: f32) -> Self {
        Self {
            diag: Vector4 {
                x: v,
                y: v,
                z: v,
                w: v,
            },
            off_diag: Vector4::ZERO,
        }
    }
}

/// `hknpDeformableFixedConstraintData::Atoms` — the three packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub lin: DeformableLinAtom,
    pub ang: DeformableAngAtom,
}

/// `hknpDeformableFixedConstraintData::Runtime` — 6 solver results, 16-aligned
/// (48 bytes).
#[repr(C, align(16))]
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

/// The deformable-fixed constraint data.
#[derive(Clone, Debug, PartialEq)]
pub struct DeformableFixedConstraintData {
    pub atoms: Atoms,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl Default for DeformableFixedConstraintData {
    /// Mirrors the C++ constructor: identity transforms plus infinite
    /// strength tensors, so the joint behaves like a rigid fixed joint
    /// until a yield/ultimate strength is set.
    fn default() -> Self {
        let mut data = Self {
            atoms: Atoms::default(),
            num_non_directly_solved_atoms: 0,
        };
        data.atoms.transforms = SetLocalTransformsAtom {
            transform_a: Transform::IDENTITY,
            transform_b: Transform::IDENTITY,
            ..SetLocalTransformsAtom::default()
        };
        // `setDiagonal(HK_QUADREAL_MAX)` broadcasts into all four lanes.
        let infinite = SymmetricMatrix3::from_scalar_broadcast(REAL_MAX);
        data.set_linear_strength(infinite, infinite);
        data.set_angular_strength(infinite, infinite);
        data
    }
}

impl DeformableFixedConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → lin → ang.
    fn atom_stream(&self) -> [Atom; 3] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::DeformableLin(self.atoms.lin),
            Atom::DeformableAng(self.atoms.ang),
        ]
    }

    /// `setLinearStrength(linearYieldStrength, linearUltimateStrength)`.
    pub fn set_linear_strength(
        &mut self,
        yield_strength: SymmetricMatrix3,
        ultimate_strength: SymmetricMatrix3,
    ) {
        self.atoms.lin.yield_strength_diag = yield_strength.diag;
        self.atoms.lin.yield_strength_off_diag = yield_strength.off_diag;
        self.atoms.lin.ultimate_strength_diag = ultimate_strength.diag;
        self.atoms.lin.ultimate_strength_off_diag = ultimate_strength.off_diag;
    }

    /// `setAngularStrength(angularYieldStrength, angularUltimateStrength)`.
    /// The angular atom's yield setter preserves the `diag.w` lane
    /// (`getCosMaxAngle()`); the ultimate setter copies all four lanes.
    pub fn set_angular_strength(
        &mut self,
        yield_strength: SymmetricMatrix3,
        ultimate_strength: SymmetricMatrix3,
    ) {
        let preserved_w = self.atoms.ang.yield_strength_diag.w;
        self.atoms.ang.yield_strength_diag = yield_strength.diag;
        self.atoms.ang.yield_strength_diag.w = preserved_w;
        self.atoms.ang.yield_strength_off_diag = yield_strength.off_diag;
        self.atoms.ang.ultimate_strength_diag = ultimate_strength.diag;
        self.atoms.ang.ultimate_strength_off_diag = ultimate_strength.off_diag;
    }

    // `setAngularLimit(maxAngle)` needs `cos` (`base_math`), landing in P5.
}

impl ConstraintData for DeformableFixedConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::DeformableFixed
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
        let data = DeformableFixedConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeDeformable3dLin,
                AtomType::TypeDeformable3dAng
            ]
        );
    }

    #[test]
    fn default_matches_sdk_constructor() {
        let data = DeformableFixedConstraintData::default();
        assert_eq!(data.atoms.transforms.transform_a, Transform::IDENTITY);
        assert_eq!(data.atoms.transforms.transform_b, Transform::IDENTITY);

        // `setDiagonal(HK_QUADREAL_MAX)` broadcasts into every lane; the
        // linear and ultimate copies carry all four lanes.
        let expected = Vector4 {
            x: REAL_MAX,
            y: REAL_MAX,
            z: REAL_MAX,
            w: REAL_MAX,
        };
        assert_eq!(data.atoms.lin.yield_strength_diag, expected);
        assert_eq!(data.atoms.lin.ultimate_strength_diag, expected);
        assert_eq!(data.atoms.ang.ultimate_strength_diag, expected);
        assert_eq!(data.atoms.lin.yield_strength_off_diag, Vector4::ZERO);
        assert_eq!(data.atoms.ang.ultimate_strength_off_diag, Vector4::ZERO);

        // The angular yield `diag.w` is `getCosMaxAngle()`, which the C++
        // ctor leaves uninitialized (the atom ctor never touches it); the
        // atom default uses 0. Its xyz lanes come through the preserved-w
        // copy below.
        assert_eq!(data.atoms.ang.yield_strength_diag.x, REAL_MAX);
        assert_eq!(data.atoms.ang.yield_strength_diag.y, REAL_MAX);
        assert_eq!(data.atoms.ang.yield_strength_diag.z, REAL_MAX);
        assert_eq!(data.atoms.ang.yield_strength_diag.w, 0.0);
    }

    #[test]
    fn runtime_is_six_solver_results() {
        assert_eq!(size_of::<Runtime>(), 6 * size_of::<SolverResults>());
        assert_eq!(size_of::<Runtime>(), 48);
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = DeformableFixedConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::DeformableFixed);
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header (32) + DeformableLinear3D (176) + DeformableAngular3D (192).
        assert_eq!(info.info.size_of_schemas, 32 + 176 + 192);
        assert_eq!(info.info.num_solver_results, 6);
        assert_eq!(info.info.num_solver_elem_temps, 6);
        // SetLocalTransforms (144) + DeformableLin (96) + DeformableAng (96).
        assert_eq!(info.size_of_all_atoms, 336);
        // The C++ deformable-vs-deformable deltas are 0.
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_matches_sdk() {
        let data = DeformableFixedConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 6);
        assert_eq!(want.size_of_external_runtime, 48);

        let mut nowant = RuntimeInfo::default();
        data.get_runtime_info(false, &mut nowant);
        assert_eq!(nowant.num_solver_results, 0);
        assert_eq!(nowant.size_of_external_runtime, 0);
    }

    #[test]
    fn strength_setters_update_all_four_tensors() {
        let mut data = DeformableFixedConstraintData::default();
        let weak = SymmetricMatrix3::from_diagonal_vec(Vector4 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            w: 7.0,
        });
        let strong = SymmetricMatrix3::from_diagonal_vec(Vector4 {
            x: 4.0,
            y: 5.0,
            z: 6.0,
            w: 8.0,
        });

        // Linear setter: full four-lane copies (yield + ultimate).
        data.set_linear_strength(weak, strong);
        assert_eq!(
            data.atoms.lin.yield_strength_diag,
            Vector4 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
                w: 7.0
            }
        );
        assert_eq!(
            data.atoms.lin.ultimate_strength_diag,
            Vector4 {
                x: 4.0,
                y: 5.0,
                z: 6.0,
                w: 8.0
            }
        );

        // Angular setter: ultimate is a full copy; yield preserves the
        // pre-existing `diag.w` (cosMaxAngle, 0 here after default()).
        data.set_angular_strength(weak, strong);
        assert_eq!(
            data.atoms.ang.yield_strength_diag,
            Vector4 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
                w: 0.0
            }
        );
        assert_eq!(
            data.atoms.ang.ultimate_strength_diag,
            Vector4 {
                x: 4.0,
                y: 5.0,
                z: 6.0,
                w: 8.0
            }
        );
        assert_eq!(data.atoms.ang.ultimate_strength_off_diag, strong.off_diag);
    }

    #[test]
    fn clone_is_independent_and_deduped() {
        let data = DeformableFixedConstraintData::default();
        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // A different live source → a fresh clone from its own key.
        let other = DeformableFixedConstraintData::default();
        let c = other.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&a, &c));
    }
}
